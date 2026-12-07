# SPDX-FileCopyrightText: 2025 MiromindAI
#
# SPDX-License-Identifier: Apache-2.0

"""Compare MiroFlow run traces side by side.

Parses trace logs (the JSON files written by task_tracer into logs/) and
produces a Markdown comparison report covering: run status, duration,
turn count, per-tool call counts, tool errors, and citation counts
(arXiv IDs / DOIs) found in the final answer.

Usage:
    python compare_runs.py                          # compare all logs/npu_research_*.log
    python compare_runs.py logs/a.log logs/b.log    # compare specific traces
    python compare_runs.py --glob "logs/*.log"      # custom glob
    python compare_runs.py --out logs/compare.md    # write report to file
"""

import argparse
import glob as globmod
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# arXiv IDs: 4-digit year . 4-5 digit sequence (e.g. 2302.14017).
# Negative lookbehind excludes matches inside longer dotted strings such as
# IEEE DOI suffixes ("...isca66397.2026.00055" must NOT count as an arXiv ID).
ARXIV_RE = re.compile(r"(?<![\w./-])\b(?:1[7-9]|2[0-9])\d{2}\.\d{4,5}\b")
# DOIs: 10.<registrant>/<suffix>
DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s,;)\]]+")
# Tool errors surfaced as "[ERROR]: ..." strings in tool results
ERROR_RE = re.compile(r"\[ERROR\]")


def _parse_ts(value):
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _base_tool_name(raw_name):
    """tool-searching-wiki_get_page_content -> wiki_get_page_content"""
    parts = raw_name.split("-")
    if len(parts) >= 3 and parts[0] == "tool":
        return "-".join(parts[2:])
    return raw_name


def summarize_trace(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)

    start = _parse_ts(d.get("start_time"))
    end = _parse_ts(d.get("end_time"))
    duration_s = (end - start).total_seconds() if start and end else None

    history = (d.get("main_agent_message_history") or {}).get("message_history") or []
    assistant_msgs = [m for m in history if m.get("role") == "assistant"]
    tool_msgs = [m for m in history if m.get("role") == "tool"]

    tool_calls = Counter()
    for m in assistant_msgs:
        for tc in m.get("tool_calls") or []:
            fn = (tc.get("function") or {}).get("name", "?")
            tool_calls[_base_tool_name(fn)] += 1

    tool_errors = sum(1 for m in tool_msgs if ERROR_RE.search(str(m.get("content") or "")))

    answer = d.get("final_boxed_answer") or ""
    arxiv_ids = sorted(set(ARXIV_RE.findall(answer)))
    dois = sorted(set(DOI_RE.findall(answer)))

    task = ((d.get("input") or {}).get("task_description") or "").strip()

    return {
        "path": str(path),
        "task_id": d.get("task_id", Path(path).stem),
        "status": d.get("status", "?"),
        "error": d.get("error") or "",
        "duration_s": duration_s,
        "turns": len(assistant_msgs),
        "tool_calls": sum(tool_calls.values()),
        "tool_errors": tool_errors,
        "tools": dict(tool_calls.most_common()),
        "answer_len": len(answer),
        "arxiv_count": len(arxiv_ids),
        "doi_count": len(dois),
        "arxiv_ids": arxiv_ids,
        "dois": dois,
        "answer": answer,
        "task": task,
        "start": d.get("start_time", "?"),
    }


def _fmt_duration(seconds):
    if seconds is None:
        return "?"
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s"


def build_report(runs):
    lines = []
    w = lines.append

    w("# Run comparison")
    w("")
    w(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    w("")

    # Tasks (so the reader knows which runs are directly comparable)
    w("## Tasks")
    w("")
    for r in runs:
        task_short = (r["task"][:300] + "...") if len(r["task"]) > 300 else r["task"]
        w(f"- **{r['task_id']}**: {task_short}")
    w("")

    # Main metrics table
    w("## Metrics")
    w("")
    header = ["metric"] + [r["task_id"] for r in runs]
    w("| " + " | ".join(header) + " |")
    w("|" + "|".join(["---"] * len(header)) + "|")

    def row(label, values):
        w("| " + label + " | " + " | ".join(str(v) for v in values) + " |")

    row("status", [r["status"] for r in runs])
    row("duration", [_fmt_duration(r["duration_s"]) for r in runs])
    row("turns (assistant msgs)", [r["turns"] for r in runs])
    row("total tool calls", [r["tool_calls"] for r in runs])
    row("tool-call errors", [r["tool_errors"] for r in runs])
    row("answer length (chars)", [r["answer_len"] for r in runs])
    row("arXiv IDs cited", [r["arxiv_count"] for r in runs])
    row("DOIs cited", [r["doi_count"] for r in runs])
    w("")

    # Tool usage matrix
    all_tools = sorted({t for r in runs for t in r["tools"]})
    w("## Tool calls per tool")
    w("")
    w("| tool | " + " | ".join(r["task_id"] for r in runs) + " |")
    w("|" + "|".join(["---"] * (len(runs) + 1)) + "|")
    for t in all_tools:
        w("| " + t + " | " + " | ".join(str(r["tools"].get(t, 0)) for r in runs) + " |")
    w("")

    # Citation overlap between consecutive runs
    if len(runs) >= 2:
        w("## Citation overlap (arXiv IDs)")
        w("")
        for a, b in zip(runs, runs[1:]):
            shared = set(a["arxiv_ids"]) & set(b["arxiv_ids"])
            w(
                f"- {a['task_id']} vs {b['task_id']}: "
                f"{len(shared)} shared of {a['arxiv_count']}/{b['arxiv_count']}"
            )
        w("")

    # Full answers
    w("## Final answers")
    w("")
    for r in runs:
        w(f"### {r['task_id']} ({r['status']})")
        w("")
        w("```")
        w(r["answer"] or "(empty)")
        w("```")
        w("")
        if r["arxiv_ids"]:
            w("arXiv IDs: " + ", ".join(r["arxiv_ids"]))
            w("")
        if r["dois"]:
            w("DOIs: " + ", ".join(r["dois"]))
            w("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare MiroFlow run traces")
    parser.add_argument("paths", nargs="*", help="trace log files to compare")
    parser.add_argument("--glob", default="logs/npu_research_*.log",
                        help="glob pattern when no paths given")
    parser.add_argument("--out", default="", help="write Markdown report to this file")
    args = parser.parse_args()

    paths = args.paths or sorted(globmod.glob(args.glob))
    if not paths:
        raise SystemExit(f"no trace logs found (glob: {args.glob})")

    runs = [summarize_trace(p) for p in paths]
    report = build_report(runs)

    # Windows consoles default to cp1252; answers contain Unicode (arrows, etc.)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"report written to {args.out}")
    print(report)


if __name__ == "__main__":
    main()
