# SPDX-FileCopyrightText: 2025 MiromindAI
#
# SPDX-License-Identifier: Apache-2.0

"""arXiv search MCP server.

Provides academic paper search/retrieval tools backed by the public arXiv
Atom API (http://export.arxiv.org/api/query). No API key required.

Tools:
- arxiv_search: search arXiv for papers matching a query
- arxiv_get_paper: fetch metadata + abstract for a specific arXiv ID
"""

import argparse
import asyncio
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET

import requests
from fastmcp import FastMCP

from src.logging.logger import setup_mcp_logging

# Initialize logging like the other MCP servers do
setup_mcp_logging(tool_name=os.path.basename(__file__))

mcp = FastMCP("arxiv-mcp-server")

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

# arXiv API asks clients to space out requests (~3s between calls)
_last_request_ts = 0.0
_MIN_REQUEST_INTERVAL_S = 3.0

# arXiv still returns 429 for bursty clients even at the recommended pacing
# (observed in ablation runs: 5 of 9 calls rate-limited). Retry transient
# 429/5xx with exponential backoff instead of surfacing the error to the agent.
_MAX_RETRIES = 3
_RETRY_BACKOFF_S = (5.0, 10.0, 20.0)


def _throttle():
    """Ensure a minimum interval between arXiv API requests."""
    global _last_request_ts
    elapsed = time.monotonic() - _last_request_ts
    if elapsed < _MIN_REQUEST_INTERVAL_S:
        time.sleep(_MIN_REQUEST_INTERVAL_S - elapsed)
    _last_request_ts = time.monotonic()


def _fetch_arxiv(params: dict) -> str:
    last_resp = None
    for attempt in range(_MAX_RETRIES + 1):
        _throttle()
        last_resp = requests.get(
            ARXIV_API_URL,
            params=params,
            headers={
                "User-Agent": "MiroFlow-arxiv-mcp-server/0.1 (research agent tool)"
            },
            timeout=60,
        )
        transient = last_resp.status_code == 429 or last_resp.status_code >= 500
        if transient and attempt < _MAX_RETRIES:
            wait = _RETRY_BACKOFF_S[min(attempt, len(_RETRY_BACKOFF_S) - 1)]
            retry_after = last_resp.headers.get("Retry-After")
            if retry_after:
                try:
                    wait = max(wait, float(retry_after))
                except ValueError:
                    pass
            time.sleep(wait)
            continue
        last_resp.raise_for_status()
        return last_resp.text
    # Unreachable: the final attempt either returns or raises above
    last_resp.raise_for_status()
    return ""


def _parse_entry(entry: ET.Element) -> dict:
    def text(tag: str, ns: str = ATOM_NS) -> str:
        el = entry.find(f"{ns}{tag}")
        return el.text.strip() if el is not None and el.text else ""

    arxiv_id = text("id")  # e.g. http://arxiv.org/abs/2401.12345v1
    pdf_link = ""
    for link in entry.findall(f"{ATOM_NS}link"):
        if link.get("title") == "pdf":
            pdf_link = link.get("href", "")
    if not pdf_link and arxiv_id:
        pdf_link = arxiv_id.replace("/abs/", "/pdf/")

    authors = [
        (a.findtext(f"{ATOM_NS}name") or "").strip()
        for a in entry.findall(f"{ATOM_NS}author")
    ]
    primary_category_el = entry.find(f"{ARXIV_NS}primary_category")
    primary_category = (
        primary_category_el.get("term", "") if primary_category_el is not None else ""
    )
    comment_el = entry.find(f"{ARXIV_NS}comment")

    return {
        "id": arxiv_id,
        "title": " ".join(text("title").split()),
        "authors": authors,
        "published": text("published"),
        "updated": text("updated"),
        "summary": " ".join(text("summary").split()),
        "primary_category": primary_category,
        "comment": " ".join((comment_el.text or "").split()) if comment_el is not None else "",
        "abs_link": arxiv_id,
        "pdf_link": pdf_link,
    }


def _format_paper(paper: dict, index: int | None = None) -> str:
    prefix = f"[{index}] " if index is not None else ""
    authors = ", ".join(paper["authors"][:15])
    if len(paper["authors"]) > 15:
        authors += f", et al. ({len(paper['authors'])} authors)"
    lines = [
        f"{prefix}Title: {paper['title']}",
        f"Authors: {authors}",
        f"Published: {paper['published'][:10]}  Updated: {paper['updated'][:10]}",
        f"Category: {paper['primary_category']}",
        f"arXiv ID: {paper['id']}",
        f"Abstract page: {paper['abs_link']}",
        f"PDF: {paper['pdf_link']}",
    ]
    if paper["comment"]:
        lines.append(f"Comment: {paper['comment']}")
    lines.append(f"Abstract: {paper['summary']}")
    return "\n".join(lines)


@mcp.tool()
async def arxiv_search(
    query: str,
    max_results: int = 5,
    sort_by: str = "relevance",
) -> str:
    """Search arXiv for academic papers matching a query.

    Use this to find research papers on scientific/technical topics (e.g. NPUs,
    neural network accelerators, model architectures). Supports arXiv query
    syntax in `query`: plain terms search all fields; you can also use field
    prefixes like `ti:` (title), `au:` (author), `abs:` (abstract),
    `cat:` (category, e.g. cat:cs.AR), and boolean operators AND/OR/ANDNOT.

    Precision tip: bare keywords often match unrelated fields -- e.g.
    "accelerator" alone surfaces particle-physics papers (physics.acc-ph).
    For computer-architecture/hardware topics, restrict the search with a
    category and/or title field, e.g. "cat:cs.AR AND ti:accelerator" or
    "ti:transformer AND abs:NPU AND cat:cs.AR", before falling back to
    broader queries.

    Args:
        query: Search query, e.g. "neural processing unit accelerator" or
            "ti:efficient inference AND cat:cs.DC".
        max_results: Maximum number of papers to return (1-50). Defaults to 5.
        sort_by: One of "relevance", "lastUpdatedDate", or "submittedDate".
            Use "submittedDate" for the most recent papers.

    Returns:
        Formatted list of papers with title, authors, dates, arXiv IDs, links,
        and abstracts. Returns an error message if the search fails.
    """
    max_results = max(1, min(int(max_results), 50))
    sort_order = {
        "relevance": "relevance",
        "lastupdateddate": "lastUpdatedDate",
        "submitteddate": "submittedDate",
    }.get(sort_by.lower().strip(), "relevance")

    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": sort_order,
        "sortOrder": "descending" if sort_order != "relevance" else "descending",
    }

    try:
        xml_text = await asyncio.to_thread(_fetch_arxiv, params)
    except Exception as e:
        return f"[ERROR]: arXiv search request failed: {e}"

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        return f"[ERROR]: Failed to parse arXiv API response: {e}"

    entries = root.findall(f"{ATOM_NS}entry")
    if not entries:
        return f"No arXiv papers found for query: {query}"

    total_el = root.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
    total = total_el.text if total_el is not None else str(len(entries))

    parts = [f"arXiv search results for '{query}' ({total} total matches, showing {len(entries)}):", ""]
    for i, entry in enumerate(entries, start=1):
        parts.append(_format_paper(_parse_entry(entry), index=i))
        parts.append("")
    return "\n".join(parts)


@mcp.tool()
async def arxiv_get_paper(arxiv_id: str) -> str:
    """Fetch full metadata and abstract for a specific arXiv paper by its ID.

    Args:
        arxiv_id: The arXiv identifier, e.g. "1706.03762" (Attention Is All
            You Need), optionally with version suffix like "1706.03762v2".
            Bare IDs, "arxiv:1706.03762", or full URLs also work.

    Returns:
        Formatted paper record (title, authors, dates, links, abstract),
        or an error message if the paper is not found.
    """
    # Normalize the ID: accept URLs / "arxiv:" prefixes / bare IDs
    raw = arxiv_id.strip()
    if "arxiv.org" in raw:
        raw = raw.rsplit("/", 1)[-1]
    if raw.lower().startswith("arxiv:"):
        raw = raw[len("arxiv:"):]

    params = {"id_list": raw, "max_results": 1}
    try:
        xml_text = await asyncio.to_thread(_fetch_arxiv, params)
    except Exception as e:
        return f"[ERROR]: arXiv request failed: {e}"

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        return f"[ERROR]: Failed to parse arXiv API response: {e}"

    entries = root.findall(f"{ATOM_NS}entry")
    if not entries:
        return f"[ERROR]: No arXiv paper found for id '{arxiv_id}'."

    return _format_paper(_parse_entry(entries[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="arXiv Search MCP Server")
    parser.add_argument(
        "--transport",
        type=str,
        default="stdio",
        help="Transport method: 'stdio' or 'http' (default: stdio)",
    )
    parser.add_argument(
        "--port", type=int, default=8081,
        help="Port to use when running with HTTP transport (default: 8081)",
    )
    parser.add_argument(
        "--path", type=str, default="/mcp",
        help="URL path to use when running with HTTP transport (default: /mcp)",
    )
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio", show_banner=False)
    else:
        mcp.run(
            transport="streamable-http",
            port=args.port,
            path=args.path,
            show_banner=False,
        )
