# SPDX-FileCopyrightText: 2025 MiromindAI
#
# SPDX-License-Identifier: Apache-2.0

"""ACM Digital Library search MCP server.

Provides article search/retrieval tools for ACM-published content (journals
and conference proceedings, DOI prefix 10.1145) backed by the public
Crossref REST API. No API key required.

Coverage note: Crossref indexes the metadata (title, authors, venue, year,
DOI, abstract when available, citation count) of essentially all ACM
articles. ACM editorial content (Spotlights, news, blog posts) is NOT in
Crossref; use the browsing/scrape tools for those pages.

Tools:
- acm_search: search ACM-published articles by topic/keyword
- acm_get_article: fetch full metadata for a specific ACM DOI
"""

import argparse
import asyncio
import os
import re
import time
import xml.etree.ElementTree as ET

import requests
from fastmcp import FastMCP

from src.logging.logger import setup_mcp_logging

# Initialize logging like the other MCP servers do
setup_mcp_logging(tool_name=os.path.basename(__file__))

mcp = FastMCP("acm-mcp-server")

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
ACM_PREFIX = "10.1145"  # all ACM DOIs start with this
USER_AGENT = "MiroFlow-acm-mcp-server/0.1 (research agent tool; polite pool)"

# Crossref asks clients to pace requests (~1s) and identify themselves
_last_request_ts = 0.0
_MIN_REQUEST_INTERVAL_S = 1.0


def _throttle():
    global _last_request_ts
    elapsed = time.monotonic() - _last_request_ts
    if elapsed < _MIN_REQUEST_INTERVAL_S:
        time.sleep(_MIN_REQUEST_INTERVAL_S - elapsed)
    _last_request_ts = time.monotonic()


def _fetch_crossref(params: dict) -> dict:
    _throttle()
    resp = requests.get(
        CROSSREF_WORKS_URL,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def _strip_jats(abstract: str) -> str:
    """Crossref abstracts are often JATS XML; reduce to plain text."""
    if not abstract:
        return ""
    try:
        # Wrap in a root element in case of fragments
        root = ET.fromstring(f"<a>{abstract}</a>")
        return " ".join("".join(root.itertext()).split())
    except ET.ParseError:
        # Not XML (or malformed): strip any residual tags defensively
        return " ".join(re.sub(r"<[^>]+>", " ", abstract).split())


def _first(obj, key, default=""):
    val = obj.get(key)
    if isinstance(val, list) and val:
        return val[0]
    return val if val is not None else default


def _date_str(obj: dict) -> str:
    for key in ("published-print", "published-online", "issued", "created"):
        parts = (obj.get(key) or {}).get("date-parts")
        if parts and parts[0]:
            year = parts[0][0]
            month = parts[0][1] if len(parts) > 1 and parts[0][1] else None
            day = parts[0][2] if len(parts) > 2 and parts[0][2] else None
            return "-".join(str(x) for x in (year, month, day) if x)
    return ""


def _format_article(item: dict, index: int | None = None) -> str:
    prefix = f"[{index}] " if index is not None else ""
    title = _first(item, "title", "(untitled)")
    authors = []
    for a in item.get("author", []) or []:
        given = (a.get("given") or "").strip()
        family = (a.get("family") or "").strip()
        name = f"{given} {family}".strip() or (a.get("name") or "").strip()
        if name:
            authors.append(name)
    venue = _first(item, "container-title", "")
    doi = item.get("DOI", "")
    url = item.get("URL", f"https://doi.org/{doi}" if doi else "")
    pub_type = item.get("type", "")
    citations = item.get("is-referenced-by-count", 0)

    lines = [
        f"{prefix}Title: {title}",
        f"Authors: {', '.join(authors[:15])}"
        + (f", et al. ({len(authors)} authors)" if len(authors) > 15 else ""),
        f"Venue: {venue}" if venue else "",
        f"Type: {pub_type}" if pub_type else "",
        f"Published: {_date_str(item)}",
        f"Citations (Crossref): {citations}",
        f"DOI: {doi}",
        f"URL: {url}",
    ]
    abstract = _strip_jats(item.get("abstract", ""))
    if abstract:
        if len(abstract) > 2000:
            abstract = abstract[:2000] + "..."
        lines.append(f"Abstract: {abstract}")
    return "\n".join(line for line in lines if line)


@mcp.tool()
async def acm_search(
    query: str = "",
    max_results: int = 5,
    year_from: int | None = None,
    sort_by: str = "relevance",
    venue: str = "",
) -> str:
    """Search ACM Digital Library articles (journals and conference proceedings)
    published by the Association for Computing Machinery.

    Covers ACM-published research articles indexed by Crossref (DOI prefix
    10.1145), including venues like TOG, TOGS, TSQL, CACM, CSUR, and ACM
    conference proceedings (CHI, SIGCOMM, ISCA, MICRO, KDD, etc.). Returns
    metadata: title, authors, venue, year, DOI, URL, abstract (when indexed),
    and citation count. Does NOT cover ACM editorial content (Spotlights,
    news, blog posts) -- use web browsing/scraping tools for those.

    At least one of `query` or `venue` must be provided.

    Args:
        query: Search terms, e.g. "neural processing unit accelerator".
            Optional if venue is given.
        max_results: Maximum number of articles to return (1-50). Defaults to 5.
        year_from: Optional earliest publication year filter, e.g. 2023.
        sort_by: "relevance" (default) or "pub-date" (newest first).
        venue: Optional venue/proceedings filter matched against the
            publication container title. Use the FULL proceedings name, not
            just the acronym: e.g. "International Conference on Architectural
            Support for Programming Languages and Operating Systems" (ASPLOS)
            or "Proceedings of the ACM on Management of Data" (SIGMOD
            2023+; use "Management of Data" for older SIGMOD proceedings).
            Bare acronyms like "ASPLOS" only match proceedings whose title
            literally contains the acronym (mostly older volumes).

    Returns:
        Formatted list of ACM articles. Returns an error message if the
        search fails.
    """
    max_results = max(1, min(int(max_results), 50))
    if not query and not venue:
        return "[ERROR]: Provide at least one of 'query' or 'venue'."

    params = {
        "filter": f"prefix:{ACM_PREFIX}",
        "rows": max_results,
        "sort": "pub-date" if sort_by.lower().strip() == "pub-date" else "relevance",
        "order": "desc",
        "select": "DOI,title,author,container-title,published,published-print,"
        "published-online,issued,created,type,abstract,URL,is-referenced-by-count",
    }
    if query:
        params["query.bibliographic"] = query
    if venue:
        params["query.container-title"] = venue
    if year_from:
        try:
            year = int(year_from)
        except (TypeError, ValueError):
            return f"[ERROR]: year_from must be an integer year, got {year_from!r}"
        params["filter"] += f",from-pub-date:{year}-01-01"

    try:
        data = await asyncio.to_thread(_fetch_crossref, params)
    except Exception as e:
        return f"[ERROR]: ACM (Crossref) search request failed: {e}"

    items = (data.get("message") or {}).get("items") or []
    total = (data.get("message") or {}).get("total-results", "?")
    if not items:
        return f"No ACM articles found for query: {query or venue}"

    parts = [
        f"ACM article search results for '{query or venue}' "
        f"({total} total matches, showing {len(items)}):",
        "",
    ]
    for i, item in enumerate(items, start=1):
        parts.append(_format_article(item, index=i))
        parts.append("")
    return "\n".join(parts)


@mcp.tool()
async def acm_get_article(doi: str) -> str:
    """Fetch full metadata for a specific ACM article by its DOI.

    Args:
        doi: The DOI, e.g. "10.1145/3716368.3735205". A "https://doi.org/"
            or "https://dl.acm.org/doi/..." URL also works.

    Returns:
        Formatted article record (title, authors, venue, date, citations,
        DOI, URL, abstract), or an error message if not found.
    """
    raw = doi.strip()
    if raw.lower().startswith("https://doi.org/"):
        raw = raw[len("https://doi.org/"):]
    elif "dl.acm.org/doi/" in raw:
        raw = raw.split("dl.acm.org/doi/")[-1]
    if raw.lower().startswith("doi:"):
        raw = raw[len("doi:"):]

    # Direct work lookup endpoint
    try:
        _throttle()
        resp = requests.get(
            f"{CROSSREF_WORKS_URL}/{raw}",
            headers={"User-Agent": USER_AGENT},
            timeout=60,
        )
        if resp.status_code == 404:
            return f"[ERROR]: No Crossref record found for DOI '{raw}'."
        resp.raise_for_status()
        item = resp.json().get("message") or {}
    except Exception as e:
        return f"[ERROR]: ACM article lookup failed: {e}"

    if not item.get("DOI"):
        return f"[ERROR]: No Crossref record found for DOI '{raw}'."

    return _format_article(item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ACM Search MCP Server")
    parser.add_argument(
        "--transport",
        type=str,
        default="stdio",
        help="Transport method: 'stdio' or 'http' (default: stdio)",
    )
    parser.add_argument(
        "--port", type=int, default=8082,
        help="Port to use when running with HTTP transport (default: 8082)",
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
