# SPDX-FileCopyrightText: 2025 MiromindAI
#
# SPDX-License-Identifier: Apache-2.0

"""IEEE Xplore search MCP server.

Provides article search/retrieval tools for IEEE-published content (journals,
magazines, and conference proceedings, DOI prefix 10.1109) backed by the
public Crossref REST API. No API key required.

Coverage note: Crossref indexes the metadata (title, authors, venue, year,
DOI, abstract when available, citation count) of IEEE-published works. The
full text lives on IEEE Xplore (some content is paywalled); use the
browsing/scraping tools or read_file for PDFs you have local access to.

Tools:
- ieee_search: search IEEE articles by topic/keyword/venue
- ieee_get_article: fetch full metadata for a specific IEEE DOI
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

mcp = FastMCP("ieee-mcp-server")

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
IEEE_PREFIX = "10.1109"  # all IEEE DOIs start with this
USER_AGENT = "MiroFlow-ieee-mcp-server/0.1 (research agent tool; polite pool)"

# Crossref asks clients to pace requests (~1s) and identify themselves
_last_request_ts = 0.0
_MIN_REQUEST_INTERVAL_S = 1.0


def _throttle():
    global _last_request_ts
    elapsed = time.monotonic() - _last_request_ts
    if elapsed < _MIN_REQUEST_INTERVAL_S:
        time.sleep(_MIN_REQUEST_INTERVAL_S - elapsed)
    _last_request_ts = time.monotonic()


def _strip_jats(abstract: str) -> str:
    """Crossref abstracts are often JATS XML; reduce to plain text."""
    if not abstract:
        return ""
    try:
        root = ET.fromstring(f"<a>{abstract}</a>")
        return " ".join("".join(root.itertext()).split())
    except ET.ParseError:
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
async def ieee_search(
    query: str = "",
    max_results: int = 5,
    year_from: int | None = None,
    sort_by: str = "relevance",
    venue: str = "",
) -> str:
    """Search IEEE Xplore articles (journals, magazines, conference proceedings)
    published by the Institute of Electrical and Electronics Engineers.

    Covers IEEE-published research indexed by Crossref (DOI prefix 10.1109),
    including venues like IEEE TPAMI, TVLSI, TC, JSAC, ISSCC, VLSI symposia,
    ICASSP, and many IEEE conference proceedings. At least one of `query`
    or `venue` must be provided.

    Args:
        query: Search terms, e.g. "systolic array accelerator" or
            "transformer inference edge NPU". Optional if venue is given.
        max_results: Maximum number of articles to return (1-50). Defaults to 5.
        year_from: Optional earliest publication year filter, e.g. 2023.
        sort_by: "relevance" (default) or "pub-date" (newest first).
        venue: Optional venue/proceedings filter, e.g. "ISSCC" or
            "International Conference on Computer Design".

    Returns:
        Formatted list of IEEE articles. Returns an error message if the
        search fails.
    """
    max_results = max(1, min(int(max_results), 50))
    if not query and not venue:
        return "[ERROR]: Provide at least one of 'query' or 'venue'."

    params = {
        "filter": f"prefix:{IEEE_PREFIX}",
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
        return f"[ERROR]: IEEE (Crossref) search request failed: {e}"

    items = (data.get("message") or {}).get("items") or []
    total = (data.get("message") or {}).get("total-results", "?")
    if not items:
        return f"No IEEE articles found for query: {query or venue}"

    parts = [
        f"IEEE article search results for '{query or venue}' "
        f"({total} total matches, showing {len(items)}):",
        "",
    ]
    for i, item in enumerate(items, start=1):
        parts.append(_format_article(item, index=i))
        parts.append("")
    return "\n".join(parts)


@mcp.tool()
async def ieee_get_article(doi: str) -> str:
    """Fetch full metadata for a specific IEEE article by its DOI.

    Args:
        doi: The DOI, e.g. "10.1109/TC.2023.1234567". A "https://doi.org/"
            or "https://ieeexplore.ieee.org/document/..." URL also works.

    Returns:
        Formatted article record (title, authors, venue, date, citations,
        DOI, URL, abstract), or an error message if not found.
    """
    raw = doi.strip()
    if raw.lower().startswith("https://doi.org/"):
        raw = raw[len("https://doi.org/"):]
    elif "ieeexplore.ieee.org" in raw:
        # Crossref lookup by DOI is more reliable than scraping Xplore URLs
        return (
            "[ERROR]: IEEE Xplore document URLs are not DOIs. Please provide "
            "the DOI (e.g. 10.1109/...) -- find it on the article page or via "
            "ieee_search."
        )
    if raw.lower().startswith("doi:"):
        raw = raw[len("doi:"):]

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
        return f"[ERROR]: IEEE article lookup failed: {e}"

    if not item.get("DOI"):
        return f"[ERROR]: No Crossref record found for DOI '{raw}'."

    return _format_article(item)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IEEE Search MCP Server")
    parser.add_argument(
        "--transport",
        type=str,
        default="stdio",
        help="Transport method: 'stdio' or 'http' (default: stdio)",
    )
    parser.add_argument(
        "--port", type=int, default=8083,
        help="Port to use when running with HTTP transport (default: 8083)",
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
