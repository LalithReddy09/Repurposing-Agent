"""Date-filtered PubMed retrieval.

Critical for the temporal protocol: every literature search the agent makes
is hard-capped at the knowledge cutoff, so the agent cannot read about a
repurposing that was only published inside the evaluation window.
"""
from __future__ import annotations

import sqlite3
import time
import xml.etree.ElementTree as ET
from typing import Dict, List

import requests

from . import config as C

_DB = C.PROC / "pubmed_cache.sqlite"


def _con() -> sqlite3.Connection:
    con = sqlite3.connect(_DB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS q (k TEXT PRIMARY KEY, payload TEXT, ts REAL)"
    )
    return con


def _get(url: str, params: dict, *, retries: int = 6) -> requests.Response:
    if C.PUBMED_EMAIL:
        params.setdefault("email", C.PUBMED_EMAIL)
    if C.PUBMED_API_KEY:
        params.setdefault("api_key", C.PUBMED_API_KEY)
    delay = 1.0
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=90)
            r.raise_for_status()
            return r
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError("unreachable")


def search(
    term: str,
    *,
    max_date: str = C.KNOWLEDGE_CUTOFF,
    retmax: int = 20,
) -> List[str]:
    """PMIDs for `term`, published on or before `max_date`."""
    key = f"search::{term}::{max_date}::{retmax}"
    con = _con()
    row = con.execute("SELECT payload FROM q WHERE k=?", (key,)).fetchone()
    if row:
        con.close()
        return row[0].split(",") if row[0] else []

    r = _get(
        f"{C.EUTILS}/esearch.fcgi",
        {
            "db": "pubmed",
            "term": term,
            "retmax": retmax,
            "retmode": "json",
            "datetype": "pdat",
            "mindate": "1900/01/01",
            "maxdate": max_date.replace("-", "/"),
            "sort": "relevance",
        },
    )
    ids = r.json().get("esearchresult", {}).get("idlist", [])
    con.execute(
        "INSERT OR REPLACE INTO q VALUES (?,?,?)", (key, ",".join(ids), time.time())
    )
    con.commit()
    con.close()
    time.sleep(0.12 if C.PUBMED_API_KEY else 0.4)
    return ids


def fetch_abstracts(pmids: List[str]) -> Dict[str, Dict[str, str]]:
    """pmid -> {title, abstract, year} for the given PMIDs."""
    if not pmids:
        return {}
    key = "fetch::" + ",".join(sorted(pmids))
    con = _con()
    row = con.execute("SELECT payload FROM q WHERE k=?", (key,)).fetchone()
    if row:
        con.close()
        import json as _j

        return _j.loads(row[0])

    r = _get(
        f"{C.EUTILS}/efetch.fcgi",
        {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
    )
    out: Dict[str, Dict[str, str]] = {}
    try:
        root = ET.fromstring(r.text)
    except ET.ParseError:
        return out
    for art in root.iter("PubmedArticle"):
        pmid_el = art.find(".//PMID")
        if pmid_el is None:
            continue
        pmid = pmid_el.text or ""
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(
            ".//ArticleTitle"
        ) is not None else ""
        chunks = [
            "".join(ab.itertext()) for ab in art.findall(".//Abstract/AbstractText")
        ]
        year_el = art.find(".//PubDate/Year")
        out[pmid] = {
            "title": title.strip(),
            "abstract": " ".join(c.strip() for c in chunks)[:4000],
            "year": (year_el.text if year_el is not None else ""),
        }
    import json as _j

    con.execute(
        "INSERT OR REPLACE INTO q VALUES (?,?,?)", (key, _j.dumps(out), time.time())
    )
    con.commit()
    con.close()
    time.sleep(0.12 if C.PUBMED_API_KEY else 0.4)
    return out


def evidence_block(
    term: str, *, k: int = 8, max_date: str = C.KNOWLEDGE_CUTOFF
) -> str:
    """Formatted literature snippet for an agent prompt (cutoff-respecting)."""
    pmids = search(term, max_date=max_date, retmax=k)
    recs = fetch_abstracts(pmids)
    lines = []
    for pmid in pmids:
        rec = recs.get(pmid)
        if not rec:
            continue
        lines.append(
            f"[PMID {pmid}, {rec['year']}] {rec['title']}\n{rec['abstract'][:700]}"
        )
    return "\n\n".join(lines) if lines else "(no literature found before cutoff)"
