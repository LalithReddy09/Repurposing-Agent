"""Build objective ground truth from ClinicalTrials.gov.

A repurposing event = a trial that started inside the evaluation window
testing an ALREADY-APPROVED drug against a condition that PrimeKG does not
record as an indication or off-label use for that drug.

Because the agent only sees knowledge up to the cutoff, any such pair it
proposes that later shows up here is a genuine prospective hit.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd
import requests

from . import config as C

_FIELDS = [
    "NCTId",
    "BriefTitle",
    "Condition",
    "InterventionName",
    "InterventionType",
    "StartDate",
    "Phase",
    "OverallStatus",
    "StudyType",
]

_RAW_JSON = C.RAW / "ctgov_window.jsonl"
_CHUNK_DIR = C.RAW / "ctgov_chunks"
_PAIRS_CSV = C.PROC / "ctgov_pairs.csv"

_PAREN = re.compile(r"\([^)]*\)")
_DOSE = re.compile(
    r"\b\d+(\.\d+)?\s?(mg|mcg|g|ml|iu|%|mg/kg|mg/m2|units?)\b", re.I
)
_NOISE = re.compile(
    r"\b(tablet|tablets|capsule|capsules|injection|infusion|oral|iv|placebo|"
    r"solution|suspension|film|coated|extended|release|sodium|hydrochloride|"
    r"hcl|sulfate|citrate|maleate|besylate|tartrate|acetate|phosphate|"
    r"succinate|fumarate|mesylate|dihydrate|monohydrate|arm|group|cohort)\b",
    re.I,
)


def normalise_drug(name: str) -> str:
    """Reduce a trial intervention string to a comparable ingredient token."""
    s = str(name).lower()
    s = _PAREN.sub(" ", s)
    s = _DOSE.sub(" ", s)
    s = _NOISE.sub(" ", s)
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalise_condition(name: str) -> str:
    s = str(name).lower()
    s = _PAREN.sub(" ", s)
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------- download
def _months(start: str, end: str) -> List[Tuple[str, str, str]]:
    """[(label, first_day, last_day), ...] covering [start, end] by month."""
    y0, m0 = int(start[:4]), int(start[5:7])
    y1, m1 = int(end[:4]), int(end[5:7])
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        if m == 12:
            ny, nm = y + 1, 1
        else:
            ny, nm = y, m + 1
        last = (datetime(ny, nm, 1) - timedelta(days=1)).day
        out.append((f"{y:04d}-{m:02d}", f"{y:04d}-{m:02d}-01", f"{y:04d}-{m:02d}-{last:02d}"))
        y, m = ny, nm
    return out


def _fetch_range(first: str, last: str, dest: Path, *, verbose: bool) -> int:
    """Download one date range into `dest`, atomically. Returns study count."""
    params = {
        "filter.advanced": f"AREA[StartDate]RANGE[{first},{last}]",
        "query.term": "AREA[StudyType]INTERVENTIONAL",
        "fields": "|".join(_FIELDS),
        "pageSize": C.CTGOV_PAGE_SIZE,
    }
    tmp = dest.with_suffix(dest.suffix + ".part")
    written, token = 0, None
    with tmp.open("w") as fh:
        while True:
            if token:
                params["pageToken"] = token
            else:
                params.pop("pageToken", None)
            for attempt in range(8):
                try:
                    r = requests.get(C.CTGOV_API, params=params, timeout=120)
                    r.raise_for_status()
                    break
                except Exception as e:
                    if attempt == 7:
                        tmp.unlink(missing_ok=True)
                        raise
                    if verbose:
                        print(f"    retry {attempt + 1}: {type(e).__name__}")
                    time.sleep(min(2 ** attempt, 30))
            payload = r.json()
            studies = payload.get("studies", [])
            for st in studies:
                fh.write(json.dumps(st) + "\n")
            written += len(studies)
            token = payload.get("nextPageToken")
            if not token or not studies:
                break
    tmp.replace(dest)
    return written


def download_window(
    start: str = C.EVAL_WINDOW_START,
    end: str = C.EVAL_WINDOW_END,
    *,
    force: bool = False,
    verbose: bool = True,
) -> int:
    """Download the window one month at a time, resuming where it left off.

    Each month lands in its own file under data/raw/ctgov_chunks/. A month is
    written only when it completes, so an interruption costs minutes, not
    hours, and a rerun picks up from the first missing month.
    """
    _CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    chunks = _months(start, end)
    if force:
        for label, _, _ in chunks:
            (_CHUNK_DIR / f"{label}.jsonl").unlink(missing_ok=True)

    total = 0
    done = 0
    for label, first, last in chunks:
        dest = _CHUNK_DIR / f"{label}.jsonl"
        if dest.exists():
            n = sum(1 for _ in dest.open())
            total += n
            done += 1
            if verbose:
                print(f"[ctgov] {label}: cached ({n})")
            continue
        n = _fetch_range(first, last, dest, verbose=verbose)
        total += n
        done += 1
        if verbose:
            print(f"[ctgov] {label}: {n} studies  ({done}/{len(chunks)} months, {total} total)")

    # stitch the chunks into the flat file the rest of the code expects
    tmp = _RAW_JSON.with_suffix(_RAW_JSON.suffix + ".part")
    with tmp.open("w") as out:
        for label, _, _ in chunks:
            src = _CHUNK_DIR / f"{label}.jsonl"
            if src.exists():
                out.write(src.read_text())
    tmp.replace(_RAW_JSON)
    if verbose:
        print(f"[ctgov] {total} studies across {len(chunks)} months -> {_RAW_JSON}")
    return total


def _extract(study: dict) -> List[Tuple[str, str, str, str]]:
    """(drug, condition, nct_id, start_date) rows from one study record."""
    ps = study.get("protocolSection", study)
    ident = ps.get("identificationModule", {})
    nct = ident.get("nctId", "")
    conds = ps.get("conditionsModule", {}).get("conditions", []) or []
    status = ps.get("statusModule", {})
    start = (status.get("startDateStruct") or {}).get("date", "")
    arms = ps.get("armsInterventionsModule", {}).get("interventions", []) or []
    drugs = [
        i.get("name", "")
        for i in arms
        if str(i.get("type", "")).upper() in {"DRUG", "BIOLOGICAL"}
    ]
    rows = []
    for d in drugs:
        dn = normalise_drug(d)
        if not dn or len(dn) < 3:
            continue
        for c in conds:
            cn = normalise_condition(c)
            if cn:
                rows.append((dn, cn, nct, start))
    return rows


def build_pairs(*, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Flat table of (drug, condition, nct_id, start_date) in the window."""
    if _PAIRS_CSV.exists() and not force:
        return pd.read_csv(_PAIRS_CSV)
    if not _RAW_JSON.exists():
        raise FileNotFoundError("run download_window() first")
    rows: List[Tuple[str, str, str, str]] = []
    with _RAW_JSON.open() as fh:
        for line in fh:
            rows.extend(_extract(json.loads(line)))
    df = pd.DataFrame(rows, columns=["drug", "condition", "nct_id", "start_date"])
    df = df.drop_duplicates()
    df.to_csv(_PAIRS_CSV, index=False)
    if verbose:
        print(
            f"[ctgov] {len(df)} drug-condition rows, "
            f"{df.drug.nunique()} drugs, {df.condition.nunique()} conditions"
        )
    return df


def ground_truth(
    approved_drugs: Iterable[str],
    known: Set[Tuple[str, str]],
    *,
    disease_aliases: Dict[str, str] | None = None,
    drug_aliases: Dict[str, str] | None = None,
) -> Dict[str, Set[str]]:
    """disease -> set of drugs newly trialled for it inside the window.

    Restricted to drugs already approved before the window (so these are
    repurposings, not new molecules) and to pairs PrimeKG did not already
    record as a therapeutic link.
    """
    df = build_pairs(verbose=False)
    approved = {str(d).strip().lower() for d in approved_drugs}
    d_alias = disease_aliases or {}
    r_alias = drug_aliases or {}
    out: Dict[str, Set[str]] = {}
    for drug, cond in zip(df.drug, df.condition):
        drug = r_alias.get(drug, drug)
        if drug not in approved:
            continue
        dis = d_alias.get(cond, cond)
        if (drug, dis) in known:
            continue
        out.setdefault(dis, set()).add(drug)
    return out