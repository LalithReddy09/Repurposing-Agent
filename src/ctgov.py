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
def download_window(
    start: str = C.EVAL_WINDOW_START,
    end: str = C.EVAL_WINDOW_END,
    *,
    force: bool = False,
    verbose: bool = True,
) -> int:
    """Page through every interventional study started in [start, end]."""
    if _RAW_JSON.exists() and not force:
        n = sum(1 for _ in _RAW_JSON.open())
        if verbose:
            print(f"[ctgov] cached: {n} studies in {_RAW_JSON}")
        return n

    params = {
        "filter.advanced": f"AREA[StartDate]RANGE[{start},{end}]",
        "query.term": "AREA[StudyType]INTERVENTIONAL",
        "fields": "|".join(_FIELDS),
        "pageSize": C.CTGOV_PAGE_SIZE,
        "countTotal": "true",
    }
    total_written = 0
    token = None
    tmp = _RAW_JSON.with_suffix(_RAW_JSON.suffix + ".part")
    with tmp.open("w") as fh:
        while True:
            if token:
                params["pageToken"] = token
            for attempt in range(6):
                try:
                    r = requests.get(C.CTGOV_API, params=params, timeout=120)
                    r.raise_for_status()
                    break
                except Exception as e:
                    if attempt == 5:
                        raise
                    print(f"[ctgov] retry {attempt + 1}: {e}")
                    time.sleep(3 * (attempt + 1))
            payload = r.json()
            studies = payload.get("studies", [])
            for s in studies:
                fh.write(json.dumps(s) + "\n")
            total_written += len(studies)
            if verbose and total_written % 2000 < C.CTGOV_PAGE_SIZE:
                print(f"[ctgov] {total_written} studies...")
            token = payload.get("nextPageToken")
            if not token or not studies:
                break
        tmp.replace(_RAW_JSON)
    if verbose:
        print(f"[ctgov] wrote {total_written} studies to {_RAW_JSON}")
    return total_written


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
) -> Dict[str, Set[str]]:
    """disease -> set of drugs newly trialled for it inside the window.

    Restricted to drugs already approved before the window (so these are
    repurposings, not new molecules) and to pairs PrimeKG did not already
    record as a therapeutic link.
    """
    df = build_pairs(verbose=False)
    approved = {str(d).strip().lower() for d in approved_drugs}
    alias = disease_aliases or {}
    out: Dict[str, Set[str]] = {}
    for drug, cond in zip(df.drug, df.condition):
        if drug not in approved:
            continue
        dis = alias.get(cond, cond)
        if (drug, dis) in known:
            continue
        out.setdefault(dis, set()).add(drug)
    return out
