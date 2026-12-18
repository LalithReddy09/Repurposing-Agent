"""Match ClinicalTrials.gov strings to PrimeKG names, and report how well.

This is the step most likely to quietly ruin the study. Trial records say
"Type 2 Diabetes Mellitus"; PrimeKG says "type 2 diabetes mellitus" or
"diabetes mellitus, noninsulin-dependent". If matching is poor, ground truth
is thin and every score is wrong. So we measure the match rate, report it in
the paper, and build an alias map that the ground-truth step consumes.

  python -m src.match                 # report + write alias maps
  python -m src.match --review 40     # print fuzzy matches to eyeball
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Dict, List, Sequence, Tuple

from . import config as C
from . import ctgov, primekg

DISEASE_ALIAS = C.PROC / "disease_alias.json"
DRUG_ALIAS = C.PROC / "drug_alias.json"
REPORT = C.RESULTS / "match_report.json"

# strip words that differ between registries but carry no meaning
_STOP = re.compile(
    r"\b(disease|diseases|disorder|disorders|syndrome|syndromes|condition|"
    r"conditions|type|stage|chronic|acute|primary|secondary|idiopathic|"
    r"unspecified|nos|adult|adults|paediatric|pediatric|childhood|juvenile|"
    r"severe|mild|moderate|advanced|early|late|recurrent|refractory|"
    r"metastatic|malignant|benign)\b",
    re.I,
)


# strings that are not drugs at all; counting them in the denominator makes
# the reported match rate look far worse than it is
_NON_DRUG = re.compile(
    r"^(placebo|saline|normal saline|vehicle|sham|control|standard of care|"
    r"usual care|no intervention|best supportive care|dextrose|water|"
    r"matching placebo|placebo comparator|observation|none|other)$",
    re.I,
)

# combination arms: "drug a + drug b", "a/b", "a and b", "a plus b"
_SPLIT = re.compile(r"\s*(?:\+|/|\band\b|\bplus\b|\bwith\b|,)\s*", re.I)


def is_non_drug(s: str) -> bool:
    return bool(_NON_DRUG.match(str(s).strip()))


def components(s: str) -> List[str]:
    """Split a combination arm into its individual ingredient strings."""
    parts = [p.strip() for p in _SPLIT.split(str(s)) if p and p.strip()]
    return [p for p in parts if len(p) >= 3]


def canon(s: str) -> str:
    """Aggressive canonical form used only for matching, never for display."""
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = _STOP.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _index(names: Sequence[str]) -> Dict[str, str]:
    """canonical form -> original name (first wins, deterministically)."""
    out: Dict[str, str] = {}
    for n in sorted(set(names)):
        c = canon(n)
        if c and c not in out:
            out[c] = n
    return out


def _fuzzy(
    needle: str, index: Dict[str, str], *, cutoff: float = 0.92
) -> Tuple[str, float] | None:
    """Closest canonical key above cutoff. Blocked on first token for speed."""
    if not needle:
        return None
    head = needle.split(" ", 1)[0]
    best, best_r = None, 0.0
    for key in index:
        if not key.startswith(head[:4]):
            continue
        r = SequenceMatcher(None, needle, key).ratio()
        if r > best_r:
            best, best_r = key, r
    if best is not None and best_r >= cutoff:
        return best, best_r
    return None


def build(
    *, fuzzy: bool = True, cutoff: float = 0.92, verbose: bool = True
) -> dict:
    pairs = ctgov.build_pairs(verbose=False)
    kg_dis = primekg.disease_vocabulary()
    kg_drug = primekg.drug_vocabulary()

    dis_index = _index(kg_dis)
    drug_index = _index(kg_drug)

    trial_dis = sorted(set(pairs.condition))
    trial_drug = sorted(set(pairs.drug))

    dis_map: Dict[str, str] = {}
    drug_map: Dict[str, str] = {}
    dis_fuzzy: List[Tuple[str, str, float]] = []
    drug_fuzzy: List[Tuple[str, str, float]] = []

    for cond in trial_dis:
        c = canon(cond)
        if c in dis_index:
            dis_map[cond] = dis_index[c]
        elif fuzzy:
            hit = _fuzzy(c, dis_index, cutoff=cutoff)
            if hit:
                dis_map[cond] = dis_index[hit[0]]
                dis_fuzzy.append((cond, dis_index[hit[0]], hit[1]))

    n_non_drug = 0
    for drug in trial_drug:
        if is_non_drug(drug):
            n_non_drug += 1
            continue
        c = canon(drug)
        if c in drug_index:
            drug_map[drug] = drug_index[c]
            continue
        # combination arms: match on the first ingredient that resolves
        hit_comp = None
        for part in components(drug):
            cp = canon(part)
            if cp in drug_index:
                hit_comp = drug_index[cp]
                break
        if hit_comp:
            drug_map[drug] = hit_comp
            continue
        if fuzzy:
            hit = _fuzzy(c, drug_index, cutoff=cutoff)
            if hit:
                drug_map[drug] = drug_index[hit[0]]
                drug_fuzzy.append((drug, drug_index[hit[0]], hit[1]))

    # weight by how often each string appears, not just how many are unique
    cond_freq = Counter(pairs.condition)
    drug_freq = Counter(pairs.drug)
    rows_total = len(pairs)
    rows_matched = sum(
        1
        for c, d in zip(pairs.condition, pairs.drug)
        if c in dis_map and d in drug_map
    )

    report = {
        "trial_conditions_unique": len(trial_dis),
        "trial_conditions_matched": len(dis_map),
        "trial_conditions_match_rate": round(len(dis_map) / max(len(trial_dis), 1), 4),
        "trial_conditions_matched_weighted": round(
            sum(cond_freq[c] for c in dis_map) / max(sum(cond_freq.values()), 1), 4
        ),
        "trial_drugs_unique": len(trial_drug),
        "trial_drugs_non_drug_strings": n_non_drug,
        "trial_drugs_candidate": len(trial_drug) - n_non_drug,
        "trial_drugs_matched": len(drug_map),
        "trial_drugs_match_rate": round(len(drug_map) / max(len(trial_drug), 1), 4),
        "trial_drugs_match_rate_excl_nondrug": round(
            len(drug_map) / max(len(trial_drug) - n_non_drug, 1), 4
        ),
        "trial_drugs_matched_weighted": round(
            sum(drug_freq[d] for d in drug_map) / max(sum(drug_freq.values()), 1), 4
        ),
        "rows_total": rows_total,
        "rows_fully_matched": rows_matched,
        "rows_match_rate": round(rows_matched / max(rows_total, 1), 4),
        "fuzzy_disease_pairs": len(dis_fuzzy),
        "fuzzy_drug_pairs": len(drug_fuzzy),
        "fuzzy_cutoff": cutoff,
        "kg_diseases": len(kg_dis),
        "kg_drugs": len(kg_drug),
        "top_unmatched_conditions": [
            c for c, _ in cond_freq.most_common(2000) if c not in dis_map
        ][:40],
        "top_unmatched_drugs": [
            d for d, _ in drug_freq.most_common(2000) if d not in drug_map
        ][:40],
    }

    DISEASE_ALIAS.write_text(json.dumps(dis_map, indent=2))
    DRUG_ALIAS.write_text(json.dumps(drug_map, indent=2))
    (C.PROC / "fuzzy_disease_review.json").write_text(
        json.dumps(dis_fuzzy[:500], indent=2)
    )
    (C.PROC / "fuzzy_drug_review.json").write_text(
        json.dumps(drug_fuzzy[:500], indent=2)
    )
    REPORT.write_text(json.dumps(report, indent=2))

    if verbose:
        print(f"[match] conditions: {report['trial_conditions_matched']}/"
              f"{report['trial_conditions_unique']} unique "
              f"({report['trial_conditions_match_rate']:.1%}), "
              f"weighted {report['trial_conditions_matched_weighted']:.1%}")
        print(f"[match] drugs:      {report['trial_drugs_matched']}/"
              f"{report['trial_drugs_candidate']} candidate strings "
              f"({report['trial_drugs_match_rate_excl_nondrug']:.1%}), "
              f"weighted {report['trial_drugs_matched_weighted']:.1%} "
              f"[{n_non_drug} placebo/non-drug strings excluded]")
        print(f"[match] rows fully matched: {rows_matched}/{rows_total} "
              f"({report['rows_match_rate']:.1%})")
        print(f"[match] fuzzy: {len(dis_fuzzy)} diseases, {len(drug_fuzzy)} drugs "
              f"(cutoff {cutoff}) -> review files in {C.PROC}")
        print(f"[match] wrote {DISEASE_ALIAS.name}, {DRUG_ALIAS.name}, {REPORT.name}")
    return report


def review(n: int = 40) -> None:
    """Print a sample of fuzzy matches so you can sanity-check them by eye."""
    for kind in ("disease", "drug"):
        p = C.PROC / f"fuzzy_{kind}_review.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        print(f"\n=== fuzzy {kind} matches (showing {min(n, len(rows))}) ===")
        for a, b, r in rows[:n]:
            print(f"  {r:.3f}  {a!r:45s} -> {b!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fuzzy", action="store_true")
    ap.add_argument("--cutoff", type=float, default=0.92)
    ap.add_argument("--review", type=int, default=0)
    a = ap.parse_args()
    build(fuzzy=not a.no_fuzzy, cutoff=a.cutoff)
    if a.review:
        review(a.review)


if __name__ == "__main__":
    main()