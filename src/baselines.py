"""Baselines the agent must beat.

The popularity baseline matters most: in repurposing, simply naming the
most-trialled drugs scores surprisingly well, and papers that omit it
overstate their method. We include it deliberately.
"""
from __future__ import annotations

import random
from typing import Dict, List

from . import config as C
from . import llm, primekg, pubmed
from .agent import SYSTEM


def random_baseline(
    drug_pool: List[str], known: List[str], *, k: int = C.TOP_K, seed: int = C.SEED
) -> List[str]:
    rng = random.Random(seed)
    pool = [d for d in drug_pool if d not in set(known)]
    return rng.sample(pool, min(k, len(pool)))


def popularity_baseline(
    popularity: Dict[str, int], known: List[str], *, k: int = C.TOP_K
) -> List[str]:
    """Most frequently trialled drugs overall, ignoring the disease."""
    banned = set(known)
    ranked = sorted(popularity.items(), key=lambda kv: -kv[1])
    return [d for d, _ in ranked if d not in banned][:k]


def kg_baseline(
    disease: str, drug_pool: List[str], known: List[str], *, k: int = C.TOP_K
) -> List[str]:
    """Training-free graph heuristic (Adamic-Adar over shared neighbours)."""
    scores = primekg.shared_neighbour_scores(disease, drug_pool)
    banned = set(known)
    ranked = sorted(
        ((d, s) for d, s in scores.items() if d not in banned), key=lambda kv: -kv[1]
    )
    return [d for d, _ in ranked[:k]]


_LLM_ONLY = """Disease: {disease}

Name up to {k} already-approved drugs, chosen ONLY from the list below, that
are not currently used for this disease but that you believe are worth
testing for it. Rely on your own knowledge; no external evidence is provided.

DRUGS YOU MAY PROPOSE:
{drugs}

ALREADY-KNOWN treatments — do NOT propose these:
{known}

Return ONLY a JSON array of drug names: ["drug a", "drug b", ...]
"""


def llm_only_baseline(
    disease: str,
    drug_pool: List[str],
    known: List[str],
    *,
    k: int = C.TOP_K,
    pool_cap: int = 600,
) -> List[str]:
    prompt = _LLM_ONLY.format(
        disease=disease,
        k=k,
        drugs=", ".join(drug_pool[:pool_cap]),
        known=", ".join(known) if known else "(none recorded)",
    )
    try:
        raw = llm.complete_json(prompt, SYSTEM, temperature=0.0)
    except Exception as e:
        print(f"  [llm-only] failed for {disease!r}: {e}")
        return []
    if not isinstance(raw, list):
        return []
    return [str(x).strip().lower() for x in raw if isinstance(x, (str, int))][:k]


_LIT_ONLY = """Disease: {disease}

LITERATURE (all published on or before {cutoff}):
{lit}

Name up to {k} already-approved drugs from the list below worth testing for
this disease, based only on the literature above.

DRUGS YOU MAY PROPOSE:
{drugs}

ALREADY-KNOWN treatments — do NOT propose these:
{known}

Return ONLY a JSON array of drug names.
"""


def literature_only_baseline(
    disease: str,
    drug_pool: List[str],
    known: List[str],
    *,
    k: int = C.TOP_K,
    pool_cap: int = 600,
) -> List[str]:
    lit = pubmed.evidence_block(
        f'("{disease}"[Title/Abstract]) AND (treatment OR therapy OR mechanism)',
        k=8,
        max_date=C.KNOWLEDGE_CUTOFF,
    )
    prompt = _LIT_ONLY.format(
        disease=disease,
        cutoff=C.KNOWLEDGE_CUTOFF,
        lit=lit[:12000],
        k=k,
        drugs=", ".join(drug_pool[:pool_cap]),
        known=", ".join(known) if known else "(none recorded)",
    )
    try:
        raw = llm.complete_json(prompt, SYSTEM, temperature=0.0)
    except Exception as e:
        print(f"  [lit-only] failed for {disease!r}: {e}")
        return []
    if not isinstance(raw, list):
        return []
    return [str(x).strip().lower() for x in raw if isinstance(x, (str, int))][:k]
