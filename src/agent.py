"""The repurposing agent.

Pipeline per disease
--------------------
  Explorer  : local PrimeKG subgraph around the disease
  Librarian : PubMed evidence, hard-capped at the knowledge cutoff
  Proposer  : ranked candidate drugs, each with a mechanism and the
              specific evidence items it rests on
  Critic    : independently re-scores each candidate and marks the ones
              whose stated evidence does not actually support them
  Gate      : drops candidates below a confidence threshold (abstention)

Everything the agent sees is cutoff-respecting, so a hit against the
post-cutoff trial record is a genuine prospective prediction.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

from . import config as C
from . import llm, primekg, pubmed

SYSTEM = (
    "You are a careful pharmacology researcher working on drug repurposing. "
    "You only make claims that the supplied evidence supports. "
    "You never invent citations, mechanisms or trial results. "
    f"Your knowledge is frozen at {C.KNOWLEDGE_CUTOFF}; ignore anything later."
)


@dataclass
class Candidate:
    drug: str
    mechanism: str
    evidence: str
    confidence: float
    critic_score: Optional[float] = None
    critic_note: str = ""
    kept: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------- explorer
def explore(disease: str, *, radius: int = 1, cap: int = 120) -> str:
    triples = primekg.neighbourhood(disease, "disease", radius=radius, cap=cap)
    if not triples:
        return "(disease not found in knowledge graph)"
    lines = []
    for u, _, v in triples[:cap]:
        ut, un = (u.split("::", 1) + [""])[:2]
        vt, vn = (v.split("::", 1) + [""])[:2]
        lines.append(f"{ut}:{un} -- {vt}:{vn}")
    return "\n".join(lines)


# ------------------------------------------------------------ librarian
def read_literature(disease: str, *, k: int = 8) -> str:
    query = (
        f'("{disease}"[Title/Abstract]) AND '
        "(pathogenesis OR mechanism OR treatment OR therapy OR target)"
    )
    return pubmed.evidence_block(query, k=k, max_date=C.KNOWLEDGE_CUTOFF)


# ------------------------------------------------------------- proposer
_PROPOSE = """Disease under study: {disease}

KNOWLEDGE GRAPH NEIGHBOURHOOD (curated biomedical relations):
{kg}

LITERATURE (all published on or before {cutoff}):
{lit}

DRUGS YOU MAY PROPOSE (already-approved drugs; choose only from this list):
{drugs}

ALREADY-KNOWN treatments for this disease — do NOT propose these:
{known}

Task: propose up to {k} approved drugs from the list that are NOT already used
for this disease but that the evidence above gives a mechanistic reason to
test. For each, state the mechanism in one sentence and name the specific
evidence lines or PMIDs it rests on. Give a calibrated confidence in [0,1]:
use a low value when the evidence is thin or you are reasoning by analogy.

Return ONLY a JSON array:
[{{"drug": "...", "mechanism": "...", "evidence": "...", "confidence": 0.0}}]
"""


def propose(
    disease: str,
    kg: str,
    lit: str,
    drug_pool: List[str],
    known: List[str],
    *,
    k: int = C.TOP_K,
    pool_cap: int = 600,
) -> List[Candidate]:
    prompt = _PROPOSE.format(
        disease=disease,
        kg=kg[:12000],
        lit=lit[:12000],
        cutoff=C.KNOWLEDGE_CUTOFF,
        drugs=", ".join(drug_pool[:pool_cap]),
        known=", ".join(known) if known else "(none recorded)",
        k=k,
    )
    try:
        raw = llm.complete_json(prompt, SYSTEM, temperature=0.0)
    except Exception as e:
        print(f"  [propose] failed for {disease!r}: {e}")
        return []
    out: List[Candidate] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict) or "drug" not in item:
            continue
        try:
            conf = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        out.append(
            Candidate(
                drug=str(item["drug"]).strip().lower(),
                mechanism=str(item.get("mechanism", ""))[:600],
                evidence=str(item.get("evidence", ""))[:600],
                confidence=max(0.0, min(1.0, conf)),
            )
        )
    return out[:k]


# --------------------------------------------------------------- critic
_CRITIC = """You are auditing another researcher's drug-repurposing proposals
for {disease}. For each proposal decide whether the EVIDENCE CITED actually
supports the mechanism claimed, using only the material below.

EVIDENCE AVAILABLE TO THE PROPOSER:
--- knowledge graph ---
{kg}
--- literature (published on or before {cutoff}) ---
{lit}

PROPOSALS:
{proposals}

For each proposal return a support score in [0,1]:
  1.0 the cited evidence directly supports the mechanism
  0.5 the mechanism is plausible but the cited evidence does not show it
  0.0 the cited evidence is absent, irrelevant or contradicts the claim
Add a one-sentence note naming what is missing when the score is below 1.

Return ONLY a JSON array, same order and length as the proposals:
[{{"drug": "...", "support": 0.0, "note": "..."}}]
"""


def criticise(
    disease: str, kg: str, lit: str, cands: List[Candidate]
) -> List[Candidate]:
    if not cands:
        return cands
    listing = "\n".join(
        f"{i + 1}. {c.drug} | mechanism: {c.mechanism} | evidence: {c.evidence}"
        for i, c in enumerate(cands)
    )
    prompt = _CRITIC.format(
        disease=disease,
        kg=kg[:8000],
        lit=lit[:8000],
        cutoff=C.KNOWLEDGE_CUTOFF,
        proposals=listing,
    )
    try:
        raw = llm.complete_json(prompt, SYSTEM, temperature=0.0)
    except Exception as e:
        print(f"  [critic] failed for {disease!r}: {e}")
        return cands
    by_drug: Dict[str, dict] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "drug" in item:
                by_drug[str(item["drug"]).strip().lower()] = item
    for c in cands:
        item = by_drug.get(c.drug)
        if item is None:
            continue
        try:
            c.critic_score = max(0.0, min(1.0, float(item.get("support", 0.5))))
        except (TypeError, ValueError):
            c.critic_score = 0.5
        c.critic_note = str(item.get("note", ""))[:400]
    return cands


# ----------------------------------------------------------------- gate
def gate(cands: List[Candidate], *, threshold: float = 0.5) -> List[Candidate]:
    """Abstention: keep only candidates whose combined score clears threshold.

    Combined score = proposer confidence x critic support. A candidate the
    critic cannot ground is dropped however confident the proposer was.
    """
    for c in cands:
        support = 1.0 if c.critic_score is None else c.critic_score
        c.kept = (c.confidence * support) >= threshold
    return cands


# ------------------------------------------------------------------ run
def run_disease(
    disease: str,
    drug_pool: List[str],
    known_for_disease: List[str],
    *,
    k: int = C.TOP_K,
    use_critic: bool = True,
    threshold: float = 0.5,
) -> dict:
    kg = explore(disease)
    lit = read_literature(disease)
    cands = propose(disease, kg, lit, drug_pool, known_for_disease, k=k)
    if use_critic:
        cands = criticise(disease, kg, lit, cands)
    cands = gate(cands, threshold=threshold)
    return {
        "disease": disease,
        "n_proposed": len(cands),
        "candidates": [c.to_dict() for c in cands],
        "kg_found": not kg.startswith("(disease not found"),
        "lit_found": not lit.startswith("(no literature"),
    }
