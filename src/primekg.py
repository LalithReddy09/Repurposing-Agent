"""Load PrimeKG and expose the drug / disease views we need.

PrimeKG `kg.csv` columns (as published on Harvard Dataverse):
    relation, display_relation,
    x_index, x_id, x_type, x_name, x_source,
    y_index, y_id, y_type, y_name, y_source

We care about three things:
  1. the set of approved drugs and of diseases,
  2. which drug-disease pairs are ALREADY known therapeutic links
     (indication / off-label use)  -> must be excluded from predictions,
  3. the rest of the graph, used by the KG baseline and by the agent's
     Explorer to retrieve a local subgraph around a disease.
"""
from __future__ import annotations

import functools
from typing import Dict, Iterable, List, Set, Tuple

import networkx as nx
import pandas as pd

from . import config as C


def _norm(s: str) -> str:
    return str(s).strip().lower()


@functools.lru_cache(maxsize=1)
def load_edges() -> pd.DataFrame:
    """Full PrimeKG edge table, normalised names."""
    path = C.PRIMEKG_CSV
    if not path.exists():
        subset = next(
            (
                q
                for q in (
                    C.ROOT / "bundle" / "kg_subset.csv.gz",
                    C.ROOT / "bundle" / "kg_subset.csv",
                )
                if q.exists()
            ),
            None,
        )
        if subset is not None:
            path = subset
        else:
            raise FileNotFoundError(
                f"{C.PRIMEKG_CSV} not found.\n"
                "Download kg.csv from Harvard Dataverse (doi:10.7910/DVN/IXA7BM) "
                f"into {C.RAW}/, or place a bundle/ directory here."
            )
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for col in ("x_name", "y_name", "x_type", "y_type", "relation"):
        if col in df.columns:
            df[col] = df[col].map(_norm)
    return df


def drug_disease_pairs() -> pd.DataFrame:
    """Every drug-disease edge, with its relation type, in one direction."""
    df = load_edges()
    mask = ((df.x_type == "drug") & (df.y_type == "disease")) | (
        (df.x_type == "disease") & (df.y_type == "drug")
    )
    sub = df[mask].copy()
    drug = sub.x_name.where(sub.x_type == "drug", sub.y_name)
    dis = sub.y_name.where(sub.y_type == "disease", sub.x_name)
    out = pd.DataFrame(
        {"drug": drug.values, "disease": dis.values, "relation": sub.relation.values}
    )
    return out.drop_duplicates()


def known_treatments() -> Set[Tuple[str, str]]:
    """(drug, disease) pairs PrimeKG already records as therapeutic."""
    dd = drug_disease_pairs()
    k = dd[dd.relation.isin({_norm(r) for r in C.KNOWN_TREATMENT_RELATIONS})]
    return set(zip(k.drug, k.disease))


def contraindications() -> Set[Tuple[str, str]]:
    dd = drug_disease_pairs()
    k = dd[dd.relation.isin({_norm(r) for r in C.CONTRA_RELATIONS})]
    return set(zip(k.drug, k.disease))


def drug_vocabulary() -> List[str]:
    """Drugs that have at least one therapeutic edge (proxy for 'approved')."""
    dd = drug_disease_pairs()
    treat = dd[dd.relation.isin({_norm(r) for r in C.KNOWN_TREATMENT_RELATIONS})]
    return sorted(treat.drug.unique())


def disease_vocabulary() -> List[str]:
    return sorted(drug_disease_pairs().disease.unique())


@functools.lru_cache(maxsize=1)
def graph() -> nx.Graph:
    """Undirected PrimeKG as a networkx graph, nodes keyed '<type>::<name>'."""
    df = load_edges()
    g = nx.Graph()
    xs = (df.x_type + "::" + df.x_name).values
    ys = (df.y_type + "::" + df.y_name).values
    g.add_edges_from(zip(xs, ys))
    return g


def neighbourhood(
    name: str, node_type: str = "disease", radius: int = 1, cap: int = 400
) -> List[Tuple[str, str, str]]:
    """Local subgraph around a node, as (source, relation-free, target) triples.

    Returned as readable strings for the agent's prompt.
    """
    g = graph()
    key = f"{node_type}::{_norm(name)}"
    if key not in g:
        return []
    nodes = {key}
    frontier = {key}
    for _ in range(radius):
        nxt: Set[str] = set()
        for n in frontier:
            nxt |= set(g.neighbors(n))
        nodes |= nxt
        frontier = nxt
        if len(nodes) > cap:
            break
    sub = g.subgraph(list(nodes)[:cap])
    return [(u, "linked_to", v) for u, v in sub.edges()]


def shared_neighbour_scores(disease: str, drugs: Iterable[str]) -> Dict[str, float]:
    """KG baseline: how many graph neighbours a drug shares with the disease.

    A classic, strong, training-free link-prediction heuristic
    (Adamic-Adar over the shared neighbourhood).
    """
    g = graph()
    dkey = f"disease::{_norm(disease)}"
    if dkey not in g:
        return {}
    dn = set(g.neighbors(dkey))
    scores: Dict[str, float] = {}
    import math

    for d in drugs:
        key = f"drug::{_norm(d)}"
        if key not in g:
            continue
        shared = dn & set(g.neighbors(key))
        scores[d] = sum(1.0 / math.log(max(g.degree(s), 2)) for s in shared)
    return scores