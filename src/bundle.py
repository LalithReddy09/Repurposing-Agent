"""Export a compact bundle so the experiment can run on a remote GPU.

PrimeKG's kg.csv is about 1 GB, most of which we never touch. This writes a
subgraph containing only what the agent and the baselines actually read:
every edge within one hop of the evaluated diseases, plus every edge touching
a drug in the candidate pool. The result is small enough to commit or upload.

  python -m src.bundle --n-diseases 600
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from typing import Set

import pandas as pd

from . import config as C
from . import ctgov, primekg

BUNDLE = C.ROOT / "bundle"
SUBSET_CSV = BUNDLE / "kg_subset.csv.gz"


def build(n_diseases: int = 600, *, verbose: bool = True) -> None:
    gt_path = C.PROC / "ground_truth.json"
    if not gt_path.exists():
        raise SystemExit("run --stage data first")
    gt = json.load(gt_path.open())

    kg_dis = set(primekg.disease_vocabulary())
    usable = sorted(d for d in gt if d in kg_dis)[:n_diseases]
    drugs = set(primekg.drug_vocabulary())
    if verbose:
        print(f"[bundle] {len(usable)} diseases, {len(drugs)} drugs in the pool")

    edges = primekg.load_edges()
    keep_cols = ["relation", "x_type", "x_name", "y_type", "y_name"]
    edges = edges[keep_cols]

    dis_set: Set[str] = set(usable)

    # 1. every edge touching an evaluated disease: this is what the agent's
    #    Explorer reads, and it is the only neighbourhood it ever sees
    m_dis = (
        ((edges.x_type == "disease") & (edges.x_name.isin(dis_set)))
        | ((edges.y_type == "disease") & (edges.y_name.isin(dis_set)))
    )
    # 2. drug-disease edges only: enough to rebuild the drug vocabulary and
    #    the set of already-known treatments. Drug-gene edges are left out;
    #    the graph baseline runs locally on the full graph, not here.
    m_drug = (
        ((edges.x_type == "drug") & (edges.y_type == "disease"))
        | ((edges.x_type == "disease") & (edges.y_type == "drug"))
    )
    subset = edges[m_dis | m_drug].drop_duplicates()

    BUNDLE.mkdir(exist_ok=True)
    # gzip: pandas reads .csv.gz transparently, and it shrinks about 6x
    subset.to_csv(SUBSET_CSV, index=False, compression="gzip")

    # popularity counts, so the baseline needs no 15 MB pairs file
    pairs = ctgov.build_pairs(verbose=False)
    pop = Counter(pairs.drug)
    (BUNDLE / "drug_popularity.json").write_text(json.dumps(dict(pop)))

    for name in (
        "ground_truth.json",
        "disease_alias.json",
        "drug_alias.json",
    ):
        src = C.PROC / name
        if src.exists():
            shutil.copy(src, BUNDLE / name)

    (BUNDLE / "manifest.json").write_text(
        json.dumps(
            {
                "n_diseases": len(usable),
                "diseases": usable,
                "n_edges_full": int(len(edges)),
                "n_edges_subset": int(len(subset)),
                "knowledge_cutoff": C.KNOWLEDGE_CUTOFF,
                "eval_window": [C.EVAL_WINDOW_START, C.EVAL_WINDOW_END],
            },
            indent=2,
        )
    )

    size = sum(f.stat().st_size for f in BUNDLE.iterdir()) / 1e6
    if verbose:
        print(
            f"[bundle] {len(subset)} of {len(edges)} edges kept "
            f"({len(subset) / max(len(edges), 1):.1%})"
        )
        print(f"[bundle] wrote {BUNDLE} ({size:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-diseases", type=int, default=600)
    main_args = ap.parse_args()
    build(main_args.n_diseases)


if __name__ == "__main__":
    main()