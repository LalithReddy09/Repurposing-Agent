#!/usr/bin/env python3
"""End-to-end run: data -> predictions -> scores.

Stages (each is skippable, everything is cached):

  python run_pipeline.py --stage data      # ground truth from ClinicalTrials.gov
  python run_pipeline.py --stage predict   # agent + baselines
  python run_pipeline.py --stage score     # metrics, CIs, abstention curve

Start small:
  python run_pipeline.py --stage predict --n-diseases 10 --methods agent,popularity
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from typing import Dict, List, Set

from src import agent, baselines, config as C, ctgov, evaluate, match, primekg

PRED_PATH = C.RESULTS / "predictions.json"
GT_PATH = C.PROC / "ground_truth.json"
CAND_PATH = C.RESULTS / "agent_candidates.json"

ALL_METHODS = ["agent", "agent_nocritic", "llm_only", "literature_only", "kg", "popularity", "random"]


# --------------------------------------------------------------- stage: data
def stage_data(force: bool = False) -> None:
    print("== stage: data ==")
    ctgov.download_window(force=force)
    pairs = ctgov.build_pairs(force=force)

    drugs = primekg.drug_vocabulary()
    known = primekg.known_treatments()
    print(f"[primekg] {len(drugs)} drugs with therapeutic edges, {len(known)} known pairs")

    report = match.build()                      # name matching + alias maps
    d_alias = json.load(match.DISEASE_ALIAS.open())
    r_alias = json.load(match.DRUG_ALIAS.open())

    gt = ctgov.ground_truth(
        drugs, known, disease_aliases=d_alias, drug_aliases=r_alias
    )
    gt = {d: sorted(v) for d, v in gt.items() if v}
    with GT_PATH.open("w") as fh:
        json.dump(gt, fh, indent=2)
    print(f"[data] ground truth: {len(gt)} diseases with >=1 new trialled drug")
    sizes = Counter(len(v) for v in gt.values())
    print(f"[data] drugs per disease: {dict(sorted(sizes.items())[:10])} ...")

    # the only number that matters: diseases we can actually run the agent on
    kg_dis = set(primekg.disease_vocabulary())
    usable = {d: v for d, v in gt.items() if d in kg_dis}
    n_pairs = sum(len(v) for v in usable.values())
    print(
        f"[data] USABLE: {len(usable)} diseases in both the knowledge graph "
        f"and the ground truth, {n_pairs} drug-disease pairs"
    )
    if len(usable) < 50:
        print("[data] WARNING: too few usable diseases; matching needs work "
              "before the study is viable")


# ------------------------------------------------------------ stage: predict
def _pick_diseases(gt: Dict[str, List[str]], n: int, seed: int) -> List[str]:
    """Diseases PrimeKG knows AND that have ground truth, sampled reproducibly."""
    known_dis = set(primekg.disease_vocabulary())
    pool = sorted(d for d in gt if d in known_dis)
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:n]


def stage_predict(
    n_diseases: int, methods: List[str], k: int, threshold: float
) -> None:
    print("== stage: predict ==")
    if not GT_PATH.exists():
        raise SystemExit("run --stage data first")
    gt: Dict[str, List[str]] = json.load(GT_PATH.open())

    drug_pool = primekg.drug_vocabulary()
    known_pairs = primekg.known_treatments()
    diseases = _pick_diseases(gt, n_diseases, C.SEED)
    print(f"[predict] {len(diseases)} diseases, methods={methods}")

    # Popularity counts come from the raw trial file when it is present, and
    # from the bundle otherwise, so a GPU run needs no 15 MB of trial data.
    popularity: Counter = Counter()
    if "popularity" in methods:
        try:
            popularity = Counter(ctgov.build_pairs(verbose=False).drug)
        except FileNotFoundError:
            bundled = C.ROOT / "bundle" / "drug_popularity.json"
            if not bundled.exists():
                raise SystemExit(
                    "popularity needs either the trial data or "
                    f"{bundled}; run --stage data, or build the bundle"
                )
            popularity = Counter(json.load(bundled.open()))
            print(f"[predict] popularity from bundle ({len(popularity)} drugs)")

    preds: Dict[str, Dict[str, List[str]]] = {m: {} for m in methods}
    cand_store: Dict[str, List[dict]] = {}

    for i, dis in enumerate(diseases, 1):
        known_for = sorted(d for (d, x) in known_pairs if x == dis)
        print(f"[{i}/{len(diseases)}] {dis}  (known: {len(known_for)})")

        if "agent" in methods or "agent_nocritic" in methods:
            res = agent.run_disease(
                dis, drug_pool, known_for, k=k,
                use_critic=("agent" in methods), threshold=threshold,
            )
            cand_store[dis] = res["candidates"]
            if "agent" in methods:
                preds["agent"][dis] = [c["drug"] for c in res["candidates"] if c["kept"]][:k]
            if "agent_nocritic" in methods:
                preds["agent_nocritic"][dis] = [c["drug"] for c in res["candidates"]][:k]

        if "llm_only" in methods:
            preds["llm_only"][dis] = baselines.llm_only_baseline(dis, drug_pool, known_for, k=k)
        if "literature_only" in methods:
            preds["literature_only"][dis] = baselines.literature_only_baseline(dis, drug_pool, known_for, k=k)
        if "kg" in methods:
            preds["kg"][dis] = baselines.kg_baseline(dis, drug_pool, known_for, k=k)
        if "popularity" in methods:
            preds["popularity"][dis] = baselines.popularity_baseline(popularity, known_for, k=k)
        if "random" in methods:
            preds["random"][dis] = baselines.random_baseline(drug_pool, known_for, k=k)

    with PRED_PATH.open("w") as fh:
        json.dump(preds, fh, indent=2)
    with CAND_PATH.open("w") as fh:
        json.dump(cand_store, fh, indent=2)
    print(f"[predict] wrote {PRED_PATH} and {CAND_PATH}")


# -------------------------------------------------------------- stage: score
def stage_score(k: int) -> None:
    print("== stage: score ==")
    preds = json.load(PRED_PATH.open())
    gt_raw: Dict[str, List[str]] = json.load(GT_PATH.open())
    gt: Dict[str, Set[str]] = {d: set(v) for d, v in gt_raw.items()}

    summary = {}
    for method, p in preds.items():
        if not p:
            continue
        res = evaluate.evaluate_method(p, gt, k=k)
        summary[method] = {
            kk: vv for kk, vv in res.items() if kk != "per_disease"
        }
        print(
            f"  {method:18s} hit@{k}={res.get(f'hit@{k}', 0):.3f} "
            f"prec@{k}={res.get(f'precision@{k}', 0):.3f} "
            f"cov={res.get(f'answered@{k}', 0):.3f} "
            f"n={res.get('n_diseases', 0)}"
        )

    comparisons = {}
    if "agent" in preds:
        for other in preds:
            if other == "agent" or not preds[other]:
                continue
            comparisons[f"agent_vs_{other}"] = evaluate.paired_bootstrap(
                preds["agent"], preds[other], gt, k=k
            )

    evaluate.save({"summary": summary, "comparisons": comparisons}, "scores.json")

    if CAND_PATH.exists():
        cands = json.load(CAND_PATH.open())
        if cands:
            evaluate.save(
                evaluate.abstention_curve(cands, gt, k=k), "abstention_curve.json"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["data", "predict", "score", "all"])
    ap.add_argument("--n-diseases", type=int, default=C.N_DISEASES)
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--k", type=int, default=C.TOP_K)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    if a.stage in ("data", "all"):
        stage_data(force=a.force)
    if a.stage in ("predict", "all"):
        stage_predict(a.n_diseases, methods, a.k, a.threshold)
    if a.stage in ("score", "all"):
        stage_score(a.k)


if __name__ == "__main__":
    main()