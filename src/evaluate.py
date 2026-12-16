"""Scoring: did a proposed drug-disease pair actually enter trials later?

Metrics
-------
hit@k        fraction of diseases with >=1 correct drug in the top k
precision@k  mean fraction of the top k that are correct
recall@k     mean fraction of that disease's true new drugs recovered
mrr          mean reciprocal rank of the first correct drug
coverage     fraction of diseases the method answered at all (abstention)
selective_precision  precision computed only over answered diseases

Confidence intervals come from a bootstrap over diseases, which is the unit
of sampling, not over individual predictions.
"""
from __future__ import annotations

import json
from typing import Dict, List, Sequence, Set

import numpy as np

from . import config as C


def _hits(preds: Sequence[str], truth: Set[str]) -> List[int]:
    return [1 if p in truth else 0 for p in preds]


def score_one(preds: Sequence[str], truth: Set[str], k: int) -> Dict[str, float]:
    top = list(preds)[:k]
    h = _hits(top, truth)
    first = next((i + 1 for i, x in enumerate(h) if x), None)
    return {
        "hit": float(any(h)),
        "precision": (sum(h) / len(top)) if top else 0.0,
        "recall": (sum(h) / len(truth)) if truth else 0.0,
        "rr": (1.0 / first) if first else 0.0,
        "answered": 1.0 if top else 0.0,
        "n_pred": float(len(top)),
        "n_true": float(len(truth)),
    }


def evaluate_method(
    predictions: Dict[str, Sequence[str]],
    ground_truth: Dict[str, Set[str]],
    *,
    k: int = C.TOP_K,
    n_boot: int = 2000,
    seed: int = C.SEED,
) -> Dict[str, object]:
    """Aggregate scores over the diseases that have any ground truth."""
    diseases = [d for d in predictions if ground_truth.get(d)]
    if not diseases:
        return {"n_diseases": 0}

    per = {d: score_one(predictions[d], ground_truth[d], k) for d in diseases}
    keys = ["hit", "precision", "recall", "rr", "answered"]
    means = {m: float(np.mean([per[d][m] for d in diseases])) for m in keys}

    answered = [d for d in diseases if per[d]["answered"] > 0]
    means["selective_precision"] = (
        float(np.mean([per[d]["precision"] for d in answered])) if answered else 0.0
    )
    means["selective_hit"] = (
        float(np.mean([per[d]["hit"] for d in answered])) if answered else 0.0
    )

    ci: Dict[str, tuple] = {}
    if n_boot and n_boot > 0:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(diseases))
        arrs = {m: np.array([per[d][m] for d in diseases]) for m in keys}
        boot: Dict[str, List[float]] = {m: [] for m in keys}
        for _ in range(n_boot):
            s = rng.choice(idx, size=len(idx), replace=True)
            for m in keys:
                boot[m].append(float(arrs[m][s].mean()))
        ci = {
            m: (
                float(np.percentile(boot[m], 2.5)),
                float(np.percentile(boot[m], 97.5)),
            )
            for m in keys
        }

    return {
        "n_diseases": len(diseases),
        "n_answered": len(answered),
        "k": k,
        **{f"{m}@{k}": means[m] for m in keys},
        "selective_precision": means["selective_precision"],
        "selective_hit": means["selective_hit"],
        "ci": {f"{m}@{k}": ci[m] for m in keys if m in ci},
        "per_disease": per,
    }


def paired_bootstrap(
    preds_a: Dict[str, Sequence[str]],
    preds_b: Dict[str, Sequence[str]],
    ground_truth: Dict[str, Set[str]],
    *,
    metric: str = "precision",
    k: int = C.TOP_K,
    n_boot: int = 5000,
    seed: int = C.SEED,
) -> Dict[str, float]:
    """Is method A better than B? Paired over the same diseases."""
    shared = [
        d
        for d in preds_a
        if d in preds_b and ground_truth.get(d)
    ]
    if not shared:
        return {"n": 0}
    a = np.array(
        [score_one(preds_a[d], ground_truth[d], k)[metric] for d in shared]
    )
    b = np.array(
        [score_one(preds_b[d], ground_truth[d], k)[metric] for d in shared]
    )
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = np.arange(len(shared))
    boots = np.array(
        [diff[rng.choice(idx, size=len(idx), replace=True)].mean() for _ in range(n_boot)]
    )
    return {
        "n": len(shared),
        "metric": metric,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "p_two_sided": float(2 * min((boots <= 0).mean(), (boots >= 0).mean())),
    }


def abstention_curve(
    candidates_by_disease: Dict[str, List[dict]],
    ground_truth: Dict[str, Set[str]],
    *,
    thresholds: Sequence[float] = tuple(np.arange(0.0, 1.01, 0.05)),
    k: int = C.TOP_K,
) -> List[Dict[str, float]]:
    """Precision / coverage trade-off as the confidence gate tightens."""
    rows = []
    for t in thresholds:
        preds: Dict[str, List[str]] = {}
        for dis, cands in candidates_by_disease.items():
            keep = [
                c["drug"]
                for c in cands
                if c["confidence"]
                * (1.0 if c.get("critic_score") is None else c["critic_score"])
                >= t
            ]
            preds[dis] = keep[:k]
        res = evaluate_method(preds, ground_truth, k=k, n_boot=0)
        if res.get("n_diseases"):
            rows.append(
                {
                    "threshold": float(t),
                    "coverage": res[f"answered@{k}"],
                    "precision": res[f"precision@{k}"],
                    "selective_precision": res["selective_precision"],
                    "hit": res[f"hit@{k}"],
                }
            )
    return rows


def save(obj: object, name: str) -> None:
    path = C.RESULTS / name
    with path.open("w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    print(f"[eval] wrote {path}")
