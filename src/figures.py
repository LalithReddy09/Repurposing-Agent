"""Paper figures. Static PDF for LaTeX, colourblind-safe, grayscale-tolerant.

Palette: Okabe-Ito subset, ordered so no adjacent pair falls in the CVD
floor band. Validated: lightness band, chroma floor, CVD separation,
normal-vision floor and surface contrast all pass.

  python -m src.figures
"""
from __future__ import annotations

import json
from typing import Dict, List, Sequence, Set

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config as C
from . import evaluate

# fixed hue order - never cycled, never reassigned by rank
PALETTE = ["#0072B2", "#009E73", "#D55E00", "#CC79A7"]
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d9d9d9"

PRETTY = {
    "agent": "Agent (full)",
    "agent_nocritic": "Agent, no critic",
    "literature_only": "Literature only",
    "llm_only": "LLM only",
    "kg": "Knowledge graph",
    "popularity": "Popularity",
    "random": "Random",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.6,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "figure.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "legend.frameon": False,
        }
    )


def _despine(ax, keep=("left", "bottom")) -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


# --------------------------------------------------------------- figure 1
def fig_method_comparison(
    scores: dict, metric: str = "precision", k: int | None = None,
    out: str = "fig1_methods.pdf",
) -> None:
    """One measure across methods: a single series, so a single hue."""
    summary = scores.get("summary", {})
    if k is None:  # infer k actually used in the run
        ks = {
            int(kk.split("@")[1])
            for s in summary.values()
            for kk in s
            if kk.startswith(f"{metric}@")
        }
        k = max(ks) if ks else C.TOP_K
    key = f"{metric}@{k}"
    rows = []
    for m, s in summary.items():
        if key not in s:
            continue
        ci = (s.get("ci") or {}).get(key)
        rows.append((PRETTY.get(m, m), s[key], ci))
    if not rows:
        print("[fig1] nothing to plot")
        return
    rows.sort(key=lambda r: r[1])

    labels = [r[0] for r in rows]
    vals = np.array([r[1] for r in rows])
    lo = np.array([(r[2][0] if r[2] else r[1]) for r in rows])
    hi = np.array([(r[2][1] if r[2] else r[1]) for r in rows])

    _style()
    fig, ax = plt.subplots(figsize=(4.6, 0.42 * len(rows) + 0.9))
    y = np.arange(len(rows))
    ax.barh(y, vals, height=0.6, color=PALETTE[0], zorder=3)
    ax.errorbar(
        vals, y, xerr=[vals - lo, hi - vals], fmt="none",
        ecolor=INK, elinewidth=1.0, capsize=2.5, zorder=4,
    )
    for yi, v, h in zip(y, vals, hi):
        ax.text(h + 0.006, yi, f"{v:.3f}", va="center", ha="left", fontsize=8, color=INK)

    ax.set_yticks(y, labels)
    ax.set_xlabel(f"{metric}@{k} (95% CI over diseases)")
    ax.set_xlim(0, max(hi.max() * 1.22, 0.05))
    ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    _despine(ax, keep=("bottom",))
    ax.tick_params(axis="y", length=0)
    fig.savefig(C.RESULTS / out)
    plt.close(fig)
    print(f"[fig1] {C.RESULTS / out}")


# --------------------------------------------------------------- figure 2
def fig_abstention(curve: List[dict], out: str = "fig2_abstention.pdf") -> None:
    """Precision bought per unit of coverage given up."""
    if not curve:
        print("[fig2] nothing to plot")
        return
    cov = np.array([r["coverage"] for r in curve])
    prec = np.array([r["selective_precision"] for r in curve])
    thr = np.array([r["threshold"] for r in curve])
    order = np.argsort(cov)
    cov, prec, thr = cov[order], prec[order], thr[order]

    _style()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(cov, prec, "-", color=PALETTE[0], linewidth=2.0, zorder=3)
    ax.plot(cov, prec, "o", color=PALETTE[0], markersize=4,
            markeredgecolor="white", markeredgewidth=0.8, zorder=4)

    base = prec[np.argmax(cov)]
    ax.axhline(base, color=MUTED, linestyle=(0, (4, 3)), linewidth=0.9, zorder=2)
    ax.text(cov.min(), base, "  no gate", va="bottom", ha="left",
            fontsize=7.5, color=MUTED)

    # label a few thresholds directly instead of a colourbar,
    # skipping any whose point sits on top of one already labelled
    xr = max(cov.max() - cov.min(), 1e-9)
    yr = max(prec.max() - prec.min(), 1e-9)
    placed: List[tuple] = []
    for want in (0.3, 0.5, 0.7, 0.9):
        i = int(np.argmin(np.abs(thr - want)))
        px, py = cov[i], prec[i]
        if any(
            abs(px - qx) / xr < 0.08 and abs(py - qy) / yr < 0.08
            for qx, qy in placed
        ):
            continue
        ax.annotate(
            f"t={thr[i]:.2f}", (px, py),
            textcoords="offset points", xytext=(5, 6),
            fontsize=7.5, color=INK,
        )
        placed.append((px, py))

    ax.set_xlabel("coverage (fraction of diseases answered)")
    ax.set_ylabel("precision on answered diseases")
    ax.margins(x=0.06, y=0.14)  # room for the threshold annotations
    ax.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.savefig(C.RESULTS / out)
    plt.close(fig)
    print(f"[fig2] {C.RESULTS / out}")


# --------------------------------------------------------------- figure 3
def fig_hit_at_k(
    predictions: Dict[str, Dict[str, Sequence[str]]],
    ground_truth: Dict[str, Set[str]],
    methods: Sequence[str] = ("agent", "popularity", "kg", "llm_only"),
    ks: Sequence[int] = (1, 3, 5, 10, 20),
    out: str = "fig3_hit_at_k.pdf",
) -> None:
    sel = [m for m in methods if predictions.get(m)][:4]
    if not sel:
        print("[fig3] nothing to plot")
        return

    _style()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ends = []
    for colour, m in zip(PALETTE, sel):
        ys = [
            evaluate.evaluate_method(
                predictions[m], ground_truth, k=k, n_boot=0
            ).get(f"hit@{k}", 0.0)
            for k in ks
        ]
        ax.plot(ks, ys, "-", color=colour, linewidth=2.0, zorder=3)
        ax.plot(ks, ys, "o", color=colour, markersize=4,
                markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        ends.append([ys[-1], PRETTY.get(m, m), colour])

    # push apart any end labels that would overprint each other
    ends.sort(key=lambda e: e[0])
    span = max(max(e[0] for e in ends) - min(e[0] for e in ends), 1.0)
    min_gap = 0.075 * span
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < min_gap:
            ends[i][0] = ends[i - 1][0] + min_gap
    for y_lab, name, colour in ends:
        ax.annotate(
            name, (ks[-1], y_lab),
            textcoords="offset points", xytext=(6, 0),
            va="center", fontsize=8, color=colour,
        )

    ax.set_xlabel("k (candidates proposed per disease)")
    ax.set_ylabel("hit@k")
    ax.set_xticks(list(ks))
    ax.set_xlim(min(ks) - 0.5, max(ks) * 1.42)
    lo = min(0.0, min(e[0] for e in ends))
    hi = max(e[0] for e in ends)
    pad = 0.06 * max(hi - lo, 1e-9)
    ax.set_ylim(lo - pad, hi + pad)
    ax.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.savefig(C.RESULTS / out)
    plt.close(fig)
    print(f"[fig3] {C.RESULTS / out}")


# ------------------------------------------------------------------ main
def main() -> None:
    sp, cp, pp = (
        C.RESULTS / "scores.json",
        C.RESULTS / "abstention_curve.json",
        C.RESULTS / "predictions.json",
    )
    gp = C.PROC / "ground_truth.json"

    if sp.exists():
        fig_method_comparison(json.load(sp.open()))
    if cp.exists():
        fig_abstention(json.load(cp.open()))
    if pp.exists() and gp.exists():
        gt = {d: set(v) for d, v in json.load(gp.open()).items()}
        fig_hit_at_k(json.load(pp.open()), gt)


if __name__ == "__main__":
    main()