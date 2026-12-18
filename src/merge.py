"""Merge prediction files from separate runs into one.

The graph, popularity and random baselines run on a laptop in minutes.
The language-model methods need a GPU and run elsewhere. This stitches the
two prediction files together so a single scoring pass covers everything.

  python -m src.merge results/predictions_local.json results/predictions_gpu.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from . import config as C


def merge(paths: List[Path], out: Path, *, verbose: bool = True) -> dict:
    merged: Dict[str, Dict[str, List[str]]] = {}
    for p in paths:
        if not p.exists():
            raise SystemExit(f"not found: {p}")
        data = json.load(p.open())
        for method, preds in data.items():
            if not preds:
                continue
            if method in merged:
                before = len(merged[method])
                merged[method].update(preds)
                if verbose:
                    print(
                        f"[merge] {method}: {before} -> {len(merged[method])} "
                        f"diseases (from {p.name})"
                    )
            else:
                merged[method] = dict(preds)
                if verbose:
                    print(
                        f"[merge] {method}: {len(preds)} diseases (from {p.name})"
                    )
    out.write_text(json.dumps(merged, indent=2))
    if verbose:
        print(f"[merge] wrote {out} with {len(merged)} methods")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=C.RESULTS / "predictions.json")
    a = ap.parse_args()
    merge(a.inputs, a.out)


if __name__ == "__main__":
    main()