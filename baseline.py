"""
Step 2: Classical baseline with bandpower features.

Features: log10 bandpower per channel in 5 bands (delta, theta, alpha, beta, gamma),
computed per segment with Welch's method -> channels x 5 values per segment.

Two evaluations:
1. Distance comparison (all splits): standardised features used as an "embedding",
   compared with subject centroids -> rank-1, rank-5, EER, AUC.
   Directly comparable with the metric learning model.
2. Logistic regression (closed set only, i.e. test subjects are known from training).

Examples:
    python3 baseline.py --data data/lemon_30ch_1s.npz --split random
    python3 baseline.py --data data/lemon_30ch_1s.npz --split all
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import SPLITS, centroid_eval, load_dataset, make_split, print_results, save_results

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def bandpower_features(X: np.ndarray, sfreq: float, chunk: int = 4000) -> np.ndarray:
    """X: (n, channels, time) -> (n, channels * 5) log10 bandpower."""
    feats = []
    nperseg = min(X.shape[-1], int(sfreq))  # 1-s window -> 1 Hz resolution
    for s in range(0, len(X), chunk):
        f, P = welch(X[s:s + chunk].astype(np.float32), fs=sfreq, nperseg=nperseg, axis=-1)
        bp = [P[..., (f >= lo) & (f < hi)].mean(-1) for lo, hi in BANDS.values()]
        feats.append(np.log10(np.stack(bp, -1) + 1e-12).reshape(len(P), -1))
    return np.concatenate(feats)


def run_split(data: dict, F: np.ndarray, split: str, out_root: Path, seed: int) -> dict:
    sp = make_split(data, split, seed=seed)
    y = data["y"]
    scaler = StandardScaler().fit(F[sp["train"]])
    Fs = scaler.transform(F)

    res = centroid_eval(Fs[sp["gallery"]], y[sp["gallery"]], Fs[sp["probe"]], y[sp["probe"]])
    res.update(method="bandpower_distance", split=split, split_desc=sp["desc"], seed=seed)

    if sp["closed"]:
        t = time.time()
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(Fs[sp["train"]], y[sp["train"]])
        res["softmax_acc"] = float((clf.predict(Fs[sp["probe"]]) == y[sp["probe"]]).mean())
        res["logreg_fit_s"] = round(time.time() - t, 1)

    print_results(res, f"Bandpower baseline | {split}: {sp['desc']}")
    save_results(res, out_root / f"baseline_{split}_seed{seed}", f"Bandpower baseline, split {split}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="all", choices=list(SPLITS) + ["all"])
    ap.add_argument("--max-subjects", type=int, default=None, help="for quick tests only")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    data = load_dataset(args.data, args.max_subjects, args.seed)
    print(f"Segments: {len(data['y'])} | subjects: {len(data['subjects'])} | shape: {data['X'].shape}")
    t = time.time()
    F = bandpower_features(data["X"], float(data["sfreq"]))
    print(f"Features: {F.shape} ({time.time() - t:.0f} s)")

    splits = SPLITS if args.split == "all" else [args.split]
    out_root = Path(args.out)
    summary = {s: {k: v for k, v in run_split(data, F, s, out_root, args.seed).items() if not k.startswith("_")}
               for s in splits}
    (out_root / (f"baseline_summary_seed{args.seed}.json" if args.split == "all"
                 else f"baseline_summary_{args.split}_seed{args.seed}.json")).write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to: {out_root.resolve()}")


if __name__ == "__main__":
    main()
