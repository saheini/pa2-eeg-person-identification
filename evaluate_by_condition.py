"""
Evaluate already trained models separately per test condition (no new training).

For the random split, the test set contains both eyes-closed (EC) and eyes-open (EO) segments.
This script loads the saved models (best_model.pt), rebuilds exactly the same split
(same seed) and evaluates the test segments three times:
    all  - all test segments (as before)
    EC   - only eyes-closed test segments
    EO   - only eyes-open test segments
The gallery (reference) is the same as before: all training segments of each subject.
The bandpower baseline is evaluated the same way.

    python3 evaluate_by_condition.py --data data/lemon_30ch_1s.npz --results results_full
-> results_full/by_condition.csv and results_full/by_condition.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from baseline import bandpower_features
from common import centroid_eval, load_dataset, make_split
from models import CuiNet
from train import Normalizer, embed_all, pick_device

SUBSETS = ("all", "EC", "EO")


def subset_masks(data: dict, probe: np.ndarray) -> dict:
    cond = data["condition"][probe]
    return {"all": np.ones(len(probe), bool), "EC": cond == "EC", "EO": cond == "EO"}


def eval_network(run_dir: Path, data_path: str, device) -> list[dict]:
    res = json.loads((run_dir / "results.json").read_text())
    a = res["args"]
    data = load_dataset(data_path, a.get("max_subjects"), a["seed"])
    X, y = data["X"], data["y"].astype(np.int64)
    sp = make_split(data, a["split"], seed=a["seed"])  # identical split as during training
    norm = Normalizer(X, sp["train"], a["seed"])        # identical normalisation
    n_classes = len(data["subjects"]) if a["loss"] == "ce" else None
    model = CuiNet(X.shape[1], a["emb_dim"], width=a["width"], n_classes=n_classes,
                   use_lstm=a.get("lstm", True)).to(device)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    model.eval()

    normalize = a["normalize"] if a["loss"] == "triplet" else False
    g = embed_all(model, X, sp["gallery"], norm, device, normalize=normalize)
    p = embed_all(model, X, sp["probe"], norm, device, normalize=normalize)

    softmax_pred = None
    if a["loss"] == "ce":
        preds = []
        with torch.no_grad():
            for s in range(0, len(sp["probe"]), 512):
                b = sp["probe"][s:s + 512]
                preds.append(model(torch.from_numpy(norm(X[b])).to(device)).argmax(1).cpu().numpy())
        softmax_pred = np.concatenate(preds)

    rows = []
    for name, m in subset_masks(data, sp["probe"]).items():
        r = centroid_eval(g, y[sp["gallery"]], p[m], y[sp["probe"]][m])
        row = dict(method=res["method"], split=a["split"], seed=a["seed"], test=name,
                   n_test=int(m.sum()), rank1=r["rank1"], rank5=r["rank5"], eer=r["eer"], auc=r["auc"])
        if softmax_pred is not None:
            row["softmax_acc"] = float((softmax_pred[m] == y[sp["probe"]][m]).mean())
        rows.append(row)
    return rows


def eval_baseline(data_path: str, split: str, seeds: list[int]) -> list[dict]:
    rows = []
    data = load_dataset(data_path)
    F = bandpower_features(data["X"], float(data["sfreq"]))
    y = data["y"]
    for seed in seeds:
        sp = make_split(data, split, seed=seed)
        Fs = StandardScaler().fit(F[sp["train"]]).transform(F)
        clf = LogisticRegression(max_iter=1000).fit(Fs[sp["train"]], y[sp["train"]])
        pred = clf.predict(Fs[sp["probe"]])
        for name, m in subset_masks(data, sp["probe"]).items():
            r = centroid_eval(Fs[sp["gallery"]], y[sp["gallery"]], Fs[sp["probe"]][m], y[sp["probe"]][m])
            rows.append(dict(method="bandpower_distance", split=split, seed=seed, test=name,
                             n_test=int(m.sum()), rank1=r["rank1"], rank5=r["rank5"], eer=r["eer"],
                             auc=r["auc"], softmax_acc=float((pred[m] == y[sp["probe"]][m]).mean())))
        print(f"  baseline seed {seed} done")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results_full")
    ap.add_argument("--split", default="random")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    root = Path(args.results)
    device = pick_device()

    run_dirs = sorted(d for d in root.glob(f"*_{args.split}_seed*")
                      if (d / "best_model.pt").exists() and (d / "results.json").exists())
    print(f"Device: {device} | trained models found for split '{args.split}': {len(run_dirs)}")
    rows = []
    for d in run_dirs:
        print(f"  evaluating {d.name} ...")
        rows += eval_network(d, args.data, device)
    if not args.no_baseline:
        seeds = sorted({r["seed"] for r in rows}) or [1]
        rows += eval_baseline(args.data, args.split, seeds)

    df = pd.DataFrame(rows)
    df.to_csv(root / f"by_condition_{args.split}.csv", index=False)

    names = {"bandpower_distance": "Bandpower (baseline)", "cui_triplet": "Cui network, triplet loss",
             "cui_ce": "Cui network, cross-entropy"}
    out = []
    for (method, test), g in df.groupby(["method", "test"], sort=False):
        row = {"Method": names.get(method, method), "Test segments": test, "Seeds": len(g),
               "n test": int(g["n_test"].mean())}
        for col, label in [("rank1", "Rank-1"), ("eer", "EER"), ("auc", "AUC"), ("softmax_acc", "Softmax acc.")]:
            if col in g and g[col].notna().any():
                v = g[col].astype(float)
                row[label] = f"{v.mean():.3f}" if len(v) < 2 else f"{v.mean():.3f} ± {v.std():.3f}"
            else:
                row[label] = ""
        out.append(row)
    table = pd.DataFrame(out)
    table["_t"] = table["Test segments"].map({t: i for i, t in enumerate(SUBSETS)})
    table = table.sort_values(["Method", "_t"]).drop(columns="_t")
    md = table.to_markdown(index=False)
    (root / f"by_condition_{args.split}.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
