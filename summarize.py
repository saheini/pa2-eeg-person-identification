"""
Step 4: Collect all results in one table (for the report and meetings).

Runs with the same method, split, number of subjects and network width are grouped;
if several seeds exist, the table shows mean ± standard deviation over seeds.

    python3 summarize.py --results results_full
-> <results>/summary.md, summary.csv (grouped) and summary_runs.csv (one row per run)
"""

import argparse
import json
from pathlib import Path

import pandas as pd

METHOD_NAMES = {"bandpower_distance": "Bandpower (baseline)",
                "cui_triplet": "Cui network, triplet loss",
                "cui_ce": "Cui network, cross-entropy",
                "cui_triplet_nolstm": "Cui network without LSTM, triplet loss",
                "cui_ce_nolstm": "Cui network without LSTM, cross-entropy"}
SPLIT_ORDER = {"random": 0, "ec2ec": 1, "eo2eo": 2, "ec2eo": 3, "eo2ec": 4, "openset": 5}
METRICS = ["Rank-1", "Rank-5", "EER", "AUC", "Softmax acc."]


def fmt(mean: float, std: float, n: int) -> str:
    if pd.isna(mean):
        return ""
    return f"{mean:.3f}" if n < 2 else f"{mean:.3f} ± {std:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    root = Path(args.results)

    rows = []
    for f in sorted(root.rglob("results.json")):
        r = json.loads(f.read_text())
        a = r.get("args", {})
        rows.append({
            "Method": METHOD_NAMES.get(r.get("method"), r.get("method")),
            "Split": r.get("split"),
            "Subjects": r.get("n_gallery_subjects"),
            "Width": a.get("width", "-"),
            "Seed": r.get("seed", a.get("seed")),
            "Rank-1": r.get("rank1"), "Rank-5": r.get("rank5"),
            "EER": r.get("eer"), "AUC": r.get("auc"),
            "Softmax acc.": r.get("softmax_acc"),
            "Chance rank-1": r.get("chance_rank1"),
            "Epochs": r.get("epochs_run"), "Minutes": r.get("train_minutes"),
            "Folder": str(f.parent.relative_to(root)),
        })
    if not rows:
        print("No results found.")
        return

    runs = pd.DataFrame(rows)
    runs.to_csv(root / "summary_runs.csv", index=False)

    keys = ["Split", "Method", "Subjects", "Width"]
    out = []
    for k, g in runs.groupby(keys, dropna=False, sort=False):
        row = dict(zip(keys, k))
        row["Seeds"] = len(g)
        for m in METRICS:
            row[m] = fmt(g[m].astype(float).mean(), g[m].astype(float).std(), g[m].notna().sum())
        row["Chance rank-1"] = f"{g['Chance rank-1'].mean():.3f}"
        out.append(row)
    table = pd.DataFrame(out)
    table = table.assign(_o=table["Split"].map(SPLIT_ORDER)).sort_values(["_o", "Method"]).drop(columns="_o")
    table.to_csv(root / "summary.csv", index=False)
    md = table.to_markdown(index=False)
    (root / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
