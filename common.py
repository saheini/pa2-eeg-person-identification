"""
Shared building blocks for the baseline and the neural models:
data loading, splits, evaluation (identification and verification).

Splits
------
random   : segments randomly split 80/10/10 (train/validation/test), as in Cui et al. (2022).
           Training and test segments come from the same recordings -> probably optimistic.
ec2eo    : train on eyes closed (EC), test on eyes open (EO), same subjects.
eo2ec    : the other way round.
ec2ec    : only eyes closed; segments randomly split 80/10/10 (train and test from the same recording).
eo2eo    : the same with eyes open only. Together with ec2eo / eo2ec this gives a full 2 x 2 design.
openset  : 20 % of the subjects are never seen during training. For these subjects, EC serves
           as the reference ("enrolment", gallery) and EO as the query ("probe").

Evaluation (identical for all splits)
-------------------------------------
For every gallery subject, the mean of their vectors (centroid) is computed.
Every probe segment is compared with all centroids (Euclidean distance).
- Rank-1 / rank-5: is the correct subject at position 1 / among the first 5?
- Verification: distance to the correct subject (genuine) vs. to other subjects (impostor)
  -> ROC curve, AUC and equal error rate (EER).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

SPLITS = ("random", "ec2eo", "eo2ec", "ec2ec", "eo2eo", "openset")


def load_dataset(path: str | Path, max_subjects: int | None = None, seed: int = 42) -> dict:
    d = np.load(path, allow_pickle=False)
    data = {k: d[k] for k in d.files}
    if max_subjects:
        rng = np.random.default_rng(seed)
        keep_subj = rng.choice(data["subjects"], size=min(max_subjects, len(data["subjects"])), replace=False)
        mask = np.isin(data["subject"], keep_subj)
        for k in ("X", "subject", "condition", "t_start"):
            data[k] = data[k][mask]
        data["subjects"] = np.unique(data["subject"])
        data["y"] = np.searchsorted(data["subjects"], data["subject"])
    return data


def make_split(data: dict, kind: str, seed: int = 42, val_frac: float = 0.1,
               test_frac: float = 0.1, open_frac: float = 0.2) -> dict:
    """Returns index arrays: train, val, gallery, probe (+ description)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(data["y"]))
    cond = data["condition"]

    def split_off(indices, frac):
        indices = rng.permutation(indices)
        k = int(round(len(indices) * frac))
        return indices[k:], indices[:k]

    if kind == "random":
        rest, test = split_off(idx, test_frac)
        train, val = split_off(rest, val_frac / (1 - test_frac))
        return dict(train=train, val=val, gallery=train, probe=test, closed=True,
                    desc="random segments 80/10/10 (as Cui et al.)")
    if kind in ("ec2ec", "eo2eo"):
        c = "EC" if kind == "ec2ec" else "EO"
        rest, test = split_off(idx[cond == c], test_frac)
        train, val = split_off(rest, val_frac / (1 - test_frac))
        return dict(train=train, val=val, gallery=train, probe=test, closed=True,
                    desc=f"only {c}: random segments 80/10/10")
    if kind in ("ec2eo", "eo2ec"):
        src, dst = ("EC", "EO") if kind == "ec2eo" else ("EO", "EC")
        train, val = split_off(idx[cond == src], val_frac)
        return dict(train=train, val=val, gallery=train, probe=idx[cond == dst], closed=True,
                    desc=f"train {src}, test {dst}")
    if kind == "openset":
        subjects = rng.permutation(data["subjects"])
        n_test = int(round(len(subjects) * open_frac))
        is_test = np.isin(data["subject"], subjects[:n_test])
        train, val = split_off(idx[~is_test], val_frac)
        gallery = idx[is_test & (cond == "EC")]
        probe = idx[is_test & (cond == "EO")]
        return dict(train=train, val=val, gallery=gallery, probe=probe, closed=False,
                    desc=f"{n_test} unseen subjects: reference EC, probe EO")
    raise ValueError(f"Unknown split: {kind}")


def centroid_eval(g_emb: np.ndarray, g_lab: np.ndarray, p_emb: np.ndarray, p_lab: np.ndarray,
                  max_impostor: int = 200_000, seed: int = 0) -> dict:
    """Identification and verification based on distances to subject centroids."""
    labels = np.unique(g_lab)
    cent = np.stack([g_emb[g_lab == l].mean(0) for l in labels]).astype(np.float32)
    p_emb = p_emb.astype(np.float32)
    # Euclidean distances (n_probe x n_subjects), computed in blocks to save memory
    D = np.empty((len(p_emb), len(labels)), dtype=np.float32)
    c2 = (cent ** 2).sum(1)
    for s in range(0, len(p_emb), 4096):
        e = p_emb[s:s + 4096]
        D[s:s + 4096] = np.sqrt(np.maximum((e ** 2).sum(1)[:, None] + c2[None] - 2 * e @ cent.T, 0))

    true_col = np.searchsorted(labels, p_lab)
    true_d = D[np.arange(len(D)), true_col]
    # Rank of the correct subject (0 = position 1). Ties count against the model,
    # otherwise a collapsed model (all distances equal) would falsely look good.
    rank = (D <= true_d[:, None]).sum(1) - 1
    genuine = true_d
    mask = np.ones_like(D, dtype=bool)
    mask[np.arange(len(D)), true_col] = False
    impostor = D[mask]
    if len(impostor) > max_impostor:
        impostor = np.random.default_rng(seed).choice(impostor, max_impostor, replace=False)

    y_true = np.r_[np.ones(len(genuine)), np.zeros(len(impostor))]
    scores = -np.r_[genuine, impostor]  # smaller distance = more likely the same subject
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return dict(
        n_gallery_subjects=int(len(labels)), n_probe_segments=int(len(p_emb)),
        rank1=float((rank == 0).mean()), rank5=float((rank < 5).mean()),
        eer=float((fpr[i] + fnr[i]) / 2), auc=float(roc_auc_score(y_true, scores)),
        chance_rank1=float(1 / len(labels)),
        _genuine=genuine, _impostor=impostor, _fpr=fpr, _tpr=tpr,
    )


def save_results(res: dict, out_dir: Path, title: str) -> None:
    """Saves metrics (JSON) plus distance histogram and ROC curve (PNG)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in res.items() if not k.startswith("_")}
    (out_dir / "results.json").write_text(json.dumps(clean, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(0, np.percentile(np.r_[res["_genuine"], res["_impostor"]], 99.5), 60)
    axes[0].hist(res["_impostor"], bins=bins, density=True, alpha=0.6, color="#B5525C", label="different subject (impostor)")
    axes[0].hist(res["_genuine"], bins=bins, density=True, alpha=0.6, color="#3E7CB1", label="same subject (genuine)")
    axes[0].set_xlabel("distance to subject centroid")
    axes[0].set_ylabel("density")
    axes[0].set_title("Distance distributions")
    axes[0].legend()
    axes[1].plot(res["_fpr"], res["_tpr"], color="#3E7CB1")
    axes[1].plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
    axes[1].set_xlabel("false acceptance rate")
    axes[1].set_ylabel("true acceptance rate")
    axes[1].set_title(f"ROC (AUC {res['auc']:.3f}, EER {res['eer']:.3f})")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_dir / "distances_roc.png", dpi=150)
    plt.close(fig)


def print_results(res: dict, label: str) -> None:
    print(f"\n== {label} ==")
    for k in ("rank1", "rank5", "eer", "auc"):
        print(f"  {k:6s}: {res[k]:.3f}")
    if "softmax_acc" in res:
        print(f"  softmax accuracy: {res['softmax_acc']:.3f}")
    print(f"  chance rank-1: {res['chance_rank1']:.3f} "
          f"({res['n_gallery_subjects']} subjects, {res['n_probe_segments']} probe segments)")
