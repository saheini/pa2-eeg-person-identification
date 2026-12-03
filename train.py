"""
Step 3: Train the Cui network with triplet loss (metric learning) or cross-entropy (classification).

Triplet loss:  each batch contains P subjects with K segments each (PK sampling).
               Default mining is batch-all; batch-hard (Hermans et al., 2017; Cui et al., 2022)
               is available via --mining hard.
Cross-entropy: same network with a classification head (comparison as in Cui et al., Tab. III).
               For evaluation, the 512-dim vector before the head is used as the embedding.

Evaluation is identical to the baseline (common.py): rank-1, rank-5, EER, AUC using subject centroids.

Examples:
    python3 train.py --data data/lemon_30ch_1s.npz --split random --loss triplet
    python3 train.py --data data/lemon_30ch_1s.npz --split ec2eo  --loss ce
    # quick test run: few subjects, small network, few epochs
    python3 train.py --data data/lemon_30ch_1s.npz --split random --max-subjects 40 --width 0.25 --epochs 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE

from common import SPLITS, centroid_eval, load_dataset, make_split, print_results, save_results
from models import CuiNet, batch_all_triplet_loss, batch_hard_triplet_loss


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Apple GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Normalizer:
    """Per-channel standardisation using mean and std estimated on training data."""

    def __init__(self, X: np.ndarray, idx: np.ndarray, seed: int = 0):
        sample = X[np.random.default_rng(seed).choice(idx, min(len(idx), 3000), replace=False)]
        sample = sample.astype(np.float32)
        self.mean = sample.mean((0, 2), keepdims=True)[0]
        self.std = sample.std((0, 2), keepdims=True)[0] + 1e-6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x.astype(np.float32) - self.mean) / self.std


def pk_batches(labels: np.ndarray, idx: np.ndarray, P: int, K: int, rng) -> list[np.ndarray]:
    """Batches of P subjects x K segments; one epoch covers roughly all training segments once."""
    by_subj = {s: idx[labels[idx] == s] for s in np.unique(labels[idx])}
    subjects = np.array(list(by_subj))
    P = min(P, len(subjects))
    batches = []
    for _ in range(max(1, len(idx) // (P * K))):
        chosen = rng.choice(subjects, P, replace=False)
        batches.append(np.concatenate([
            rng.choice(by_subj[s], K, replace=len(by_subj[s]) < K) for s in chosen]))
    return batches


def triplet_loss(e, yb, args, epoch=0):
    """Batch-all or batch-hard (optionally switch to batch-hard from epoch --hard-after)."""
    hard = args.mining == "hard" or (args.hard_after and epoch >= args.hard_after)
    if hard:
        return batch_hard_triplet_loss(e, yb, None if args.soft_margin else args.margin)
    return batch_all_triplet_loss(e, yb, args.margin)


@torch.no_grad()
def embed_all(model, X, idx, norm, device, bs=512, normalize=True) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        xb = torch.from_numpy(norm(X[idx[s:s + bs]])).to(device)
        e = model.embed(xb)
        out.append((F.normalize(e, dim=1) if normalize else e).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, model.fc.out_features))


@torch.no_grad()
def eval_loss(model, X, y, batches, norm, device, args, epoch) -> tuple[float, float]:
    model.eval()
    losses, accs = [], []
    for b in batches:
        xb = torch.from_numpy(norm(X[b])).to(device)
        yb = torch.from_numpy(y[b]).to(device)
        if args.loss == "triplet":
            e = model.embed(xb)
            e = F.normalize(e, dim=1) if args.normalize else e
            l, _ = triplet_loss(e, yb, args, epoch)
            losses.append(l.item())
        else:
            logits = model(xb)
            losses.append(F.cross_entropy(logits, yb).item())
            accs.append((logits.argmax(1) == yb).float().mean().item())
    return float(np.mean(losses)), float(np.mean(accs)) if accs else float("nan")


def plot_curves(hist: dict, out_dir: Path, args) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["train_loss"], label="training")
    ax.plot(hist["val_loss"], label="validation")
    if args.loss == "triplet":
        ax2 = ax.twinx()
        ax2.plot(hist["active"], color="grey", ls=":", label="active triplets")
        ax2.set_ylabel("fraction of active triplets")
        ax2.set_ylim(0, 1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(loc="upper right")
    ax.set_title(f"Training ({args.loss}, split {args.split})")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curve.png", dpi=150)
    plt.close(fig)


def plot_tsne(emb: np.ndarray, labels: np.ndarray, out_dir: Path, title: str, n_subj: int = 10, seed=0) -> None:
    rng = np.random.default_rng(seed)
    subj = rng.choice(np.unique(labels), min(n_subj, len(np.unique(labels))), replace=False)
    idx = np.where(np.isin(labels, subj))[0]
    if len(idx) > 2000:
        idx = rng.choice(idx, 2000, replace=False)
    if len(idx) < 10:
        return
    Z = TSNE(2, perplexity=min(30, len(idx) // 4), init="pca", random_state=seed).fit_transform(emb[idx])
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, s in enumerate(subj):
        k = labels[idx] == s
        ax.scatter(Z[k, 0], Z[k, 1], s=8, color=plt.cm.tab10(i % 10), label=f"subject {i + 1}")
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, markerscale=2, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "tsne_test_embeddings.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="random", choices=SPLITS)
    ap.add_argument("--loss", default="triplet", choices=["triplet", "ce"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8, help="stop if validation loss does not improve for this many epochs")
    ap.add_argument("--P", type=int, default=32, help="subjects per batch (triplet)")
    ap.add_argument("--K", type=int, default=4, help="segments per subject and batch (triplet)")
    ap.add_argument("--batch-size", type=int, default=128, help="batch size (cross-entropy)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--soft-margin", action="store_true", help="soft-margin variant (batch-hard only)")
    ap.add_argument("--mining", default="all", choices=["all", "hard"],
                    help="all = batch-all (stable), hard = batch-hard (Hermans/Cui)")
    ap.add_argument("--hard-after", type=int, default=0,
                    help="switch to batch-hard from this epoch on (0 = never)")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false",
                    help="do not L2-normalise embeddings")
    ap.add_argument("--emb-dim", type=int, default=512)
    ap.add_argument("--width", type=float, default=1.0, help="<1 = smaller network for quick runs")
    ap.add_argument("--no-lstm", dest="lstm", action="store_false",
                    help="ablation: network without LSTM (CNN -> attention -> FC)")
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device()
    name = (f"{args.loss}_{args.split}" + (f"_{args.max_subjects}subj" if args.max_subjects else "")
            + ("" if args.lstm else "_nolstm") + f"_seed{args.seed}")
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(args.data, args.max_subjects, args.seed)
    X, y = data["X"], data["y"].astype(np.int64)
    sp = make_split(data, args.split, seed=args.seed)
    norm = Normalizer(X, sp["train"], args.seed)
    n_classes = len(data["subjects"]) if args.loss == "ce" else None
    model = CuiNet(X.shape[1], args.emb_dim, width=args.width, n_classes=n_classes, use_lstm=args.lstm).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | segments: {len(y)} | subjects: {len(data['subjects'])} | "
          f"split: {sp['desc']} | parameters: {n_params / 1e6:.2f} M")
    print(f"Train: {len(sp['train'])} | validation: {len(sp['val'])} | "
          f"gallery: {len(sp['gallery'])} | probe: {len(sp['probe'])}")

    val_rng = np.random.default_rng(args.seed + 1)
    if args.loss == "triplet":
        val_batches = pk_batches(y, sp["val"], args.P, args.K, val_rng)[:50]
    else:
        v = val_rng.permutation(sp["val"])
        val_batches = [v[s:s + args.batch_size] for s in range(0, len(v), args.batch_size)][:50]

    hist = {"train_loss": [], "val_loss": [], "active": [], "val_acc": []}
    best, bad, ckpt = np.inf, 0, out_dir / "best_model.pt"
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        if args.loss == "triplet":
            batches = pk_batches(y, sp["train"], args.P, args.K, rng)
        else:
            perm = rng.permutation(sp["train"])
            batches = [perm[s:s + args.batch_size] for s in range(0, len(perm), args.batch_size)]
        losses, actives = [], []
        for b in batches:
            xb = torch.from_numpy(norm(X[b])).to(device)
            yb = torch.from_numpy(y[b]).to(device)
            if args.loss == "triplet":
                e = model.embed(xb)
                e = F.normalize(e, dim=1) if args.normalize else e
                loss, active = triplet_loss(e, yb, args, ep)
                actives.append(active.item())
            else:
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        vl, vacc = eval_loss(model, X, y, val_batches, norm, device, args, ep)
        hist["train_loss"].append(float(np.mean(losses)))
        hist["val_loss"].append(vl)
        hist["active"].append(float(np.mean(actives)) if actives else float("nan"))
        hist["val_acc"].append(vacc)
        extra = f" | active triplets {hist['active'][-1]:.2f}" if actives else f" | val accuracy {vacc:.3f}"
        print(f"Epoch {ep:3d} | train loss {hist['train_loss'][-1]:.4f} | val loss {vl:.4f}{extra} "
              f"| {time.time() - t0:.0f} s")
        if vl < best - 1e-4:
            best, bad = vl, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"No improvement for {args.patience} epochs -> early stopping.")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    plot_curves(hist, out_dir, args)

    # Evaluation: embeddings for gallery and probe
    norm_emb = args.normalize if args.loss == "triplet" else False
    g = embed_all(model, X, sp["gallery"], norm, device, normalize=norm_emb)
    p = embed_all(model, X, sp["probe"], norm, device, normalize=norm_emb)
    res = centroid_eval(g, y[sp["gallery"]], p, y[sp["probe"]])
    if args.loss == "ce" and sp["closed"]:
        model.eval()
        correct = 0
        with torch.no_grad():
            for s in range(0, len(sp["probe"]), 512):
                b = sp["probe"][s:s + 512]
                correct += (model(torch.from_numpy(norm(X[b])).to(device)).argmax(1).cpu().numpy() == y[b]).sum()
        res["softmax_acc"] = float(correct / len(sp["probe"]))
    res.update(method=f"cui_{args.loss}" + ("" if args.lstm else "_nolstm"), split=args.split, split_desc=sp["desc"],
               epochs_run=len(hist["train_loss"]), train_minutes=round((time.time() - t0) / 60, 1),
               args=vars(args), device=str(device), n_params=n_params)
    net = "Cui network" if args.lstm else "Cui network without LSTM"
    print_results(res, f"{net}, {args.loss} | {args.split}: {sp['desc']}")
    save_results(res, out_dir, f"{net} ({args.loss}), split {args.split}")
    (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
    plot_tsne(p, y[sp["probe"]], out_dir, f"Test embeddings, 10 subjects ({args.loss}, {args.split})")
    print(f"Results saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
