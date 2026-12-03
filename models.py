"""
Network architecture following Cui et al. (2022): 1DCNN-ALSTM.

From the paper (Section 2.3):
- 5 convolutional layers (1D, kernel 3, stride 1) with 1024, 512, 256, 128, 64 filters,
  4 batch-normalisation layers
- 2-layer LSTM followed by an attention layer (weighted sum over time)
- fully connected layer -> 512-dimensional embedding

Not specified in the paper and chosen here (to be reported):
- activation function (ReLU), padding (sequence length preserved),
- LSTM size: "160" is interpreted as the hidden size,
- form of the attention layer (additive attention).

width < 1 shrinks all convolutional layers (e.g. 0.25 for quick runs).
use_lstm=False removes the LSTM (ablation): the attention layer then works directly on the
64 CNN feature channels, everything else stays the same.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPool(nn.Module):
    """Additive attention over time: one weight per time step, then a weighted sum."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # h: (B, T, D)
        a = torch.softmax(self.score(torch.tanh(self.proj(h))), dim=1)  # (B, T, 1)
        return (a * h).sum(1)


class CuiNet(nn.Module):
    def __init__(self, n_channels: int, emb_dim: int = 512, lstm_hidden: int = 160,
                 width: float = 1.0, n_classes: int | None = None, use_lstm: bool = True):
        super().__init__()
        filters = [max(8, int(f * width)) for f in (1024, 512, 256, 128, 64)]
        layers, c_in = [], n_channels
        for i, c_out in enumerate(filters):
            layers.append(nn.Conv1d(c_in, c_out, kernel_size=3, stride=1, padding=1))
            if i < 4:  # 4 batch-normalisation layers as in the paper
                layers.append(nn.BatchNorm1d(c_out))
            layers.append(nn.ReLU())
            c_in = c_out
        self.cnn = nn.Sequential(*layers)
        if use_lstm:
            self.lstm = nn.LSTM(c_in, lstm_hidden, num_layers=2, batch_first=True)
            feat = lstm_hidden
        else:
            self.lstm = None  # ablation: CNN -> attention -> FC
            feat = c_in
        self.attn = AttentionPool(feat)
        self.fc = nn.Linear(feat, emb_dim)
        self.head = nn.Linear(emb_dim, n_classes) if n_classes else None  # cross-entropy only

    def embed(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, channels, time)
        h = self.cnn(x).transpose(1, 2)  # (B, time, filters)
        if self.lstm is not None:
            h, _ = self.lstm(h)
        return self.fc(self.attn(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x)
        return self.head(F.relu(e)) if self.head is not None else e


def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float | None = 0.2):
    """Batch-hard triplet loss (Hermans et al., 2017).

    For every segment (anchor) in the batch: the farthest segment of the same subject
    (hardest positive) and the closest segment of a different subject (hardest negative).
    margin=None -> soft-margin variant (softplus).
    Returns the loss and the fraction of active triplets (loss > 0) to monitor training.
    """
    d = torch.cdist(emb, emb)  # Euclidean, not squared
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    hardest_pos = d.masked_fill(~same | eye, float("-inf")).max(1).values
    hardest_neg = d.masked_fill(same, float("inf")).min(1).values
    diff = hardest_pos - hardest_neg
    if margin is None:
        losses = F.softplus(diff)
        active = (diff > 0).float().mean()
    else:
        losses = F.relu(diff + margin)
        active = (losses > 0).float().mean()
    return losses.mean(), active


def batch_all_triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.2):
    """Batch-all triplet loss (Hermans et al., 2017): mean over all triplets in the batch
    that still have a loss > 0. More stable than batch-hard at the start of training because
    not only the most extreme pairs count (prevents all embeddings collapsing to one point)."""
    d = torch.cdist(emb, emb)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos = same & ~eye                                  # (a, p)
    neg = ~same                                        # (a, n)
    valid = pos[:, :, None] & neg[:, None, :]          # (a, p, n)
    trip = F.relu(d[:, :, None] - d[:, None, :] + margin)[valid]
    active = trip > 1e-8
    loss = trip[active].mean() if active.any() else trip.sum() * 0
    return loss, active.float().mean()
