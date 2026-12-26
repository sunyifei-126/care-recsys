"""Causal self-attention next-item scorer and per-user bootstrap training."""

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import FIRST, PAD, Sample, batches, bootstrap


@dataclass(frozen=True)
class ModelConfig:
    width: int = 32
    length: int = 16
    heads: int = 1
    layers: int = 2
    dropout: float = 0.15

    def __post_init__(self):
        if min(self.width, self.length, self.heads, self.layers) < 1 or self.width % self.heads:
            raise ValueError("positive sizes and width divisible by heads required")
        if not 0 <= self.dropout < 1:
            raise ValueError("invalid dropout")


class SASRec(nn.Module):
    """Inputs [batch, time], right padded. Outputs logits [batch, catalog]."""

    def __init__(self, items: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.item = nn.Embedding(items + FIRST, cfg.width, padding_idx=PAD)
        self.position = nn.Embedding(cfg.length, cfg.width)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    cfg.width,
                    cfg.heads,
                    dim_feedforward=cfg.width * 2,
                    dropout=cfg.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, items)

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or not 0 < x.size(1) <= self.cfg.length:
            raise ValueError("expected a batch of bounded histories")
        valid = x.ne(PAD)
        if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("nonempty, right-padded histories required")
        positions = torch.arange(x.size(1), device=x.device)
        state = self.drop(self.item(x) + self.position(positions))
        future = positions[None, :] > positions[:, None]
        for layer in self.blocks:
            state = layer(state, src_mask=future, src_key_padding_mask=~valid)
        return self.norm(state)

    def forward(self, x: Tensor) -> Tensor:
        state = self.encode(x)
        last = x.ne(PAD).sum(1) - 1
        return self.head(state[torch.arange(len(x), device=x.device), last])


def train_expert(
    samples: list[Sample],
    n_items: int,
    cfg: ModelConfig,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    negatives: int,
):
    """One positive and uniformly sampled distinct non-target columns per pair."""
    if min(epochs, batch_size, negatives) < 1 or lr <= 0:
        raise ValueError("training arguments must be positive")
    torch.manual_seed(seed)
    model = SASRec(n_items, cfg)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    data = bootstrap(samples, seed)
    shuffle = random.Random(seed)
    epoch_losses = []
    for _ in range(epochs):
        shuffle.shuffle(data)
        total = 0.0
        for x, y in batches(data, batch_size):
            logits = model(x)
            positive = logits.gather(1, y[:, None])
            # No future interactions are used to filter negatives. Repeats are possible.
            keys = torch.rand_like(logits).scatter_(1, y[:, None], -1.0)
            cols = keys.topk(min(n_items - 1, negatives), dim=1).indices
            negative = logits.gather(1, cols)
            loss = F.softplus(-positive).mean() + F.softplus(negative).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite BCE")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            total += loss.item() * len(x)
        epoch_losses.append(total / len(data))
    return model.eval(), epoch_losses


@torch.inference_mode()
def probabilities(models: list[SASRec], x: Tensor) -> Tensor:
    """Frozen model scores [batch, expert, catalog]."""
    return torch.stack([m(x).sigmoid() for m in models], dim=1)
