"""Training loop for the English to Hindi translation model."""

import json
import math
import os
import time

import torch
import torch.nn.functional as F

from .config import ModelConfig, TrainConfig
from .dataset import get_dataloader
from .model import Seq2SeqTransformer
from .tokenizer import TOKENIZER_PATH


def get_device(config: TrainConfig):
    """Auto-detect the best available device."""
    if config.device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(config.device)


def compute_loss(logits, targets, pad_id=0, label_smoothing=0.1):
    """
    Cross-entropy over the target tokens, ignoring padding.

    Label smoothing spreads a little probability mass over the whole
    vocabulary instead of demanding all of it on one token. On a corpus this
    small that is a meaningful regulariser -- a sentence usually has several
    valid translations, so being certain about one exact wording is wrong.
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=label_smoothing,
    )


def get_lr(step: int, config: TrainConfig) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if step < config.warmup_steps:
        return config.learning_rate * step / max(1, config.warmup_steps)

    progress = (step - config.warmup_steps) / max(
        1, config.max_steps - config.warmup_steps
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr + (config.learning_rate - config.min_lr) * coeff


@torch.no_grad()
def evaluate(model, loader, device, pad_id=0):
    """
    Average validation loss per token.

    Unsmoothed, so the number is a true likelihood and stays comparable with
    the perplexity reported by the benchmark.
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0

    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = (
            src.to(device), tgt_in.to(device), tgt_out.to(device)
        )
        logits = model(src, tgt_in)

        total_loss += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt_out.reshape(-1),
            ignore_index=pad_id,
            reduction="sum",
        ).item()
        total_tokens += int((tgt_out != pad_id).sum().item())

    model.train()
    return total_loss / max(1, total_tokens)
