"""Benchmark a trained translation model and write a plain-text report.

Covers three things:
    - Quality:  BLEU, chrF, exact match against the held-out test split
    - Likelihood: teacher-forced loss, perplexity, token accuracy
    - Speed:    decoding throughput for greedy and beam search
"""

import json
import os
import platform
import time
from datetime import datetime

import torch
import torch.nn.functional as F

from .config import TrainConfig
from .data import group_by_source
from .dataset import get_dataloader
from .metrics import chrf, corpus_bleu
from .tokenizer import TOKENIZER_PATH
from .translate import DEFAULT_CHECKPOINT, Translator


def resolve_device(name: str) -> torch.device:
    """Resolve 'auto' to the best available device."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_test_pairs(path):
    """Read a split CSV into (english, hindi) pairs."""
    import csv

    with open(path, "r", encoding="utf-8", newline="") as f:
        return [
            (row["English"].strip(), row["Hindi"].strip())
            for row in csv.DictReader(f)
            if row.get("English", "").strip() and row.get("Hindi", "").strip()
        ]


@torch.no_grad()
def eval_likelihood(model, loader, device, pad_id):
    """Teacher-forced loss, perplexity and next-token accuracy."""
    model.eval()

    total_loss, total_tokens = 0.0, 0
    correct_1, correct_5 = 0, 0
    t0 = time.perf_counter()

    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = (
            src.to(device), tgt_in.to(device), tgt_out.to(device)
        )
        logits = model(src, tgt_in)

        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = tgt_out.reshape(-1)

        total_loss += F.cross_entropy(
            flat_logits, flat_targets, ignore_index=pad_id, reduction="sum"
        ).item()

        mask = flat_targets != pad_id
        total_tokens += int(mask.sum().item())

        top5 = flat_logits.topk(5, dim=-1).indices
        hits = (top5 == flat_targets.unsqueeze(-1)) & mask.unsqueeze(-1)
        correct_1 += int(hits[:, 0].sum().item())
        correct_5 += int(hits.any(dim=-1).sum().item())

    avg_loss = total_loss / max(1, total_tokens)

    return {
        "tokens": total_tokens,
        "loss": avg_loss,
        "perplexity": float(torch.exp(torch.tensor(avg_loss))),
        "top1_accuracy": correct_1 / max(1, total_tokens),
        "top5_accuracy": correct_5 / max(1, total_tokens),
        "seconds": time.perf_counter() - t0,
    }


def eval_quality(translator, pairs, beam_size, max_new_tokens, batch_size=32):
    """
    Translate every test sentence and score it against all its references.

    Greedy decoding runs batched (that is the honest throughput number for
    bulk translation); beam search runs one sentence at a time.
    """
    grouped = group_by_source(pairs)
    sources = sorted(grouped)
    references = [grouped[src] for src in sources]

    device = translator.device
    t0 = time.perf_counter()

    if beam_size <= 1:
        hypotheses = []
        for i in range(0, len(sources), batch_size):
            hypotheses.extend(
                translator.translate_batch(
                    sources[i:i + batch_size], max_new_tokens
                )
            )
    else:
        hypotheses = [
            translator.translate(src, beam_size, max_new_tokens)
            for src in sources
        ]

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    bleu = corpus_bleu(hypotheses, references)
    chrf_score = chrf(hypotheses, references)

    exact = sum(
        1 for hyp, refs in zip(hypotheses, references) if hyp in refs
    )
    out_tokens = sum(
        len(translator.tokenizer.encode(h).ids) for h in hypotheses
    )

    return {
        "sentences": len(sources),
        "beam_size": beam_size,
        "bleu": bleu["bleu"],
        "precisions": bleu["precisions"],
        "brevity_penalty": bleu["brevity_penalty"],
        "chrf": chrf_score["chrf"],
        "chrf_precision": chrf_score["precision"],
        "chrf_recall": chrf_score["recall"],
        "exact_match": exact / max(1, len(sources)),
        "seconds": elapsed,
        "sentences_per_second": len(sources) / max(1e-9, elapsed),
        "ms_per_sentence": 1000 * elapsed / max(1, len(sources)),
        "tokens_per_second": out_tokens / max(1e-9, elapsed),
        "avg_output_tokens": out_tokens / max(1, len(sources)),
        "samples": [
            {"source": s, "hypothesis": h, "references": r}
            for s, h, r in zip(sources[:10], hypotheses[:10], references[:10])
        ],
    }


def format_report(result, meta):
    """Render the benchmark results as a plain-text report."""
    lines = []
    add = lines.append
    rule = "=" * 72

    add(rule)
    add("TRANSLATION BENCHMARK — ENGLISH TO HINDI")
    add(rule)
    add(f"Date          : {meta['date']}")
    add(f"Device        : {meta['device']}")
    add(f"Torch         : {meta['torch']}")
    add(f"Python        : {meta['python']}")
    add(f"Platform      : {meta['platform']}")
    add(f"Checkpoint    : {meta['checkpoint']}")
    add(f"Test data     : {meta['data']}")
    add("")

    add("-- Model ----------------------------------------------------------")
    cfg = result["config"]
    add(f"Parameters        : {result['params']:,} "
        f"({result['params'] / 1e6:.2f}M)")
    add(f"Architecture      : {cfg['n_encoder_layers']} encoder + "
        f"{cfg['n_decoder_layers']} decoder layers / {cfg['d_model']}D / "
        f"{cfg['n_heads']}H / {cfg['ffn_hidden']}FFN")
    add(f"Vocabulary        : {cfg['vocab_size']:,} (shared EN+HI)")
    add(f"Checkpoint size   : {result['checkpoint_mb']:.1f} MB")
    if result["step"] is not None:
        add(f"Training step     : {result['step']:,}")
    if result["val_loss"] is not None:
        add(f"Val loss at save  : {result['val_loss']:.4f}")
    add("")

    lk = result["likelihood"]
    add("-- Likelihood (teacher forced) ------------------------------------")
    add(f"Scored tokens     : {lk['tokens']:,}")
    add(f"Loss (per token)  : {lk['loss']:.4f}")
    add(f"Perplexity        : {lk['perplexity']:.2f}")
    add(f"Top-1 accuracy    : {lk['top1_accuracy'] * 100:.2f}%")
    add(f"Top-5 accuracy    : {lk['top5_accuracy'] * 100:.2f}%")
    add("")

    for label, q in result["quality"]:
        add(f"-- Quality: {label} " + "-" * max(0, 54 - len(label)))
        add(f"Test sentences    : {q['sentences']}")
        add(f"BLEU              : {q['bleu']:.2f}")
        add("n-gram precision  : " + "  ".join(
            f"{n + 1}-gram {p:.1f}" for n, p in enumerate(q["precisions"])
        ))
        add(f"Brevity penalty   : {q['brevity_penalty']:.3f}")
        add(f"chrF              : {q['chrf']:.2f} "
            f"(precision {q['chrf_precision']:.1f}, "
            f"recall {q['chrf_recall']:.1f})")
        add(f"Exact match       : {q['exact_match'] * 100:.1f}%")
        add(f"Throughput        : {q['sentences_per_second']:.1f} sentences/s "
            f"({q['ms_per_sentence']:.1f} ms each)")
        add(f"Output tokens     : {q['tokens_per_second']:.1f} tok/s, "
            f"{q['avg_output_tokens']:.1f} per sentence")
        add("")

    add("-- Sample translations --------------------------------------------")
    for i, s in enumerate(result["quality"][0][1]["samples"], 1):
        add(f"[{i}] EN   {s['source']}")
        add(f"    OUT  {s['hypothesis']}")
        for ref in s["references"]:
            add(f"    REF  {ref}")
        add("")

    add(rule)
    add("End of report")
    add(rule)

    return "\n".join(lines)
