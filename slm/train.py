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
def evaluate(model, loader, device, pad_id=0, max_batches=50):
    """
    Average validation loss per token.

    Unsmoothed, so the number is a true likelihood and stays comparable with
    the perplexity reported by the benchmark. Capped at max_batches so a
    large validation split does not stall training every eval interval.
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0

    for i, (src, tgt_in, tgt_out) in enumerate(loader):
        if i >= max_batches:
            break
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


def train():
    """Train the translation model and checkpoint the best validation loss."""
    mc = ModelConfig()
    tc = TrainConfig()
    device = get_device(tc)
    torch.manual_seed(tc.seed)

    print(f"Device: {device}")

    train_path = os.path.join(tc.data_dir, "train.csv")
    val_path = os.path.join(tc.data_dir, "val.csv")

    for path in (TOKENIZER_PATH, train_path, val_path):
        if not os.path.exists(path):
            print(f"Error: {path} not found.")
            print("Run 'python main.py prepare' first.")
            return

    model = Seq2SeqTransformer(mc).to(device)
    print(model.param_summary())

    train_loader = get_dataloader(
        train_path, TOKENIZER_PATH, mc.max_seq_len, tc.batch_size,
        shuffle=True, pad_id=mc.pad_id,
    )
    val_loader = get_dataloader(
        val_path, TOKENIZER_PATH, mc.max_seq_len, tc.batch_size,
        shuffle=False, pad_id=mc.pad_id,
    )
    print(f"Train: {len(train_loader.dataset):,} pairs")
    print(f"Val:   {len(val_loader.dataset):,} pairs")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tc.learning_rate,
        weight_decay=tc.weight_decay,
        betas=(0.9, 0.98),
    )

    # Mixed precision on CUDA: roughly halves activation memory and uses the
    # tensor cores, which is what makes this model size trainable on a small
    # card. The GradScaler keeps fp16 gradients from underflowing to zero.
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    os.makedirs(tc.output_dir, exist_ok=True)
    with open(os.path.join(tc.output_dir, "config.json"), "w") as f:
        json.dump({"model": vars(mc), "train": vars(tc)}, f, indent=2)

    model.train()
    step = 0
    best_val = float("inf")
    losses = []
    t0 = time.time()

    print(f"\nTraining for {tc.max_steps} steps...")
    print(f"{'Step':>6} | {'LR':>9} | {'Train':>8} | {'Val':>8} | {'Time':>7}")
    print("-" * 52)

    while step < tc.max_steps:
        for src, tgt_in, tgt_out in train_loader:
            if step >= tc.max_steps:
                break

            src, tgt_in, tgt_out = (
                src.to(device), tgt_in.to(device), tgt_out.to(device)
            )

            lr = get_lr(step, tc)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(src, tgt_in)
                    loss = compute_loss(
                        logits, tgt_out, mc.pad_id, tc.label_smoothing
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(src, tgt_in)
                loss = compute_loss(
                    logits, tgt_out, mc.pad_id, tc.label_smoothing
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)

            losses.append(loss.item())

            if step % 100 == 0:
                avg = sum(losses[-100:]) / len(losses[-100:])
                print(
                    f"{step:6d} | {lr:9.6f} | {avg:8.4f} | "
                    f"{'--':>8} | {time.time() - t0:6.1f}s"
                )

            if step > 0 and step % tc.eval_interval == 0:
                val_loss = evaluate(model, val_loader, device, mc.pad_id)
                avg = sum(losses[-tc.eval_interval:]) / min(
                    len(losses), tc.eval_interval
                )
                print(
                    f"{step:6d} | {lr:9.6f} | {avg:8.4f} | "
                    f"{val_loss:8.4f} | {time.time() - t0:6.1f}s"
                )

                if val_loss < best_val:
                    best_val = val_loss
                    torch.save(
                        {
                            "step": step,
                            "model_state_dict": model.state_dict(),
                            "config": vars(mc),
                            "val_loss": val_loss,
                        },
                        os.path.join(tc.output_dir, "best_model.pt"),
                    )
                    print(f"  -> best model saved (val={val_loss:.4f}, "
                          f"ppl={math.exp(val_loss):.2f})")

            # Rolling checkpoint so a long run survives an interruption
            if step > 0 and step % tc.save_interval == 0:
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "config": vars(mc),
                    },
                    os.path.join(tc.output_dir, "last_model.pt"),
                )

            step += 1

    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "config": vars(mc),
            "train_losses": losses,
        },
        os.path.join(tc.output_dir, "final_model.pt"),
    )

    print(f"\nDone in {time.time() - t0:.0f}s. "
          f"Best val loss: {best_val:.4f} (ppl {math.exp(best_val):.2f})")
    print(f"Checkpoints in: {tc.output_dir}/")


if __name__ == "__main__":
    train()
