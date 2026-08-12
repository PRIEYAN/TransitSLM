"""Prepare the corpus: split it, then train the tokenizer."""

import os

from .config import ModelConfig, TrainConfig
from .data import CORPUS_PATH, load_pairs, split_pairs, write_pairs
from .tokenizer import TOKENIZER_PATH, special_ids, train_tokenizer


def prepare(corpus_path=CORPUS_PATH):
    """Build train/val/test splits and train the shared BPE tokenizer."""
    mc = ModelConfig()
    tc = TrainConfig()

    print(f"Loading corpus: {corpus_path}")
    pairs = load_pairs(corpus_path)
    print(f"  {len(pairs):,} unique sentence pairs")

    splits = split_pairs(pairs, seed=tc.seed)

    for name in ("train", "val", "test"):
        path = os.path.join(tc.data_dir, f"{name}.csv")
        write_pairs(splits[name], path)
        n_src = len({src for src, _ in splits[name]})
        print(f"  {name:<5} {len(splits[name]):>5,} pairs  "
              f"({n_src:,} source sentences)  -> {path}")

    # Train on the training split only -- letting the tokenizer see val/test
    # text would leak information about the evaluation data.
    print(f"\nTraining tokenizer (vocab_size={mc.vocab_size})...")
    texts = [text for pair in splits["train"] for text in pair]
    tokenizer = train_tokenizer(texts, TOKENIZER_PATH, mc.vocab_size)

    print(f"  vocabulary: {tokenizer.get_vocab_size():,} tokens")
    print(f"  special ids: {special_ids(tokenizer)}")
    print(f"  saved to {TOKENIZER_PATH}")

    sample = splits["train"][0]
    print(f"\nSample encoding:")
    print(f"  EN  {sample[0]}")
    print(f"      {tokenizer.encode(sample[0]).ids}")
    print(f"  HI  {sample[1]}")
    print(f"      {tokenizer.encode(sample[1]).ids}")


if __name__ == "__main__":
    prepare()
