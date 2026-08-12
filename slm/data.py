"""Load, clean and split the English-Hindi parallel corpus."""

import csv
import os
import random
from collections import defaultdict


CORPUS_PATH = os.path.join("data", "translation.csv")


def load_pairs(path=CORPUS_PATH):
    """
    Read the parallel corpus CSV into (english, hindi) pairs.

    Blank rows are dropped and exact duplicate pairs are removed, but a
    source sentence with several distinct translations keeps all of them --
    those extra references make the BLEU score fairer.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Corpus not found: {path}")

    pairs = []
    seen = set()

    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            src = (row.get("English") or "").strip()
            tgt = (row.get("Hindi") or "").strip()

            if not src or not tgt:
                continue

            if (src, tgt) in seen:
                continue

            seen.add((src, tgt))
            pairs.append((src, tgt))

    return pairs


def group_by_source(pairs):
    """Map each English sentence to all of its Hindi translations."""
    grouped = defaultdict(list)
    for src, tgt in pairs:
        grouped[src].append(tgt)
    return dict(grouped)


def split_pairs(pairs, val_frac=0.05, test_frac=0.05, seed=42):
    """
    Split into train/val/test, grouping by source sentence.

    Splitting on unique English sentences (rather than on rows) keeps every
    translation of a sentence inside a single split, so a sentence can never
    be memorised in training and then scored again at test time.
    """
    grouped = group_by_source(pairs)
    sources = sorted(grouped)

    rng = random.Random(seed)
    rng.shuffle(sources)

    n = len(sources)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)

    splits = {
        "val": sources[:n_val],
        "test": sources[n_val:n_val + n_test],
        "train": sources[n_val + n_test:],
    }

    return {
        name: [(src, tgt) for src in keys for tgt in grouped[src]]
        for name, keys in splits.items()
    }


def write_pairs(pairs, path):
    """Write (english, hindi) pairs to a CSV file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["English", "Hindi"])
        writer.writerows(pairs)
