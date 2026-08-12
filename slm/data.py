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
