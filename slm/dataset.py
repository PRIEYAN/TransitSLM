"""Dataset and batching for English-Hindi sentence pairs."""

import csv

import torch
from torch.utils.data import DataLoader, Dataset

from .tokenizer import load_tokenizer


class TranslationDataset(Dataset):
    """
    A split of the parallel corpus, tokenized and ready for teacher forcing.

    Each item is a triple:
        src      English ids + <eos>            (fed to the encoder)
        tgt_in   <bos> + Hindi ids              (fed to the decoder)
        tgt_out  Hindi ids + <eos>              (what the decoder predicts)

    tgt_in and tgt_out are the same sequence shifted by one, so at every
    position the decoder sees only tokens that precede its target.
    """

    def __init__(
        self,
        path: str,
        tokenizer_path: str = None,
        max_len: int = 64,
        bos_id: int = 2,
        eos_id: int = 3,
    ):
        self.tokenizer = (
            load_tokenizer(tokenizer_path) if tokenizer_path
            else load_tokenizer()
        )
        self.max_len = max_len
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pairs = []
        self.samples = []

        with open(path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                src_text = (row.get("English") or "").strip()
                tgt_text = (row.get("Hindi") or "").strip()

                if not src_text or not tgt_text:
                    continue

                # Leave room for <bos>/<eos> when truncating
                src_ids = self.tokenizer.encode(src_text).ids[:max_len - 1]
                tgt_ids = self.tokenizer.encode(tgt_text).ids[:max_len - 2]

                self.pairs.append((src_text, tgt_text))
                self.samples.append(
                    (
                        src_ids + [eos_id],
                        [bos_id] + tgt_ids,
                        tgt_ids + [eos_id],
                    )
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        src, tgt_in, tgt_out = self.samples[idx]
        return (
            torch.tensor(src, dtype=torch.long),
            torch.tensor(tgt_in, dtype=torch.long),
            torch.tensor(tgt_out, dtype=torch.long),
        )


def collate_fn(batch, pad_id=0):
    """Pad source and target sequences to the longest in the batch."""
    srcs, tgt_ins, tgt_outs = zip(*batch)

    def pad(seqs):
        longest = max(len(s) for s in seqs)
        out = torch.full((len(seqs), longest), pad_id, dtype=torch.long)
        for i, seq in enumerate(seqs):
            out[i, : len(seq)] = seq
        return out

    return pad(srcs), pad(tgt_ins), pad(tgt_outs)


def get_dataloader(
    path: str,
    tokenizer_path: str = None,
    max_len: int = 64,
    batch_size: int = 32,
    shuffle: bool = True,
    pad_id: int = 0,
):
    """Create a DataLoader over one split of the corpus."""
    dataset = TranslationDataset(path, tokenizer_path, max_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_fn(b, pad_id),
        num_workers=0,
    )
