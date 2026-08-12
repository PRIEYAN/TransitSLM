"""Shared byte-level BPE tokenizer covering both English and Hindi.

One vocabulary serves both languages. The scripts barely overlap, so the
merges naturally partition into Latin and Devanagari sub-vocabularies while
punctuation and digits stay shared -- and a single embedding table can then
be tied across the encoder, the decoder and the output projection.
"""

import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


SPECIAL_TOKENS = [
    "<pad>",   # 0
    "<unk>",   # 1
    "<bos>",   # 2
    "<eos>",   # 3
]

TOKENIZER_DIR = os.path.join("data", "tokenizer")
TOKENIZER_PATH = os.path.join(TOKENIZER_DIR, "tokenizer.json")


def train_tokenizer(texts, save_path=TOKENIZER_PATH, vocab_size=4000):
    """Train a byte-level BPE tokenizer and save it to disk."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    tokenizer.train_from_iterator(texts, trainer)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    tokenizer.save(save_path)

    return tokenizer


def load_tokenizer(path=TOKENIZER_PATH):
    """Load a trained tokenizer from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tokenizer not found: {path}\n"
            "Run 'python main.py prepare' first."
        )
    return Tokenizer.from_file(path)


def special_ids(tokenizer):
    """Return the {name: id} mapping for the special tokens."""
    return {
        token.strip("<>"): tokenizer.token_to_id(token)
        for token in SPECIAL_TOKENS
    }
