"""Translate English sentences into Hindi with a trained checkpoint."""

import json
import os

import torch

from .config import ModelConfig
from .model import Seq2SeqTransformer
from .tokenizer import TOKENIZER_PATH, load_tokenizer


DEFAULT_CHECKPOINT = os.path.join("checkpoints", "best_model.pt")


class Translator:
    """Load a trained model and turn English sentences into Hindi."""

    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
    ):
        self.device = torch.device(device)
        self.tokenizer = load_tokenizer(tokenizer_path)

        ckpt = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )

        state_dict = (
            ckpt["model_state_dict"]
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt
            else ckpt
        )

        self.config = self._load_config(ckpt, checkpoint_path)
        self.step = ckpt.get("step") if isinstance(ckpt, dict) else None
        self.val_loss = ckpt.get("val_loss") if isinstance(ckpt, dict) else None

        self.model = Seq2SeqTransformer(self.config).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @staticmethod
    def _load_config(ckpt, checkpoint_path):
        """Recover the architecture from the checkpoint or its config.json."""
        fields = set(ModelConfig.__dataclass_fields__)

        if isinstance(ckpt, dict) and "config" in ckpt:
            raw = ckpt["config"]
        else:
            config_path = os.path.join(
                os.path.dirname(os.path.abspath(checkpoint_path)), "config.json"
            )
            if not os.path.exists(config_path):
                print("Warning: no config found, using defaults")
                return ModelConfig()
            with open(config_path) as f:
                raw = json.load(f)
            raw = raw.get("model", raw)

        return ModelConfig(**{k: v for k, v in raw.items() if k in fields})

    def encode_source(self, sentence: str):
        """Tokenize one English sentence into a [1, S] id tensor."""
        ids = self.tokenizer.encode(sentence.strip()).ids
        ids = ids[: self.config.max_seq_len - 1] + [self.config.eos_id]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def decode_output(self, ids):
        """Strip <bos>/<eos>/<pad> from generated ids and detokenize."""
        specials = {
            self.config.bos_id, self.config.eos_id, self.config.pad_id
        }
        out = []
        for token_id in ids.tolist():
            if token_id == self.config.eos_id:
                break
            if token_id not in specials:
                out.append(token_id)
        return self.tokenizer.decode(out).strip()

    def translate(self, sentence: str, beam_size: int = 4, max_new_tokens=64):
        """Translate one English sentence. beam_size=1 means greedy."""
        src = self.encode_source(sentence)

        if beam_size <= 1:
            ids = self.model.greedy_decode(src, max_new_tokens)[0]
        else:
            ids = self.model.beam_search(src, beam_size, max_new_tokens)

        return self.decode_output(ids)

    def translate_batch(self, sentences, max_new_tokens=64):
        """Greedy-translate several sentences in one padded batch."""
        encoded = [
            self.tokenizer.encode(s.strip()).ids[: self.config.max_seq_len - 1]
            + [self.config.eos_id]
            for s in sentences
        ]
        longest = max(len(ids) for ids in encoded)

        src = torch.full(
            (len(encoded), longest),
            self.config.pad_id,
            dtype=torch.long,
            device=self.device,
        )
        for i, ids in enumerate(encoded):
            src[i, : len(ids)] = torch.tensor(ids, device=self.device)

        out = self.model.greedy_decode(src, max_new_tokens)
        return [self.decode_output(row) for row in out]
