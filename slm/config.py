"""Model and training configuration."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Encoder-decoder transformer hyperparameters.

    Deliberately small: the corpus is ~2k sentence pairs, so a big model
    memorises instead of learning.
    """

    vocab_size: int = 4000        # shared English + Hindi BPE vocabulary
    max_seq_len: int = 64
    d_model: int = 256
    n_heads: int = 4
    n_encoder_layers: int = 3
    n_decoder_layers: int = 3
    ffn_hidden: int = 1024
    dropout: float = 0.2

    # Special tokens (ids fixed by the tokenizer's special-token order)
    pad_id: int = 0               # <pad>
    unk_id: int = 1               # <unk>
    bos_id: int = 2               # <bos>
    eos_id: int = 3               # <eos>


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    batch_size: int = 32
    learning_rate: float = 5e-4
    min_lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 200
    max_steps: int = 3000
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 200
    save_interval: int = 500
    device: str = "auto"
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "checkpoints"
