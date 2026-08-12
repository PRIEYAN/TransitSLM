"""Model and training configuration."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Encoder-decoder transformer hyperparameters.

    Sized for a ~130k-pair corpus. max_seq_len covers the 95th percentile of
    target sentences; the rest are truncated, which is cheaper than paying
    quadratic attention cost for a long tail of outliers.
    """

    vocab_size: int = 16000       # shared English + Hindi BPE vocabulary
    max_seq_len: int = 160
    d_model: int = 512
    n_heads: int = 8
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    ffn_hidden: int = 2048
    dropout: float = 0.1

    # Special tokens (ids fixed by the tokenizer's special-token order)
    pad_id: int = 0               # <pad>
    unk_id: int = 1               # <unk>
    bos_id: int = 2               # <bos>
    eos_id: int = 3               # <eos>


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    batch_size: int = 24          # sized to fit 4 GB of VRAM with AMP
    learning_rate: float = 5e-4
    min_lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 2000
    max_steps: int = 40000
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 1000
    save_interval: int = 5000
    device: str = "auto"
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "checkpoints"
