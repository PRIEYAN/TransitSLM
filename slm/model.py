"""
Encoder-decoder transformer for English to Hindi translation.

The encoder reads the whole English sentence at once; the decoder generates
Hindi one token at a time, attending both to what it has produced so far
(causal self-attention) and to the encoder output (cross-attention).

Vanilla "Attention Is All You Need" layout with pre-norm residuals, which
trains more stably on a corpus this small.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class MultiHeadAttention(nn.Module):
    """
    Multi-head scaled dot-product attention.

    Used in all three places: encoder self-attention, decoder causal
    self-attention, and decoder cross-attention. Queries come from one
    sequence and keys/values from another -- when they are the same tensor
    it is self-attention, when the keys/values are the encoder output it is
    cross-attention.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads

        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def _split_heads(self, x):
        """[B, T, C] -> [B, n_heads, T, head_dim]"""
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key_value, mask=None):
        B, T_q, C = query.shape

        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key_value))
        v = self._split_heads(self.v_proj(key_value))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = self.dropout(F.softmax(scores, dim=-1))

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T_q, C)
        return self.out(out)


class FeedForward(nn.Module):
    """Position-wise feed-forward network: up-project -> ReLU -> down."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.up = nn.Linear(config.d_model, config.ffn_hidden)
        self.down = nn.Linear(config.ffn_hidden, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.down(F.relu(self.up(x))))


class PositionalEncoding(nn.Module):
    """
    Fixed sinusoidal position signal added to the token embeddings.

    Sinusoids rather than learned positions: with ~1.8k training sentences
    there is not enough data to learn a position table, and the fixed
    encoding extrapolates to sentences longer than any seen in training.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()

        pe = torch.zeros(config.max_seq_len, config.d_model)
        position = torch.arange(config.max_seq_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, config.d_model, 2).float()
            * (-math.log(10000.0) / config.d_model)
        )

        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)

        # Buffer, not a parameter: saved with the model but never trained
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


def padding_mask(seq, pad_id=0):
    """
    Mark real tokens so attention ignores padding.

    Returns [B, 1, 1, T], broadcast across heads and query positions.
    """
    return (seq != pad_id).unsqueeze(1).unsqueeze(2)


def causal_mask(size, device=None):
    """Lower-triangular [1, 1, T, T] mask hiding future positions."""
    return torch.tril(
        torch.ones(size, size, dtype=torch.bool, device=device)
    ).unsqueeze(0).unsqueeze(0)


def decoder_mask(tgt, pad_id=0):
    """Combine padding and causal masking for decoder self-attention."""
    return padding_mask(tgt, pad_id) & causal_mask(tgt.size(1), tgt.device)


class EncoderLayer(nn.Module):
    """Self-attention + feed-forward, pre-norm residual connections."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, mask=None):
        h = self.norm1(x)
        x = x + self.dropout(self.attn(h, h, mask))
        x = x + self.ffn(self.norm2(x))
        return x


class Encoder(nn.Module):
    """Stack of encoder layers producing the source representation."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(config) for _ in range(config.n_encoder_layers)]
        )
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    """
    Causal self-attention -> cross-attention -> feed-forward.

    The cross-attention block is what makes this a translation model: its
    queries come from the Hindi side, its keys and values from the encoded
    English sentence, so every generated token can look at the whole source.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.self_attn = MultiHeadAttention(config)

        self.norm2 = nn.LayerNorm(config.d_model)
        self.cross_attn = MultiHeadAttention(config)

        self.norm3 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, memory, tgt_mask=None, src_mask=None):
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, tgt_mask))

        h = self.norm2(x)
        x = x + self.dropout(self.cross_attn(h, memory, src_mask))

        x = x + self.ffn(self.norm3(x))
        return x


class Decoder(nn.Module):
    """Stack of decoder layers conditioned on the encoder output."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(config) for _ in range(config.n_decoder_layers)]
        )
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x, memory, tgt_mask=None, src_mask=None):
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, src_mask)
        return self.norm(x)


class Seq2SeqTransformer(nn.Module):
    """
    The full translation model.

    A single embedding table is shared by the encoder, the decoder and the
    output projection. The vocabulary already covers both languages, and
    tying the three uses cuts roughly a third of the parameters -- which
    matters a lot when training data is scarce.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos = PositionalEncoding(config)
        self.drop = nn.Dropout(config.dropout)

        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight       # weight tying

        self.scale = math.sqrt(config.d_model)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def embed_tokens(self, ids):
        """Scaled token embeddings plus positional signal."""
        return self.drop(self.pos(self.embed(ids) * self.scale))

    def encode(self, src):
        """Run the encoder. Returns (memory, src_mask)."""
        src_mask = padding_mask(src, self.config.pad_id)
        memory = self.encoder(self.embed_tokens(src), src_mask)
        return memory, src_mask

    def decode(self, tgt_in, memory, src_mask):
        """Run the decoder and project to vocabulary logits."""
        tgt_mask = decoder_mask(tgt_in, self.config.pad_id)
        h = self.decoder(self.embed_tokens(tgt_in), memory, tgt_mask, src_mask)
        return self.lm_head(h)

    def forward(self, src, tgt_in):
        """
        Teacher-forced forward pass.

        Args:
            src: English token ids [B, S]
            tgt_in: Hindi input ids, <bos>-prefixed [B, T]

        Returns:
            logits: [B, T, vocab_size]
        """
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    def param_count(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def param_summary(self):
        """Human-readable parameter summary."""
        total = self.param_count()
        c = self.config
        return (
            f"Seq2Seq: {total:,} params ({total / 1e6:.1f}M) | "
            f"{c.n_encoder_layers}+{c.n_decoder_layers}L / {c.d_model}D / "
            f"{c.n_heads}H / {c.ffn_hidden}FFN / {c.vocab_size} vocab"
        )

    @torch.no_grad()
    def greedy_decode(self, src, max_new_tokens=64):
        """
        Translate a batch by always taking the most likely next token.

        Sequences that have emitted <eos> are padded from then on, and the
        loop stops early once every sentence in the batch has finished.

        Returns:
            ids: [B, T] starting with <bos>
        """
        self.eval()
        cfg = self.config
        device = src.device

        memory, src_mask = self.encode(src)

        ys = torch.full(
            (src.size(0), 1), cfg.bos_id, dtype=torch.long, device=device
        )
        finished = torch.zeros(src.size(0), dtype=torch.bool, device=device)

        steps = min(max_new_tokens, cfg.max_seq_len - 1)

        for _ in range(steps):
            logits = self.decode(ys, memory, src_mask)[:, -1, :]
            next_id = logits.argmax(dim=-1, keepdim=True)

            # Once finished, keep emitting <pad> instead of new tokens
            next_id = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_id, cfg.pad_id),
                next_id,
            )

            ys = torch.cat([ys, next_id], dim=1)
            finished |= next_id.squeeze(1) == cfg.eos_id

            if bool(finished.all()):
                break

        return ys

    @torch.no_grad()
    def beam_search(
        self,
        src,
        beam_size=4,
        max_new_tokens=64,
        length_penalty=0.6,
    ):
        """
        Translate one sentence by keeping the `beam_size` best prefixes.

        Greedy decoding commits to a token it can never take back; a beam
        carries several competing hypotheses and only picks a winner at the
        end. Scores are divided by length^length_penalty so that longer
        translations are not penalised purely for having more tokens.

        Args:
            src: source ids [1, S]

        Returns:
            ids: 1-D tensor for the best hypothesis, starting with <bos>
        """
        self.eval()
        cfg = self.config
        device = src.device

        if src.size(0) != 1:
            raise ValueError("beam_search expects a single sentence [1, S]")

        memory, src_mask = self.encode(src)
        memory = memory.expand(beam_size, -1, -1)
        src_mask = src_mask.expand(beam_size, -1, -1, -1)

        ys = torch.full(
            (beam_size, 1), cfg.bos_id, dtype=torch.long, device=device
        )

        # Only the first beam is live at step 0, otherwise all beams would
        # expand the identical <bos> prefix and return the same hypothesis.
        scores = torch.full((beam_size,), float("-inf"), device=device)
        scores[0] = 0.0

        steps = min(max_new_tokens, cfg.max_seq_len - 1)

        for _ in range(steps):
            logits = self.decode(ys, memory, src_mask)[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)

            # A finished beam may only be extended by <pad>, at no cost
            ended = (ys == cfg.eos_id).any(dim=1)
            if bool(ended.any()):
                log_probs[ended] = float("-inf")
                log_probs[ended, cfg.pad_id] = 0.0

            candidates = (scores.unsqueeze(1) + log_probs).view(-1)
            scores, flat = candidates.topk(beam_size)

            beam_idx = torch.div(flat, cfg.vocab_size, rounding_mode="floor")
            token_idx = (flat % cfg.vocab_size).unsqueeze(1)

            ys = torch.cat([ys[beam_idx], token_idx], dim=1)

            if bool((ys == cfg.eos_id).any(dim=1).all()):
                break

        lengths = (ys != cfg.pad_id).sum(dim=1).float()
        best = (scores / lengths.pow(length_penalty)).argmax()

        return ys[best]
