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
