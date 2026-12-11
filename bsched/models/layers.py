"""Attention building blocks.

Masks are (B, n_query, n_key) booleans; True blocks the pair.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def get_attn_pad_mask(seq_q: torch.Tensor, seq_k: torch.Tensor) -> torch.Tensor:
    """(B, len_q, len_k) mask blocking pairs where the query or key row is all zero (padding)."""
    pad_q = seq_q.eq(0).all(2)
    pad_k = seq_k.eq(0).all(2)
    return pad_q.unsqueeze(2) | pad_k.unsqueeze(1)


class SingleHeadAttention(nn.Module):
    """Pointer attention: returns (probabilities, tanh-clipped logits)."""

    def __init__(self, embedding_dim):
        super().__init__()
        self.key_dim = embedding_dim
        self.norm_factor = 1 / math.sqrt(self.key_dim)
        self.tanh_clipping = 10

        self.w_query = nn.Parameter(torch.Tensor(embedding_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.Tensor(embedding_dim, self.key_dim))
        self.q_layer_norm = nn.LayerNorm(embedding_dim, eps=1e-6)
        self.kv_layer_norm = nn.LayerNorm(embedding_dim, eps=1e-6)
        self._init_parameters()

    def _init_parameters(self):
        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, h=None, mask=None):
        if h is None:
            h = q
        q_norm = self.q_layer_norm(q)
        h_norm = self.kv_layer_norm(h)
        B, target_size, dim = h_norm.size()
        n_query = q_norm.size(1)

        Q = torch.matmul(q_norm.reshape(-1, dim), self.w_query).view(B, n_query, -1)
        K = torch.matmul(h_norm.reshape(-1, dim), self.w_key).view(B, target_size, -1)

        U = self.norm_factor * torch.matmul(Q, K.transpose(1, 2))
        U = self.tanh_clipping * torch.tanh(U)

        if mask is not None:
            mask_expanded = mask.view(B, -1, target_size).expand_as(U)
            U = U.masked_fill(mask_expanded.bool(), -1e9)

        return torch.softmax(U, dim=-1), U


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, n_heads=8):
        super().__init__()
        self.n_heads = n_heads
        self.embedding_dim = embedding_dim
        self.value_dim = embedding_dim // n_heads
        self.key_dim = self.value_dim
        self.norm_factor = 1 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.Tensor(n_heads, embedding_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.Tensor(n_heads, embedding_dim, self.key_dim))
        self.w_value = nn.Parameter(
            torch.Tensor(n_heads, embedding_dim, self.value_dim)
        )
        self.w_out = nn.Parameter(torch.Tensor(n_heads, self.value_dim, embedding_dim))
        self._init_parameters()

    def _init_parameters(self):
        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, h=None, mask=None):
        if h is None:
            h = q
        B, target_size, dim = h.size()
        n_query = q.size(1)

        h_flat = h.contiguous().view(-1, dim)
        q_flat = q.contiguous().view(-1, dim)

        Q = torch.matmul(q_flat, self.w_query).view(self.n_heads, B, n_query, -1)
        K = torch.matmul(h_flat, self.w_key).view(self.n_heads, B, target_size, -1)
        V = torch.matmul(h_flat, self.w_value).view(self.n_heads, B, target_size, -1)

        U = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))
        if mask is not None:
            mask_exp = mask.view(1, B, -1, target_size).expand_as(U)
            U = U.masked_fill(mask_exp.bool(), float("-inf"))
        attention = torch.softmax(U, dim=-1)
        if mask is not None:
            attention = attention.masked_fill(mask_exp.bool(), 0)

        heads = torch.matmul(attention, V)
        out = torch.mm(
            heads.permute(1, 2, 0, 3).reshape(-1, self.n_heads * self.value_dim),
            self.w_out.view(-1, self.embedding_dim),
        ).view(B, n_query, self.embedding_dim)
        return out


class GateFFNDense(nn.Module):
    def __init__(self, model_dim, hidden_unit=512):
        super().__init__()
        self.W = nn.Linear(model_dim, hidden_unit, bias=False)
        self.V = nn.Linear(model_dim, hidden_unit, bias=False)
        self.W2 = nn.Linear(hidden_unit, model_dim, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        return self.W2(self.act(self.W(x)) * self.V(x))


class Normalization(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.normalizer = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        return self.normalizer(x.reshape(-1, x.size(-1))).reshape(*x.size())


class EncoderLayer(nn.Module):
    def __init__(self, embedding_dim, n_head):
        super().__init__()
        self.mha = MultiHeadAttention(embedding_dim, n_head)
        self.norm1 = Normalization(embedding_dim)
        self.ffn = nn.Sequential(
            Normalization(embedding_dim), GateFFNDense(embedding_dim)
        )

    def forward(self, src, mask=None):
        h = self.mha(q=self.norm1(src), mask=mask) + src
        return self.ffn(h) + h


class DecoderLayer(nn.Module):
    """Cross-attention of tgt (queries) to memory (keys/values), then a gated FFN."""

    def __init__(self, embedding_dim, n_head):
        super().__init__()
        self.mha = MultiHeadAttention(embedding_dim, n_head)
        self.norm1 = Normalization(embedding_dim)
        self.norm2 = Normalization(embedding_dim)
        self.ffn = nn.Sequential(
            Normalization(embedding_dim), GateFFNDense(embedding_dim)
        )

    def forward(self, tgt, memory, mask=None):
        h = self.mha(q=self.norm1(tgt), h=self.norm2(memory), mask=mask) + tgt
        return self.ffn(h) + h


class Encoder(nn.Module):
    def __init__(self, embedding_dim=128, n_head=8, n_layer=1):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(embedding_dim, n_head) for _ in range(n_layer)]
        )

    def forward(self, src, mask=None):
        for layer in self.layers:
            src = layer(src, mask)
        return src


class Decoder(nn.Module):
    def __init__(self, embedding_dim=128, n_head=8, n_layer=2):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(embedding_dim, n_head) for _ in range(n_layer)]
        )

    def forward(self, tgt, memory, mask=None):
        for layer in self.layers:
            tgt = layer(tgt, memory, mask)
        return tgt
