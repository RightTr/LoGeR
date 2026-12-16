"""Satellite adapters over frozen, shared LoGeR decoder blocks.

The UAV decoder always calls its original blocks directly. This module is only
called on the satellite state and receives the relevant frozen blocks as
arguments, so no LoGeR parameter is copied, registered twice, or modified.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRAProjection(nn.Module):
    """A zero-initialised low-rank increment for a frozen linear projection."""

    def __init__(self, in_features: int, out_features: int, rank: int = 32, alpha: float = 32.):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
        self.scaling = float(alpha) / rank
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x)) * self.scaling


class SatelliteCrossBlock(nn.Module):
    """One read-only satellite adapter for a frozen Frame + Global block pair.

    The frame block supplies satellite self-attention and MLP. The following
    global block supplies satellite-query/UAV-key-value attention and MLP.
    Only the two Satellite-only QKV LoRA projections below are trainable.
    """

    dim = 1024
    heads = 16

    def __init__(self, lora_rank: int = 32, lora_alpha: float = 32.):
        super().__init__()
        self.dim = 1024
        self.heads = 16
        self.head_dim = self.dim // self.heads
        # Frame and cross attention each receive their own full QKV LoRA.
        # The Global LoRA is evaluated only by Satellite Cross; the native UAV
        # Global self-attention still calls the frozen base block unchanged.
        self.frame_qkv_lora = LoRAProjection(self.dim, 3 * self.dim, lora_rank, lora_alpha)
        self.global_qkv_lora = LoRAProjection(self.dim, 3 * self.dim, lora_rank, lora_alpha)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, count, _ = x.shape
        return x.reshape(batch, count, self.heads, self.head_dim).transpose(1, 2)

    @staticmethod
    def _project(attention, tokens: torch.Tensor) -> torch.Tensor:
        return attention.proj_drop(attention.proj(tokens))

    @staticmethod
    def _normalise_qk(attention, q: torch.Tensor, k: torch.Tensor, value: torch.Tensor):
        return attention.q_norm(q).to(value.dtype), attention.k_norm(k).to(value.dtype)

    def _self_attention(self, tokens: torch.Tensor, positions: torch.Tensor, block) -> torch.Tensor:
        """Frozen frame attention plus its satellite-only QKV LoRA increment."""
        normed = block.norm1(tokens)
        qkv = block.attn.qkv(normed) + self.frame_qkv_lora(normed)
        q, k, value = qkv.chunk(3, dim=-1)
        q, k, value = self._split_heads(q), self._split_heads(k), self._split_heads(value)
        q, k = self._normalise_qk(block.attn, q, k, value)
        # Satellite has its own native /14 patch lattice. The frame RoPE is
        # shared with LoGeR, but evaluated at these satellite coordinates.
        if block.attn.rope is not None:
            q, k = block.attn.rope(q, positions), block.attn.rope(k, positions)
        update = F.scaled_dot_product_attention(q, k, value, dropout_p=0.)
        update = self._project(block.attn, update.transpose(1, 2).reshape_as(tokens))
        return self._mlp(tokens + block.ls1(update), block)

    def _cross_attention(self, satellite: torch.Tensor, uav: torch.Tensor, block) -> torch.Tensor:
        """Satellite Q reads Satellite-Cross-adapted Global K/V from UAV."""
        satellite_normed = block.norm1(satellite)
        satellite_qkv = block.attn.qkv(satellite_normed) + self.global_qkv_lora(satellite_normed)
        q = satellite_qkv[..., :self.dim]
        # This LoRA is local to Satellite Cross. UAV Global self-attention
        # never calls it, so its original K/V behaviour is preserved.
        uav_normed = block.norm1(uav)
        uav_qkv = block.attn.qkv(uav_normed) + self.global_qkv_lora(uav_normed)
        k, value = uav_qkv[..., self.dim:2 * self.dim], uav_qkv[..., 2 * self.dim:]
        q, k, value = self._split_heads(q), self._split_heads(k), self._split_heads(value)
        q, k = self._normalise_qk(block.attn, q, k, value)
        update = F.scaled_dot_product_attention(q, k, value, dropout_p=0.)
        update = self._project(block.attn, update.transpose(1, 2).reshape_as(satellite))
        return satellite + block.ls1(update)

    @staticmethod
    def _mlp(tokens: torch.Tensor, block) -> torch.Tensor:
        return tokens + block.ls2(block.mlp(block.norm2(tokens)))

    def forward(self, satellite_tokens: torch.Tensor, satellite_positions: torch.Tensor,
                uav_tokens: torch.Tensor, frame_block, global_block):
        satellite_tokens = self._self_attention(satellite_tokens, satellite_positions, frame_block)
        before_cross = satellite_tokens
        satellite_tokens = self._cross_attention(satellite_tokens, uav_tokens, global_block)
        satellite_tokens = self._mlp(satellite_tokens, global_block)
        ratio = (satellite_tokens - before_cross).detach().float().norm()
        ratio = ratio / before_cross.detach().float().norm().clamp_min(1e-8)
        return satellite_tokens, ratio
