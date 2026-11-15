"""Satellite-Guided Scale Attention for one LoGeR global block."""

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


class SGSA(nn.Module):
    """Run one global block with a Scale Token alongside UAV and Region tokens."""

    @staticmethod
    def _run(block, tokens: Tensor, positions: Tensor, use_checkpoint: bool) -> Tensor:
        if use_checkpoint:
            return checkpoint(lambda x: block(x, xpos=positions), tokens, use_reentrant=False)
        return block(tokens, xpos=positions)

    @staticmethod
    def _scale_query(block, tokens: Tensor, positions: Tensor) -> Tensor:
        batch, token_count, dim = tokens.shape
        attention = block.attn
        qkv = attention.qkv(block.norm1(tokens)).reshape(
            batch, token_count, 3, attention.num_heads, dim // attention.num_heads
        ).transpose(1, 3)
        query, key, value = qkv.unbind(dim=2)
        query = attention.q_norm(query).to(value.dtype)
        key = attention.k_norm(key).to(value.dtype)
        query, key = attention.rope(query, positions), attention.rope(key, positions)
        attended = torch.nn.functional.scaled_dot_product_attention(
            query[:, :, -1:, :] * attention.scale,
            key,
            value,
            dropout_p=attention.attn_drop.p if block.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, 1, dim)
        attended = attention.proj_drop(attention.proj(attended))
        scale = tokens[:, -1:] + block.ls1(attended)
        return scale + block.ls2(block.mlp(block.norm2(scale)))

    def forward(self, block, uav: Tensor, regions: Tensor, scale: Tensor | None,
                uav_positions: Tensor, region_positions: Tensor,
                scale_feedback: bool = False, checkpoint_blocks: bool = False):
        base_uav = self._run(block, uav, uav_positions, checkpoint_blocks)
        positions = torch.cat((uav_positions, region_positions), dim=1)
        tokens = torch.cat((uav, regions), dim=1)
        if scale is None:
            output = self._run(block, tokens, positions, checkpoint_blocks)
            return base_uav, output[:, :uav.shape[1]], output[:, uav.shape[1]:], None

        scale_positions = scale.new_zeros(scale.shape[0], 1, 2, dtype=uav_positions.dtype)
        positions = torch.cat((positions, scale_positions), dim=1)
        tokens = torch.cat((tokens, scale), dim=1)

        if scale_feedback:
            output = self._run(block, tokens, positions, checkpoint_blocks)
            return (base_uav, output[:, :uav.shape[1]],
                    output[:, uav.shape[1]:uav.shape[1] + regions.shape[1]],
                    output[:, -1:])

        core = self._run(block, tokens[:, :-1], positions[:, :-1], checkpoint_blocks)
        scale_output = self._scale_query(block, tokens, positions)
        return base_uav, core[:, :uav.shape[1]], core[:, uav.shape[1]:], scale_output
