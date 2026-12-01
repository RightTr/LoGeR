"""Independent UAV-patch to satellite-patch correspondence readout."""

import math

import torch
from torch import nn
import torch.nn.functional as F


class SatelliteProbabilisticMatchingHead(nn.Module):
    def __init__(self, uav_dim=1024, satellite_dim=1024, hidden_dim=256):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(uav_dim), nn.Linear(uav_dim, hidden_dim))
        self.key = nn.Sequential(nn.LayerNorm(satellite_dim),
                                 nn.Linear(satellite_dim, hidden_dim))
        self.coordinate = nn.Linear(2, hidden_dim, bias=False)
        self.coordinate_gate = nn.Parameter(torch.zeros(()))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.no_match = nn.Linear(hidden_dim, 1)

    def forward(self, uav_queries, satellite_features, satellite_coords, grid_size,
                coarse_prior_xy=None, prior_strength=0.0):
        """Return [B,Q,Hs*Ws+1] logits; last class is no-match."""
        grid_h, grid_w = grid_size
        keys = self.key(satellite_features.float())
        coordinate = self.coordinate(satellite_coords.float()).to(keys.dtype)
        keys = keys + self.coordinate_gate.to(keys.dtype) * coordinate
        query_features = self.query(uav_queries.float())
        queries = F.normalize(query_features, dim=-1)
        keys = F.normalize(keys, dim=-1)
        logits = queries @ keys.transpose(-1, -2) * self.logit_scale.exp()
        if coarse_prior_xy is not None and prior_strength:
            distance = torch.cdist(coarse_prior_xy.float(), satellite_coords.float())
            logits = logits - prior_strength * distance.square()
        logits = torch.cat((logits, self.no_match(query_features)), dim=-1)
        probability = logits.float().softmax(-1)
        return {"logits": logits,
                "probabilities": probability[..., :-1].reshape(
                    *logits.shape[:2], grid_h, grid_w),
                "no_match_probability": probability[..., -1]}


def sample_uav_patch_queries(d10_features, max_queries=128):
    """Uniformly select D10 patches without GT; return [B,Q,C] and flat patch indices."""
    batch, frames, height, width, channels = d10_features.shape
    flattened = d10_features.reshape(batch, frames * height * width, channels)
    indices = torch.linspace(0, flattened.shape[1] - 1,
                             min(max_queries, flattened.shape[1]),
                             device=d10_features.device).long()
    return flattened.index_select(1, indices), indices
