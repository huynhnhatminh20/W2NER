import torch
from torch import nn
from src.data.grid import distance_ids, region_ids


class ConditionalPairs(nn.Module):
    """V[i,j] normalizes h[j], with affine parameters conditioned on h[i]."""
    def __init__(self, dim, epsilon=1e-12):
        super().__init__()
        self.affine = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)
        with torch.no_grad():
            self.affine.bias[:dim].fill_(1)
        self.epsilon = epsilon

    def forward(self, words):
        # FP32 moments avoid half-precision cancellation in mixed precision.
        centered = words.float() - words.float().mean(-1, keepdim=True)
        normalized = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.epsilon)
        gamma, beta = self.affine(words).chunk(2, dim=-1)
        return gamma[:, :, None] * normalized.to(words.dtype)[:, None, :] + beta[:, :, None]


class PairRepresentation(nn.Module):
    def __init__(self, dim, distance_dim=20, region_dim=20):
        super().__init__()
        self.condition = ConditionalPairs(dim)
        self.distance = nn.Embedding(20, distance_dim, padding_idx=0) if distance_dim else None
        self.region = nn.Embedding(3, region_dim, padding_idx=0) if region_dim else None
        self.output_dim = dim + distance_dim + region_dim

    def forward(self, words, mask):
        parts = [self.condition(words)]
        if self.distance is not None:
            indices = distance_ids(words.shape[1], words.device).expand(words.shape[0], -1, -1)
            parts.append(self.distance(indices.masked_fill(~mask, 0)))
        if self.region is not None:
            parts.append(self.region(region_ids(mask)))
        return torch.cat(parts, dim=-1).masked_fill(~mask.unsqueeze(-1), 0)
