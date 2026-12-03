import torch
from torch import nn
from torch.nn import functional as F


class DilatedGrid(nn.Module):
    def __init__(self, input_dim, channels, rates=(1, 2, 3), dropout=.5, enabled=True, sequential=True):
        super().__init__()
        self.project = nn.Linear(input_dim, channels)
        self.channel_dropout = nn.Dropout2d(dropout)
        self.layers = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=r, dilation=r, groups=channels)
                                    for r in rates) if enabled else nn.ModuleList()
        self.enabled, self.sequential, self.branches = enabled, sequential, len(rates)
        self.output_dim = channels * len(rates)

    def forward(self, pairs, mask):
        # Linear projection equals a pointwise 1x1 convolution without spatial mixing.
        dropped = self.channel_dropout(pairs.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        base = F.gelu(self.project(dropped)).permute(0, 3, 1, 2)
        spatial_mask = mask[:, None]
        base = base.masked_fill(~spatial_mask, 0)
        if not self.enabled:
            return torch.cat([base] * self.branches, dim=1).permute(0, 2, 3, 1)
        state, outputs = base, []
        for convolution in self.layers:
            state = F.gelu(convolution(state if self.sequential else base)).masked_fill(~spatial_mask, 0)
            outputs.append(state)
        return torch.cat(outputs, dim=1).permute(0, 2, 3, 1)
