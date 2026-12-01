import torch
from torch import nn

from xco2.models.fusion.se import SqueezeExcitation


class FeatureFusion(nn.Module):
    def __init__(self, temporal_channels, spatial_channels, projection_channels=32, reduction=16):
        super().__init__()
        self.temporal_projection = nn.Conv2d(temporal_channels, projection_channels, 1)
        self.spatial_projection = nn.Conv2d(spatial_channels, projection_channels, 1)
        self.channel_attention = SqueezeExcitation(2 * projection_channels, reduction)

    def forward(self, temporal, spatial):
        features = torch.cat([self.temporal_projection(temporal), self.spatial_projection(spatial)], dim=1)
        return self.channel_attention(features)
