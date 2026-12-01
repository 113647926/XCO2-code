import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, convolutions=2, dropout=0.0):
        super().__init__()
        layers = []
        for index in range(convolutions):
            layers.extend([
                nn.Conv2d(in_channels if index == 0 else out_channels, out_channels, 3, padding=1),
                nn.ReLU(),
            ])
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.layers = nn.Sequential(*layers)
        self.shortcut = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, features):
        return F.relu(self.layers(features) + self.shortcut(features))


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels, 2, stride=2)
        self.block = ResidualBlock(in_channels + skip_channels, out_channels)

    def forward(self, features, skip):
        features = F.relu(self.up(features))
        if features.shape[-2:] != skip.shape[-2:]:
            features = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([skip, features], dim=1))
