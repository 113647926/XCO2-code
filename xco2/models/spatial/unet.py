from torch import nn

from xco2.models.spatial.blocks import ResidualBlock, UpBlock


class ResidualUNet(nn.Module):
    def __init__(self, input_channels=64, channels=(64, 128, 256, 512), dropout=0.1):
        super().__init__()
        self.encoders = nn.ModuleList()
        previous = input_channels
        for current in channels[:-1]:
            self.encoders.append(ResidualBlock(previous, current, convolutions=3, dropout=dropout))
            previous = current
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResidualBlock(channels[-2], channels[-1])
        self.decoders = nn.ModuleList([
            UpBlock(channels[index + 1], channels[index], channels[index])
            for index in reversed(range(len(channels) - 1))
        ])
        self.output = nn.Conv2d(channels[0], 1, 1)

    def forward(self, features):
        skips = []
        for encoder in self.encoders:
            features = encoder(features)
            skips.append(features)
            features = self.pool(features)
        features = self.bottleneck(features)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            features = decoder(features, skip)
        return self.output(features)
