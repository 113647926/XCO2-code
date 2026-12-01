from torch import nn

from xco2.data.variables import DYNAMIC_CHANNELS, SPATIAL_CHANNELS
from xco2.models.fusion.alignment import FeatureFusion
from xco2.models.spatial.unet import ResidualUNet
from xco2.models.temporal.encoder import TemporalEncoder


class XCO2Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.temporal = TemporalEncoder(
            DYNAMIC_CHANNELS, config["hidden_size"], config["lstm_layers"],
            config["attention_size"], config["pixel_chunk_size"],
        )
        self.fusion = FeatureFusion(
            2 * config["hidden_size"], SPATIAL_CHANNELS,
            config["projection_channels"], config["se_reduction"],
        )
        self.spatial = ResidualUNet(
            2 * config["projection_channels"], config["unet_channels"], config["dropout"],
        )

    def forward(self, dynamic, spatial):
        return self.spatial(self.fusion(self.temporal(dynamic), spatial))
