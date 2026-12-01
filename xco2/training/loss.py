import torch
from torch import nn


class MaskedMSELoss(nn.Module):
    def forward(self, prediction, target, mask):
        valid = mask.bool() & torch.isfinite(target)
        if not valid.any():
            return prediction.reshape(-1)[:0].sum()
        return (prediction[valid] - target[valid]).square().mean()
