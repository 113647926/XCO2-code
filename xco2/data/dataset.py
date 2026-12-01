import numpy as np
import torch
from torch.utils.data import Dataset

from xco2.prediction.tiling import tile_coordinates


class MonthlyPatchDataset(Dataset):
    def __init__(self, store, months, normalizer, patch_size):
        self.store = store
        self.months = months
        self.normalizer = normalizer
        self.patch_size = patch_size
        self.samples = []
        regions = [region for region in tile_coordinates(store.height, store.width, patch_size, patch_size)
                   if store.land_mask[region[0]:region[0] + patch_size, region[1]:region[1] + patch_size].any()]
        for month in months:
            for region in regions:
                if store.observations(month, region)[1].any():
                    self.samples.append((month, region))
        if not self.samples:
            raise ValueError("No supervised training tiles")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        month, region = self.samples[index]
        dynamic, spatial = self.normalizer.inputs(*self.store.inputs(month, region))
        target, mask = self.store.observations(month, region)
        target = self.normalizer.target(target)
        return {
            "dynamic": torch.from_numpy(np.ascontiguousarray(dynamic)),
            "spatial": torch.from_numpy(np.ascontiguousarray(spatial)),
            "target": torch.from_numpy(target[None]),
            "mask": torch.from_numpy(mask[None]),
        }
