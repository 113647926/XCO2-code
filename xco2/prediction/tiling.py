from pathlib import Path

import numpy as np


def tile_starts(length, size, stride):
    if size < 1 or not 1 <= stride <= size:
        raise ValueError("Require 1 <= stride <= patch size")
    starts = list(range(0, max(1, length - size + 1), stride))
    last = max(0, length - size)
    if starts[-1] != last:
        starts.append(last)
    return starts


def tile_coordinates(height, width, size, stride):
    return [(top, left, size) for top in tile_starts(height, size, stride) for left in tile_starts(width, size, stride)]


class WeightedMosaic:
    def __init__(self, directory, shape, patch_size):
        self.total = np.memmap(Path(directory) / "total.dat", mode="w+", dtype="float32", shape=shape)
        self.weight = np.memmap(Path(directory) / "weight.dat", mode="w+", dtype="float32", shape=shape)
        self.total[:] = 0
        self.weight[:] = 0
        window = np.maximum(np.hanning(patch_size), 0.05).astype(np.float32)
        self.window = np.outer(window, window)
        self.shape = shape

    def add(self, values, region):
        top, left, size = region
        height, width = min(size, self.shape[0] - top), min(size, self.shape[1] - left)
        area = np.s_[top:top + height, left:left + width]
        weights = self.window[:height, :width]
        self.total[area] += values[:height, :width] * weights
        self.weight[area] += weights

    def rows(self, top, bottom):
        weights = self.weight[top:bottom]
        values = np.full(weights.shape, np.nan, dtype=np.float32)
        np.divide(self.total[top:bottom], weights, out=values, where=weights > 0)
        return values

    def close(self):
        self.total.flush()
        self.weight.flush()
        self.total._mmap.close()
        self.weight._mmap.close()
