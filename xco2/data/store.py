import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from xco2.data.variables import ANNUAL_VARIABLES, DYNAMIC_VARIABLES
from xco2.utils.calendar import temporal_window


class GridStore:
    def __init__(self, root: str | Path, window: int = 7):
        self.root = Path(root)
        self.window = window
        self.metadata = json.loads((self.root / "grid/grid.json").read_text(encoding="utf-8"))
        self.land_mask = np.load(self.root / "grid/land_mask.npy").astype(bool)
        self.height, self.width = self.land_mask.shape
        self._arrays = OrderedDict()

    def _array(self, path: Path) -> np.ndarray:
        if path not in self._arrays:
            self._arrays[path] = np.load(path, mmap_mode="r")
            if len(self._arrays) > 96:
                self._arrays.popitem(last=False)
        self._arrays.move_to_end(path)
        return self._arrays[path]

    def close(self):
        self._arrays.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = OrderedDict()
        return state

    def _read(self, path: Path, region=None) -> np.ndarray:
        array = self._array(path)
        if region is None:
            return np.asarray(array, dtype=np.float32)
        top, left, size = region
        array = np.asarray(array[..., top:top + size, left:left + size], dtype=np.float32)
        bottom, right = size - array.shape[-2], size - array.shape[-1]
        padding = [(0, 0)] * (array.ndim - 2) + [(0, bottom), (0, right)]
        return np.pad(array, padding, mode="edge") if bottom or right else array

    def dynamic(self, month: str, region=None) -> np.ndarray:
        filename = month.replace("-", "") + ".npy"
        return np.stack([self._read(self.root / name / filename, region) for name in DYNAMIC_VARIABLES])

    def background(self, month: str, region=None) -> np.ndarray:
        layers = [self._read(self.root / "dem/dem.npy", region)[None]]
        for name in ANNUAL_VARIABLES:
            array = self._read(self.root / name / f"{month[:4]}.npy", region)
            layers.append(array[None] if array.ndim == 2 else array)
        return np.concatenate(layers)

    def inputs(self, month: str, region=None) -> tuple[np.ndarray, np.ndarray]:
        sequence = np.stack([self.dynamic(value, region) for value in temporal_window(month, self.window)])
        spatial = np.concatenate([sequence[self.window // 2], self.background(month, region)])
        return sequence, spatial

    def observations(self, month: str, region=None) -> tuple[np.ndarray, np.ndarray]:
        if region is None:
            land = self.land_mask
            crop = (...,)
        else:
            top, left, size = region
            crop = (slice(top, top + size), slice(left, left + size))
            land = self.land_mask[crop]
        total = np.zeros(land.shape, dtype=np.float64)
        count = np.zeros(land.shape, dtype=np.float64)
        for mission in ("oco2", "oco3"):
            directory = self.root / mission / month.replace("-", "")
            path = self.root / mission / f"{month.replace('-', '')}.npz"
            if (directory / "xco2.npy").exists():
                xco2 = self._array(directory / "xco2.npy")[crop]
                samples = self._array(directory / "count.npy")[crop]
            elif path.exists():
                with np.load(path) as values:
                    xco2, samples = values["xco2"][crop], values["count"][crop]
            else:
                continue
            valid = land & np.isfinite(xco2) & (samples > 0)
            total[valid] += xco2[valid] * samples[valid]
            count[valid] += samples[valid]
        target = np.full(land.shape, np.nan, dtype=np.float32)
        np.divide(total, count, out=target, where=count > 0)
        mask = count > 0
        if region is not None:
            padding = ((0, size - land.shape[0]), (0, size - land.shape[1]))
            target = np.pad(target, padding, constant_values=np.nan)
            mask = np.pad(mask, padding, constant_values=False)
        return target, mask
