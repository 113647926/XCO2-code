from dataclasses import asdict, dataclass

import numpy as np

from xco2.data.variables import ANNUAL_VARIABLES, BACKGROUND_CHANNELS, DYNAMIC_CHANNELS, DYNAMIC_VARIABLES
from xco2.utils.calendar import temporal_window
from xco2.data.statistics import load_statistics, save_statistics


class Moments:
    def __init__(self, channels: int):
        self.count = np.zeros(channels, dtype=np.int64)
        self.total = np.zeros(channels, dtype=np.float64)
        self.square = np.zeros(channels, dtype=np.float64)

    def update(self, values: np.ndarray, mask: np.ndarray):
        for channel, array in enumerate(values):
            self.update_channel(channel, array, mask)

    def update_channel(self, channel, array, mask):
        selected = array[np.isfinite(array) & mask].astype(np.float64)
        self.count[channel] += selected.size
        self.total[channel] += selected.sum()
        self.square[channel] += np.square(selected).sum()

    def result(self) -> tuple[list, list]:
        if (self.count == 0).any():
            raise ValueError("No finite training values for one or more channels")
        mean = self.total / self.count
        std = np.sqrt(np.maximum(self.square / self.count - mean ** 2, 1e-6))
        return mean.tolist(), std.tolist()


@dataclass
class Normalizer:
    dynamic_mean: list
    dynamic_std: list
    background_mean: list
    background_std: list
    target_mean: float
    target_std: float

    @classmethod
    def fit(cls, store, months: list[str]):
        cached = load_statistics(store.root, months, store.window)
        if cached is not None:
            return cls(**cached)
        dynamic = Moments(DYNAMIC_CHANNELS)
        background = Moments(BACKGROUND_CHANNELS)
        target = Moments(1)
        dynamic_months = sorted({value for month in months for value in temporal_window(month, store.window)})
        # Accumulate by row blocks.
        for month in dynamic_months:
            for top in range(0, store.height, 256):
                filename = month.replace("-", "") + ".npy"
                for channel, name in enumerate(DYNAMIC_VARIABLES):
                    values = store._array(store.root / name / filename)[top:top + 256]
                    dynamic.update_channel(channel, values, store.land_mask[top:top + 256])
        for year in sorted({month[:4] for month in months}):
            paths = [store.root / "dem/dem.npy"] + [store.root / name / f"{year}.npy" for name in ANNUAL_VARIABLES]
            channel = 0
            for path in paths:
                array = store._array(path)
                layers = array[None] if array.ndim == 2 else array
                for layer in layers:
                    for top in range(0, store.height, 256):
                        background.update_channel(channel, layer[top:top + 256], store.land_mask[top:top + 256])
                    channel += 1
        for month in months:
            values, mask = store.observations(month)
            target.update(values[None], mask)
        dm, ds = dynamic.result()
        bm, bs = background.result()
        tm, ts = target.result()
        normalizer = cls(dm, ds, bm, bs, tm[0], ts[0])
        save_statistics(store.root, normalizer, months, store.window)
        return normalizer

    def inputs(self, dynamic, spatial):
        dm = np.asarray(self.dynamic_mean, dtype=np.float32)
        ds = np.asarray(self.dynamic_std, dtype=np.float32)
        sm = np.asarray(self.dynamic_mean + self.background_mean, dtype=np.float32)
        ss = np.asarray(self.dynamic_std + self.background_std, dtype=np.float32)
        dynamic = (dynamic - dm[None, :, None, None]) / ds[None, :, None, None]
        spatial = (spatial - sm[:, None, None]) / ss[:, None, None]
        return np.nan_to_num(dynamic, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(spatial, nan=0.0, posinf=0.0, neginf=0.0)

    def target(self, values):
        return (values - self.target_mean) / self.target_std

    def inverse_target(self, values):
        return values * self.target_std + self.target_mean

    def state_dict(self) -> dict:
        return asdict(self)
