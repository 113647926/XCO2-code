from tempfile import TemporaryDirectory

import numpy as np
import torch

from xco2.data.store import GridStore
from xco2.prediction.raster import write_month
from xco2.prediction.tiling import WeightedMosaic, tile_coordinates
from xco2.training.checkpoint import load_checkpoint
from xco2.utils.calendar import month_range
from xco2.utils.config import project_path
from xco2.utils.runtime import configure_runtime


@torch.inference_mode()
def predict(config, checkpoint, start=None, end=None):
    device = configure_runtime(config)
    model, normalizer, state = load_checkpoint(checkpoint, device)
    model.eval()
    settings = config["prediction"]
    store = GridStore(project_path(config["data"]["root"]), state["config"]["data"]["window"])
    months = month_range(start or config["data"]["start_month"], end or config["data"]["end_month"])
    coordinates = tile_coordinates(store.height, store.width, settings["patch_size"], settings["stride"])
    coordinates = [region for region in coordinates if store.land_mask[
        region[0]:region[0] + region[2], region[1]:region[1] + region[2]].any()]
    output = project_path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    batch_size = settings["batch_size"]
    for index, month in enumerate(months, 1):
        with TemporaryDirectory(prefix="tiles_", dir=output) as work:
            mosaic = WeightedMosaic(work, (store.height, store.width), settings["patch_size"])
            try:
                for offset in range(0, len(coordinates), batch_size):
                    regions = coordinates[offset:offset + batch_size]
                    inputs = [normalizer.inputs(*store.inputs(month, region)) for region in regions]
                    dynamic = torch.from_numpy(np.stack([item[0] for item in inputs])).to(device)
                    spatial = torch.from_numpy(np.stack([item[1] for item in inputs])).to(device)
                    values = normalizer.inverse_target(model(dynamic, spatial).cpu().numpy()[:, 0])
                    for field, region in zip(values, regions):
                        mosaic.add(field, region)
                path = output / f"CHN_1kmXCO2_{month.replace('-', '')}.tif"
                write_month(path, mosaic, store, month)
            finally:
                mosaic.close()
        print(f"month={month} completed={index}/{len(months)} output={path.name}", flush=True)
    return output
