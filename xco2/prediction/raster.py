import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window


NODATA = -9999.0


def write_month(path, mosaic, store, month):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.tif")
    with rasterio.open(
        temporary, "w", driver="GTiff", width=store.width, height=store.height,
        count=1, dtype="float32", crs=store.metadata["crs"],
        transform=Affine(*store.metadata["transform"]), nodata=NODATA,
        compress="deflate", predictor=3, tiled=True, BIGTIFF="IF_SAFER",
    ) as destination:
        destination.set_band_description(1, "XCO2")
        destination.update_tags(month=month, units="ppm")
        destination.update_tags(1, units="ppm")
        for top in range(0, store.height, 256):
            bottom = min(store.height, top + 256)
            values = mosaic.rows(top, bottom)
            valid = store.land_mask[top:bottom]
            if not np.isfinite(values[valid]).all():
                raise FloatingPointError("Non-finite prediction over land")
            values[~valid] = NODATA
            destination.write(values, 1, window=Window(0, top, store.width, bottom - top))
    temporary.replace(path)
