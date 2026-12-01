DYNAMIC_VARIABLES = (
    "ndvi", "precipitation", "temperature", "u10", "v10", "d2m", "sp",
    "no2", "cams_xco2", "odiac",
)
ANNUAL_VARIABLES = ("nighttime_light", "population", "land_cover")
LAND_COVER_CLASSES = (
    "cropland", "forest", "shrubland", "grassland", "water", "snow_ice",
    "bareland", "impervious", "wetland",
)
DYNAMIC_CHANNELS = len(DYNAMIC_VARIABLES)
BACKGROUND_CHANNELS = 3 + len(LAND_COVER_CLASSES)
SPATIAL_CHANNELS = DYNAMIC_CHANNELS + BACKGROUND_CHANNELS
