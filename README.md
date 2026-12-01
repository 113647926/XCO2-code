# XCO2-code

## Project Structure & Modules

- `xco2/models/network.py`: Defines `XCO2Model` for monthly XCO2 reconstruction using Bi-LSTM, temporal attention, SE feature fusion and a residual U-Net.

- `xco2/models/temporal/`: Extracts per-pixel temporal features with a bidirectional LSTM and temporal attention.

- `xco2/models/fusion/`: Projects temporal and spatial features and combines them through SE channel attention.

- `xco2/models/spatial/`: Implements the residual U-Net for spatial modeling and XCO2 regression.

- `xco2/training/`: Trains the model with masked MSE, records training loss and saves checkpoints; call `train(config, resume=None)` in `trainer.py`.

- `xco2/prediction/`: Runs tiled inference, blends overlapping predictions and writes monthly GeoTIFF outputs in ppm; call `predict(config, checkpoint, start=None, end=None)` in `predictor.py`.

- `xco2/data/`: Reads aligned NPY/NPZ grids, builds temporal windows and training patches, fits normalization statistics and merges OCO-2/OCO-3 observations by observation count.

- `xco2/utils/`: Calendar, configuration, path and runtime utilities.

- `requirements.txt`: Python dependencies; requires Python 3.10 or later.
