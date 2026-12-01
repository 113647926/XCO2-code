from pathlib import Path

import torch

from xco2.data.normalization import Normalizer
from xco2.models.network import XCO2Model


def save_checkpoint(path, model, optimizer, normalizer, config, epoch, loss, progress=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "normalizer": normalizer.state_dict(),
        "config": config,
        "epoch": epoch,
        "loss": loss,
        "progress": progress,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = XCO2Model(state["config"]["model"]).float().to(device)
    model.load_state_dict(state["model"])
    return model, Normalizer(**state["normalizer"]), state
