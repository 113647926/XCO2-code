import random

import numpy as np
import torch


def configure_runtime(config: dict) -> torch.device:
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config.get("num_threads", 4))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = config.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)
