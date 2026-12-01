import csv
import json
import time

import torch
from torch.utils.data import DataLoader

from xco2.data.dataset import MonthlyPatchDataset
from xco2.data.normalization import Normalizer
from xco2.data.store import GridStore
from xco2.models.network import XCO2Model
from xco2.training.checkpoint import load_checkpoint, save_checkpoint
from xco2.training.loss import MaskedMSELoss
from xco2.utils.calendar import month_range
from xco2.utils.config import project_path
from xco2.utils.runtime import configure_runtime


def train(config, resume=None):
    device = configure_runtime(config)
    settings = config["training"]
    started = time.monotonic()
    store = GridStore(project_path(config["data"]["root"]), config["data"]["window"])
    months = month_range(config["data"]["start_month"], config["data"]["end_month"])
    state = None
    if resume:
        model, normalizer, state = load_checkpoint(resume, device)
        config["model"] = state["config"]["model"]
        if config["data"] != state["config"]["data"]:
            raise ValueError("Resume requires the original data configuration")
    else:
        model = XCO2Model(config["model"]).float().to(device)
        normalizer = Normalizer.fit(store, months)
    print("building_training_index", flush=True)
    dataset = MonthlyPatchDataset(store, months, normalizer, settings["patch_size"])
    store.close()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    first_epoch = 1
    if state:
        optimizer.load_state_dict(state["optimizer"])
        first_epoch = state["epoch"] + 1
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    output = project_path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "history.csv"
    criterion = MaskedMSELoss()
    status = {}
    print(f"device={device} parameters={sum(p.numel() for p in model.parameters()):,} samples={len(dataset)}", flush=True)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "sample_index.json").write_text(json.dumps(dataset.samples), encoding="utf-8")
    if first_epoch > settings["epochs"]:
        raise ValueError("Set epochs above the checkpoint epoch to resume training")
    history_exists = history_path.exists() and resume is not None
    with history_path.open("a" if history_exists else "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if not history_exists:
            writer.writerow(["epoch", "masked_mse", "masked_mse_ppm2", "observations", "steps"])
        for epoch in range(first_epoch, settings["epochs"] + 1):
            model.train()
            total_loss, observations, steps = 0.0, 0, 0
            progress = state.get("progress") if state and epoch == first_epoch else None
            offset = 0
            if progress:
                offset = progress["next_sample"]
                total_loss, observations, steps = progress["total_loss"], progress["observations"], progress["steps"]
            order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(config["seed"] + epoch)).tolist()
            loader = DataLoader(dataset, batch_size=settings["batch_size"], sampler=order[offset:],
                                num_workers=2, pin_memory=device.type == "cuda",
                                generator=torch.Generator().manual_seed(config["seed"] + epoch))
            for batch in loader:
                offset += batch["dynamic"].shape[0]
                batch = {key: value.to(device, non_blocking=device.type == "cuda") for key, value in batch.items()}
                count = int((batch["mask"] & torch.isfinite(batch["target"])).sum().item())
                if count == 0:
                    continue
                optimizer.zero_grad(set_to_none=True)
                prediction = model(batch["dynamic"], batch["spatial"])
                loss = criterion(prediction, batch["target"], batch["mask"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                total_loss += loss.item() * count
                observations += count
                steps += 1
                if steps % settings.get("log_interval", 50) == 0 or steps == 1:
                    elapsed = time.monotonic() - started
                    status = {"phase": "training", "epoch": epoch, "epochs": settings["epochs"],
                              "steps": steps, "samples_consumed": offset, "samples_per_epoch": len(dataset),
                              "masked_mse": total_loss / observations, "observations": observations,
                              "elapsed_seconds": elapsed, "device": str(device),
                              "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0}
                    temporary = output / "status.tmp"
                    temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    temporary.replace(output / "status.json")
                    print(f"epoch={epoch} step={steps} samples={offset}/{len(dataset)} masked_mse={status['masked_mse']:.6f} elapsed={elapsed:.1f}s", flush=True)
                interval = settings.get("checkpoint_interval", 0)
                if interval and steps % interval == 0:
                    progress = {"epoch": epoch, "next_sample": offset, "total_loss": total_loss,
                                "observations": observations, "steps": steps}
                    save_checkpoint(output / "last.pt", model, optimizer, normalizer, config, epoch - 1, total_loss / observations, progress)
                limit = settings.get("max_steps_per_epoch")
                if limit is not None and steps >= limit:
                    break
            if not observations:
                raise ValueError("No observed pixels were available in the training patches")
            average = total_loss / observations
            writer.writerow([epoch, average, average * normalizer.target_std ** 2, observations, steps])
            handle.flush()
            save_checkpoint(output / "last.pt", model, optimizer, normalizer, config, epoch, average)
            print(f"epoch={epoch}/{settings['epochs']} masked_mse={average:.6f} observations={observations} steps={steps}", flush=True)
    status.update(phase="complete", epoch=settings["epochs"], masked_mse=average,
                  samples_consumed=offset, steps=steps, observations=observations,
                  elapsed_seconds=time.monotonic() - started)
    (output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    store.close()
    return output / "last.pt"
