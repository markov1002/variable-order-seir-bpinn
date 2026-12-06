from pathlib import Path

import numpy as np
import torch

from .io import DATA, DATASETS, digest


def observations(dataset, config, expected_hash, device):
    if dataset not in DATASETS:
        raise ValueError("Unknown observation dataset")
    path = DATA / "training" / f"{dataset}.npz"
    if digest(path) != expected_hash:
        raise ValueError(f"Observation checksum mismatch for {dataset}")
    return observation_file(path, config, device)


def observation_file(path: Path, config, device):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"time", "observed_ir"}:
            raise ValueError("Training accepts only daily time and observed I/R")
        time, values = archive["time"], archive["observed_ir"]
    days = np.arange(0, config["end"] + 1)
    if not np.array_equal(time, days) or values.shape != (len(days), 2):
        raise ValueError("Invalid daily time grid or observation dimensions")
    if not np.isfinite(values).all() or np.any(values < 0) or not np.array_equal(values[0], config["initial"][2:]):
        raise ValueError("Invalid observation values")
    y = torch.as_tensor(values, dtype=torch.float64, device=device)
    indices = torch.from_numpy(np.rint(time / config["physics_step"]).astype(np.int64)).to(device)
    scale = config["noise"] * y.abs().clamp_min(config["observation_floor"])
    return indices, y, scale


def objective(model, obs, train=True):
    config = model.config
    states, residuals = model.physics(train=train)
    indices, y, scale = obs
    fit = ((states[indices, 2:] - y) / scale).square().mean()
    physics = (residuals / (config["residual_reference"] * config["sigma_f"])).square().mean()
    beta = (model.beta_raw.diff(n=2) / config["beta_smooth_scale"]).square().mean()
    alpha = beta.new_zeros(())
    if model.kind == "M2":
        alpha = (model.alpha_raw.diff(n=2) / config["alpha_smooth_scale"]).square().mean()
    regularization = config["reg_weight"] * (beta + alpha)
    total = fit + config["physics_weight"] * physics + regularization
    return total, fit, physics, regularization, beta, alpha
