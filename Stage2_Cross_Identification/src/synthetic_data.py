import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

from .dynamics import rhs
from .io import DATA, DATASETS, RESULTS, atomic, digest, read_json, write_csv, write_json


def true_beta(t):
    return 0.12 + 0.38 * expit((35 - t) / 4) + 0.05 * expit((t - 80) / 6)


def true_alpha(dataset, t):
    if dataset == "D0":
        return np.ones_like(t)
    if dataset == "D1":
        return np.full_like(t, 0.8)
    return 0.8 - 0.12 * np.tanh((t - 60) / 20)


def implicit_l1(t, dataset, config):
    """Solve the current-time-order L1 equation by an implicit scalar Newton solve."""
    sigma, gamma = config["sigma"], config["gamma"]
    beta = true_beta(t)
    delta = 1 - true_alpha(dataset, t)
    step = t[1] - t[0]
    lags = np.arange(1, len(t), dtype=np.float64)
    log_lag = np.log(lags[1:])
    log_ratio = np.log1p(-1 / lags[1:])
    weights = np.ones_like(lags)
    if dataset == "D1":
        weights[1:] = -np.exp(delta[0] * log_lag) * np.expm1(delta[0] * log_ratio)
    states = np.empty((len(t), 4))
    states[0] = config["initial"]
    increments = np.empty((len(t) - 1, 4))
    max_equation_error = 0.0
    for n in range(1, len(t)):
        power = delta[n]
        if dataset == "D2":
            weights[1:n] = -np.exp(power * log_lag[:n - 1]) * np.expm1(power * log_ratio[:n - 1])
        memory = np.einsum("i,ij->j", weights[n - 1:0:-1], increments[:n - 1])
        inverse_weight = math.gamma(1 + power) * step ** (1 - power)
        base = states[n - 1] - memory
        sigma_step, gamma_step = sigma * inverse_weight, gamma * inverse_weight
        e_base = base[1] / (1 + sigma_step)
        i_base = (base[2] + sigma_step * e_base) / (1 + gamma_step)
        i_slope = sigma_step / ((1 + sigma_step) * (1 + gamma_step))
        # z represents the implicit incidence times the inverse diagonal weight.
        factor = inverse_weight * beta[n]
        z = factor * base[0] * i_base
        for _ in range(8):
            s, i = base[0] - z, i_base + i_slope * z
            change = (z - factor * s * i) / (1 - factor * (s * i_slope - i))
            z -= change
            if abs(change) <= 1e-17:
                break
        else:
            raise RuntimeError(f"Implicit L1 Newton solve failed at {t[n]}")
        i = i_base + i_slope * z
        states[n] = (base[0] - z, (base[1] + z) / (1 + sigma_step), i, base[3] + gamma_step * i)
        increments[n - 1] = states[n] - states[n - 1]
        residual = (increments[n - 1] + memory) / inverse_weight - rhs(states[n], beta[n], sigma, gamma, np.stack)
        max_equation_error = max(max_equation_error, float(np.abs(residual).max()))
    if max_equation_error > 1e-11:
        raise RuntimeError(f"Implicit L1 equation residual {max_equation_error}")
    return states, max_equation_error


def trajectory(dataset, h, config):
    t = np.linspace(0, config["end"], round(config["end"] / h) + 1)
    if dataset == "D0":
        solution = solve_ivp(
            lambda time, x: rhs(x, true_beta(time), config["sigma"], config["gamma"], np.stack),
            (0, config["end"]), config["initial"], method="DOP853", t_eval=t,
            rtol=config["ode_rtol"], atol=config["ode_atol"],
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        x, residual = solution.y.T, None
    else:
        x, residual = implicit_l1(t, dataset, config)
    mass = float(np.abs(x.sum(axis=1) - 1).max())
    if not np.isfinite(x).all() or x.min() < -1e-13 or mass > 1e-10:
        raise RuntimeError(f"Invalid synthetic states for {dataset}, step {h}")
    return t, x, {"min_state": float(x.min()), "max_mass_error": mass, "implicit_equation_max_abs": residual}


def save_archive(path, **arrays):
    def write(target):
        with target.open("wb") as stream:
            np.savez_compressed(stream, **arrays)

    atomic(path, write)


def generate(config, config_hash):
    manifest_path = DATA / "frozen_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["config_sha256"] != config_hash:
            raise ValueError("Frozen data belong to a different configuration")
        for path, sha in manifest["files"].items():
            if digest(DATA / path) != sha:
                raise ValueError(f"Frozen data integrity check failed for {path}")
        return manifest

    days = np.arange(0, config["end"] + 1, dtype=np.float64)
    eps = np.random.default_rng(config["data_seed"]).standard_normal((len(days), 2))
    rows, files = [], {}
    coarse, fine, finer = config["generation_steps"]
    for dataset in DATASETS:
        steps = [fine] if dataset == "D0" else [coarse, fine, finer]
        previous = None
        for h in steps:
            t, x, diagnostics = trajectory(dataset, h, config)
            x_day = x[::round(1 / h)]
            scale = config["noise"] * np.maximum(np.abs(x_day[:, 2:]), config["observation_floor"])
            row = {"data": dataset, "step": h, "previous_step": previous[0] if previous else None, **diagnostics}
            passed = dataset == "D0"
            if previous:
                difference = (x_day[1:, 2:] - previous[1][1:, 2:]) / scale[1:]
                rmse = np.sqrt(np.mean(difference**2, axis=0))
                passed = bool(max(rmse) <= config["generation_standardized_rmse_limit"])
                row.update(standardized_i_rmse=rmse[0], standardized_r_rmse=rmse[1])
            row["accepted"] = passed
            rows.append(row)
            previous = h, x_day
            print(f"Generation {dataset} h={h}: {row}", flush=True)
            if passed:
                break
        if not passed:
            write_csv(RESULTS / "data_generation_validation.csv", rows)
            raise RuntimeError(f"Grid-convergence threshold not reached for {dataset}")
        obs = np.maximum(0, x_day[:, 2:] + scale * eps)
        obs[0] = x_day[0, 2:]
        training = f"training/{dataset}.npz"
        truth = f"evaluation/{dataset}.npz"
        save_archive(DATA / training, time=days, observed_ir=obs)
        save_archive(DATA / truth, time=t, state=x, alpha=true_alpha(dataset, t), beta=true_beta(t),
                     daily_time=days, daily_state=x_day, noise_sd=scale, paired_epsilon=eps, step=np.array(h))
        files.update({name: digest(DATA / name) for name in (training, truth)})
    write_csv(RESULTS / "data_generation_validation.csv", rows)
    manifest = {"config_sha256": config_hash, "files": files, "validation": rows}
    write_json(manifest_path, manifest)
    return manifest
