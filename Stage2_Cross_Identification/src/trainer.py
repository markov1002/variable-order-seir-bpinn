import hashlib
import math
import os
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.optim.lbfgs import _strong_wolfe

from .io import ROOT, RESULTS, atomic, digest, read_json, write_csv, write_json
from .losses import objective, observations
from .pinn_model import SEIRPINN
from .splines import bounded


LOSSES = ("total", "obs", "phys", "reg", "penalty_beta", "penalty_alpha")
TRAINING_FILES = ("caputo", "dynamics", "io", "losses", "pinn_model", "splines", "state_network", "trainer")


def source_fingerprint():
    files = [ROOT / "src" / f"{name}.py" for name in TRAINING_FILES]
    return hashlib.sha256("".join(digest(path) for path in files).encode()).hexdigest()


def initial_fingerprint(model):
    hasher = hashlib.sha256()
    for tensor in (*model.state.state_dict().values(), model.beta_raw, model.beta()):
        hasher.update(tensor.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def save_checkpoint(path, payload):
    atomic(path, lambda target: torch.save(payload, target))


def run_training(key, config, config_hash, observation_hash, device):
    destination = RESULTS / key
    destination.mkdir(parents=True, exist_ok=True)
    # OS-level locking releases automatically if a Windows worker is interrupted.
    lock = (destination / ".worker.lock").open("a+b")
    with lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _train(key, destination, config, config_hash, observation_hash, device)


def _train(key, destination, config, config_hash, observation_hash, device):
    start = time.perf_counter()
    data, kind = key.split("_")
    model = SEIRPINN(kind, config).to(device)
    obs = observations(data, config, observation_hash, device)
    signature = {"experiment": key, "config_sha256": config_hash, "observation_sha256": observation_hash,
                 "initial_sha256": initial_fingerprint(model), "source_sha256": source_fingerprint(),
                 "device": str(device), "torch_version": str(torch.__version__), "dtype": "float64",
                 "threads": torch.get_num_threads()}
    diagnostics_file = destination / "diagnostics.json"
    if diagnostics_file.exists():
        completed = read_json(diagnostics_file)
        if not all(completed[name] == value for name, value in signature.items()):
            raise ValueError(f"Completed result provenance differs for {key}")
        if not all((destination / name).is_file() for name in ("adam.pt", "final.pt", "training_log.csv", "predictions.npz")):
            raise ValueError(f"Missing completed deliverables for {key}")
        return completed

    params = list(model.parameters())
    adam = torch.optim.Adam(params, lr=config["adam_schedule"][0][1], foreach=False)
    progress_file = destination / "resume.pt"
    state = {"signature": signature, "stage": "adam", "adam_step": 0, "adam_evals": 0,
             "lbfgs_iter": 0, "lbfgs_evals": 0, "invalid_trials": 0, "wolfe_fallbacks": 0,
             "runtime_seconds": 0., "log": [], "best": None, "pairs": [], "current": None}
    if progress_file.exists():
        state = torch.load(progress_file, map_location=device, weights_only=True)
        if state["signature"] != signature:
            raise ValueError(f"Resume checkpoint provenance differs for {key}")
        model.load_state_dict(state["model"])
        if state["stage"] == "adam":
            adam.load_state_dict(state["adam_optimizer"])
        print(f"{key} resumed {state['stage']} Adam={state['adam_step']} L-BFGS={state['lbfgs_iter']}", flush=True)
    elapsed = state["runtime_seconds"]

    def save_progress():
        state["model"] = model.state_dict()
        state["runtime_seconds"] = elapsed + time.perf_counter() - start
        if state["stage"] == "adam":
            state["adam_optimizer"] = adam.state_dict()
        save_checkpoint(progress_file, state)
        write_csv(destination / "training_log.csv", state["log"])

    def record(stage, step, stats):
        counts = {"adam_evals": state["adam_evals"], "lbfgs_evals": state["lbfgs_evals"], "lbfgs_history_pairs": len(state["pairs"])}
        row = {"stage": stage, "step": step, **stats, **counts, "seconds": elapsed + time.perf_counter() - start}
        if state["log"] and (stage, step) == (state["log"][-1]["stage"], state["log"][-1]["step"]):
            state["log"][-1] = row
        else:
            state["log"].append(row)
        print(f"{key} {stage} {step}: loss={stats['total']:.8g} |grad|={stats['grad_l2']:.4g}", flush=True)

    def evaluate():
        model.zero_grad(set_to_none=True)
        values = objective(model, obs)
        values[0].backward()
        gradient = torch.cat([p.grad.detach().reshape(-1) for p in params])
        losses = torch.stack([v.detach() for v in values]).cpu().tolist()
        norms = torch.stack((gradient.norm(), gradient.abs().max())).cpu().tolist()
        if not all(math.isfinite(v) for v in losses + norms):
            raise FloatingPointError("Nonfinite objective or gradient")
        stats = dict(zip(LOSSES, losses))
        stats.update(grad_l2=norms[0], grad_inf=norms[1])
        return stats, gradient

    def consider(stats, stage, step):
        if state["best"] is None or stats["total"] < state["best"]["stats"]["total"]:
            state["best"] = {"stats": stats, "stage": stage, "step": step,
                             "parameters": parameters_to_vector(params).detach().clone()}
            return True
        return False

    budget = sum(steps for steps, lr in config["adam_schedule"])
    if state["stage"] == "adam":
        first_steps, first_lr = config["adam_schedule"][0]
        _, second_lr = config["adam_schedule"][1]
        for step in range(state["adam_step"], budget + 1):
            lr = first_lr if step < first_steps else second_lr
            adam.param_groups[0]["lr"] = lr
            stats, _ = evaluate()
            state["adam_evals"] += 1
            if consider(stats, "adam", step):
                # Adam moment tensors are copied together with their matching parameters.
                state["best_adam_optimizer"] = {
                    "param_groups": [dict(group) for group in adam.state_dict()["param_groups"]],
                    "state": {index: {name: value.clone() for name, value in item.items()}
                              for index, item in adam.state_dict()["state"].items()},
                }
            if step % config["log_every"] == 0 or step == budget:
                record("adam", step, dict(stats, learning_rate=lr))
            if step == budget:
                break
            adam.step()
            state["adam_step"] = step + 1
            if state["adam_step"] % config["checkpoint_every"] == 0:
                save_progress()
        state["adam_best"] = dict(state["best"]["stats"], step=state["best"]["step"])
        vector_to_parameters(state["best"]["parameters"].clone(), params)
        save_checkpoint(destination / "adam.pt", {"signature": signature, "model": model.state_dict(),
                        "score": state["adam_best"], "optimizer": state.pop("best_adam_optimizer")})
        state.pop("adam_optimizer", None)
        state["stage"] = "lbfgs"
        stats, gradient = evaluate()
        state["lbfgs_evals"] = 1
        state["current"] = {"stats": stats, "gradient": gradient}
        record("lbfgs", 0, stats)
        save_progress()

    settings = config["lbfgs"]
    if settings["line_search"] != "strong_wolfe":
        raise ValueError("Expected strong Wolfe line search")
    tol_grad, tol_change = settings["tolerance_grad"], settings["tolerance_change"]
    stop = state.get("stop")
    while stop is None:
        current = state["current"]
        stats, gradient = current["stats"], current["gradient"]
        if stats["grad_inf"] <= tol_grad:
            stop = "gradient_tolerance"
            break
        if state["lbfgs_iter"] >= settings["max_iter"]:
            stop = "maximum_iterations"
            break
        direction = -gradient
        old_coefficients = []
        pairs = state["pairs"]
        for change, displacement, inverse_product in reversed(pairs):
            coefficient = float(displacement.dot(direction)) * inverse_product
            old_coefficients.append(coefficient)
            direction.add_(change, alpha=-coefficient)
        if pairs:
            change, displacement, _ = pairs[-1]
            direction.mul_(change.dot(displacement) / change.dot(change))
        for (change, displacement, inverse_product), coefficient in zip(pairs, reversed(old_coefficients)):
            beta = float(change.dot(direction)) * inverse_product
            direction.add_(displacement, alpha=coefficient - beta)

        state["lbfgs_iter"] += 1
        step = state["lbfgs_iter"]
        directional = gradient.dot(direction)
        if float(directional) > -tol_change:
            stop = "directional_derivative_tolerance"
            break
        point = parameters_to_vector(params).detach().clone()
        trials = {0.0: stats}

        def trial(base, length, search_direction):
            state["lbfgs_evals"] += 1
            vector_to_parameters(base + length * search_direction, params)
            try:
                trial_stats, trial_grad = evaluate()
            except FloatingPointError:
                state["invalid_trials"] += 1
                return float("inf"), torch.zeros_like(gradient)
            trials[float(length)] = trial_stats
            consider(trial_stats, "lbfgs", step)
            return trial_stats["total"], trial_grad

        guess = min(1., 1. / float(gradient.abs().sum())) if step == 1 else 1.
        new_loss, new_grad, length, _ = _strong_wolfe(trial, point, guess, direction, stats["total"], gradient, directional)
        length = float(length)
        displacement = length * direction
        vector_to_parameters(point + displacement, params)
        new_stats = trials[length]
        state["current"] = {"stats": new_stats, "gradient": new_grad}
        wolfe = new_loss <= stats["total"] + 1e-4 * length * float(directional) and abs(float(new_grad.dot(direction))) <= -0.9 * float(directional)
        state["wolfe_fallbacks"] += int(not wolfe)
        change = new_grad - gradient
        product = float(change.dot(displacement))
        if product > 1e-10:
            pairs.append((change, displacement, 1. / product))
            if len(pairs) > settings["history_size"]:
                pairs.pop(0)
        if step % config["log_every"] == 0:
            record("lbfgs", step, new_stats)
        if step % config["checkpoint_every"] == 0:
            save_progress()
        if new_stats["grad_inf"] <= tol_grad:
            stop = "gradient_tolerance"
        elif not wolfe and (length == 0 or float(displacement.abs().max()) <= tol_change):
            stop = "line_search_stalled"
        elif float(displacement.abs().max()) <= tol_change:
            stop = "parameter_change_tolerance"
        elif abs(new_loss - stats["total"]) < tol_change:
            stop = "objective_change_tolerance"

    state["stop"] = stop
    record("lbfgs", state["lbfgs_iter"], state["current"]["stats"])
    save_progress()
    best = state["best"]
    vector_to_parameters(best["parameters"].clone(), params)
    save_checkpoint(destination / "final.pt", {"signature": signature, "model": model.state_dict(),
                    "selected": {k: v for k, v in best.items() if k != "parameters"},
                    "optimizer": {"pairs": state["pairs"], "terminal_model": state["model"],
                                  "terminal_gradient": state["current"]["gradient"], "stop_reason": stop,
                                  "n_iter": state["lbfgs_iter"], "func_evals": state["lbfgs_evals"]}})
    with torch.no_grad():
        states, residuals = model.physics(train=False)
        def write_predictions(target):
            with target.open("wb") as stream:
                np.savez_compressed(stream, time=model.time.cpu().numpy(), state=states.cpu().numpy(),
                                    alpha=model.alpha().cpu().numpy(), beta=model.beta().cpu().numpy(),
                                    residual_time=model.time[1:].cpu().numpy(), residual=residuals.cpu().numpy())
        atomic(destination / "predictions.npz", write_predictions)
    done = stop not in ("maximum_iterations", "line_search_stalled")
    diagnostics = {**signature, "data": data, "model": kind, "status": "completed_converged" if done else "completed_not_converged",
                   "stop_reason": stop, "adam_steps": budget, "adam_evals": state["adam_evals"],
                   "lbfgs_iterations": state["lbfgs_iter"], "lbfgs_evals": state["lbfgs_evals"],
                   "lbfgs_invalid_trials": state["invalid_trials"], "lbfgs_wolfe_fallbacks": state["wolfe_fallbacks"],
                   "runtime_seconds": elapsed + time.perf_counter() - start, "adam_best": state["adam_best"],
                   "selected_stage": best["stage"], "selected_step": best["step"], "final": best["stats"],
                   "terminal": state["current"]["stats"], "gate": float(bounded(model.state.gate_raw.detach(), config["gate_bounds"]))}
    write_json(diagnostics_file, diagnostics)
    print(f"{key} {diagnostics['status']} {stop} in {diagnostics['runtime_seconds']:.1f}s", flush=True)
    return diagnostics
