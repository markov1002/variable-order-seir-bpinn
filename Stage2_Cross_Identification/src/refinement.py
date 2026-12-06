import hashlib
import math
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.optim.lbfgs import _strong_wolfe

from .io import DATA, RESULTS, ROOT, atomic, digest, read_json, write_csv, write_json
from .losses import objective, observations
from .pinn_model import SEIRPINN
from .trainer import LOSSES, save_checkpoint, source_fingerprint


OUT = RESULTS.parent / "cross_identification_refinement_v2"
A = OUT / "A_lbfgs_continuation"
B = OUT / "B_nested_initialization"
C = OUT / "C_operator_diagnostics"
CONFIG = ROOT / "configs" / "experiment.json"
A_MILESTONES = (2000, 4000, 6000, 8000, 10000)
B_MILESTONES = (0, 2000, 4000, 6000, 8000, 10000)


def inventory():
    paths = [ROOT / "README.md", ROOT / "requirements.txt", ROOT / ".gitignore"]
    for directory in (DATA, ROOT / "configs", RESULTS):
        paths.extend(path for path in directory.rglob("*") if path.is_file())
    for directory in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
        paths.extend(path for path in directory.glob("*.py") if "refinement" not in path.stem)
    # These are the local V4 bundle(s) adjacent to the project.
    paths.extend(path for path in ROOT.parent.glob("*v4*.zip*") if path.is_file())
    records = {}
    for path in sorted(set(paths)):
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        records[path.relative_to(ROOT.parent).as_posix()] = checksum.hexdigest()
    return records


def audit(start=False):
    path = OUT / "historical_integrity_audit.json"
    current = inventory()
    if start and not path.exists():
        write_json(path, {"before": current, "file_count": len(current), "passed": None})
        return
    before = read_json(path)["before"]
    changed = sorted(key for key in set(before) | set(current) if before.get(key) != current.get(key))
    write_json(path, {"before": before, "after": current, "file_count": len(before), "changed": changed, "passed": not changed})
    if changed:
        raise RuntimeError(f"Historical integrity failure: {changed}")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def evaluate(model, obs):
    model.zero_grad(set_to_none=True)
    values = objective(model, obs)
    values[0].backward()
    gradient = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])
    losses = torch.stack([v.detach() for v in values]).cpu().tolist()
    norms = torch.stack((gradient.norm(), gradient.abs().max())).cpu().tolist()
    if not all(math.isfinite(v) for v in losses + norms):
        raise FloatingPointError("Nonfinite objective or gradient")
    return {**dict(zip(LOSSES, losses)), "grad_l2": norms[0], "grad_inf": norms[1]}, gradient


def historical(key, model, obs, observation_hash):
    directory = RESULTS / key
    state, final = (load(directory / f"{name}.pt") for name in ("resume", "final"))
    optimizer = final["optimizer"]
    signature = state["signature"]
    expected = {"experiment": key, "config_sha256": digest(CONFIG), "observation_sha256": observation_hash,
                "source_sha256": source_fingerprint(), "device": "cpu", "torch_version": str(torch.__version__),
                "dtype": "float64", "threads": torch.get_num_threads()}
    if signature != final["signature"] or any(signature[k] != v for k, v in expected.items()):
        raise ValueError(f"Source or environment mismatch for {key}")
    if not (state["stage"] == "lbfgs" and state["stop"] == optimizer["stop_reason"] == "maximum_iterations"
            and state["lbfgs_iter"] == optimizer["n_iter"] == model.config["lbfgs"]["max_iter"]
            and state["lbfgs_evals"] == optimizer["func_evals"]
            and len(state["pairs"]) == len(optimizer["pairs"]) > 0):
        raise ValueError(f"Missing historical L-BFGS state for {key}")
    for name, tensor in state["model"].items():
        torch.testing.assert_close(tensor, optimizer["terminal_model"][name], rtol=0, atol=0)
    for (y1, s1, rho1), (y2, s2, rho2) in zip(state["pairs"], optimizer["pairs"]):
        torch.testing.assert_close(y1, y2, rtol=0, atol=0)
        torch.testing.assert_close(s1, s2, rtol=0, atol=0)
        if rho1 != rho2:
            raise ValueError("Curvature inverse products differ")
    torch.testing.assert_close(state["current"]["gradient"], optimizer["terminal_gradient"], rtol=0, atol=0)
    model.load_state_dict(state["model"])
    actual, gradient = evaluate(model, obs)
    torch.testing.assert_close(gradient, state["current"]["gradient"], rtol=2e-8, atol=5e-9)
    for loss in LOSSES:
        if not math.isclose(actual[loss], state["current"]["stats"][loss], rel_tol=1e-9, abs_tol=1e-11):
            raise ValueError(f"Objective verification failed for {key}/{loss}")
    agrees = all(torch.equal(value, final["model"][name]) for name, value in state["model"].items())
    params = list(model.parameters())
    model.load_state_dict(final["model"])
    torch.testing.assert_close(parameters_to_vector(params), state["best"]["parameters"], atol=0, rtol=0)
    model.load_state_dict(state["model"])
    recovery = {"mode": "strict_continuation", "start_iteration": state["lbfgs_iter"],
                "start_function_evaluations": state["lbfgs_evals"], "restored_curvature_pairs": len(state["pairs"]),
                "historical_runtime_seconds": state["runtime_seconds"], "source_checkpoint": str(directory / "resume.pt"),
                "checkpoint_sha256": digest(directory / "resume.pt"), "selected_equals_terminal": agrees,
                "terminal_gradient_recheck_max_abs": float((gradient - state["current"]["gradient"]).abs().max())}
    state.update(stop=None, refinement_seconds=0., recovery=recovery)
    state["log"] = [row for row in state["log"] if row["stage"] == "lbfgs"]
    for row in state["log"]:
        row["refinement_seconds"] = 0.
    return state


def set_up(experiment, config, obs, source_path):
    source = SEIRPINN("M1", config)
    target = SEIRPINN("M2", config)
    previous = load(source_path)
    source.load_state_dict(previous["model"])
    common = source.state_dict()
    common["alpha_raw"] = common["alpha_raw"].expand_as(target.alpha_raw).clone()
    target.load_state_dict(common)
    with torch.no_grad():
        s1, r1 = source.physics(train=False)
        s2, r2 = target.physics(train=False)
        a1, a2 = source.alpha(), target.alpha()
        b1, b2 = source.beta(), target.beta()
        d1 = source.caputo(s1, a1[0])
        d2 = target.caputo(s2, a2[1:])
        losses1, losses2 = objective(source, obs), objective(target, obs)
    checks = {"state": (s1, s2), "alpha": (a1, a2), "beta": (b1, b2), "caputo": (d1, d2), "residual": (r1, r2)}
    checks.update(zip(LOSSES, zip(losses1, losses2)))
    errors = {}
    for name, (left, right) in checks.items():
        atol = 5e-12 if name in LOSSES else 5e-14
        torch.testing.assert_close(left, right, atol=atol, rtol=1e-11)
        errors[name] = float((left - right).abs().max())
    if float(losses2[-1]) != 0:
        raise ValueError("Constant M2 spline has nonzero alpha penalty")
    validation = {"experiment": experiment, "passed": True, "max_abs_difference": errors,
                  "M1_total": float(losses1[0]), "mapped_M2_total": float(losses2[0]),
                  "mapped_M2_alpha_penalty": float(losses2[-1]), "M1_checkpoint": str(source_path),
                  "M1_sha256": digest(source_path), "absolute_tol_losses": 5e-12, "absolute_tol_curves": 5e-14,
                  "relative_tol": 1e-11, "alpha_mapped_initial": float(a2[0])}
    return target, validation


def save_curves(path, model):
    with torch.no_grad():
        states, residual = model.physics(train=False)
        arrays = {"time": model.time.numpy(), "alpha": model.alpha().numpy(), "beta": model.beta().numpy(),
                  "state": states.numpy(), "residual_time": model.time[1:].numpy(), "residual": residual.numpy()}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise FloatingPointError(f"Nonfinite saved curves: {path}")
    if states.min() < 0 or (states.sum(1) - 1).abs().max() > 1e-12 or not torch.equal(states[0], model.state.initial):
        raise ValueError(f"State constraints failed: {path}")

    def write(target):
        with target.open("wb") as stream:
            np.savez_compressed(stream, **arrays)

    atomic(path, write)
    return float(np.sqrt(np.mean(arrays["residual"]**2)))


def optimize(experiment, phase, validate_only=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = read_json(CONFIG)
    manifest = read_json(DATA / "frozen_manifest.json")
    dataset = experiment.split("_")[0]
    observation_hash = manifest["files"][f"training/{dataset}.npz"]
    obs = observations(dataset, config, observation_hash, torch.device("cpu"))
    nested = phase == "B"
    folder = (B if nested else A) / experiment
    milestones = B_MILESTONES if nested else A_MILESTONES
    model = SEIRPINN(experiment[-2:], config)
    progress = folder / "resume.pt"
    source = A / f"{dataset}_M1" / "final.pt" if nested else RESULTS / experiment / "resume.pt"
    identity = {"source_sha256": digest(source), "config_sha256": digest(CONFIG), "obs_sha256": observation_hash,
                "source_code": source_fingerprint(), "refinement_code": digest(ROOT / "src" / "refinement.py"),
                "phase": phase, "experiment": experiment, "torch_version": str(torch.__version__)}
    if validate_only:
        _, validation = set_up(experiment, config, obs, source)
        write_json(folder / "mapping_validation.json", validation)
        return
    if (folder / "diagnostics.json").exists():
        if read_json(folder / "diagnostics.json")["identity"] != identity:
            raise ValueError(f"Completed result identity differs for {experiment}")
        return
    if progress.exists():
        state = load(progress)
        if state["identity"] != identity:
            raise ValueError(f"Resume identity differs for {experiment}")
        model.load_state_dict(state["model"])
    elif nested:
        model, validation = set_up(experiment, config, obs, source)
        write_json(folder / "mapping_validation.json", validation)
        stats, grad = evaluate(model, obs)
        state = {"lbfgs_iter": 0, "lbfgs_evals": 1, "invalid_trials": 0, "wolfe_fallbacks": 0,
                 "pairs": [], "log": [], "current": {"stats": stats, "gradient": grad}, "stop": None,
                 "refinement_seconds": 0., "best": None, "recovery": {"mode": "new_optimizer_after_nesting",
                 "start_iteration": 0, "start_function_evaluations": 1, "restored_curvature_pairs": 0}}
    else:
        state = historical(experiment, model, obs, observation_hash)
        write_json(folder / "restoration_validation.json", state["recovery"])
    state["identity"] = identity
    params = list(model.parameters())
    start, elapsed = time.perf_counter(), state["refinement_seconds"]
    settings = config["lbfgs"]
    tol_grad, tol_change = settings["tolerance_grad"], settings["tolerance_change"]
    if settings["line_search"] != "strong_wolfe":
        raise ValueError("Expected the original strong Wolfe settings")

    def elapsed_seconds():
        return elapsed + time.perf_counter() - start

    def consider(stats, step):
        if state["best"] is None or stats["total"] < state["best"]["stats"]["total"]:
            state["best"] = {"stats": stats, "stage": "lbfgs", "step": step,
                             "parameters": parameters_to_vector(params).detach().clone()}

    def log_point():
        step = state["lbfgs_iter"]
        items = {"stage": "lbfgs", "step": step, **state["current"]["stats"], "lbfgs_evals": state["lbfgs_evals"],
                 "lbfgs_history_pairs": len(state["pairs"]), "refinement_seconds": elapsed_seconds() if step != milestones[0] else 0.}
        if state["log"] and state["log"][-1]["step"] == step:
            state["log"][-1].update(items)
        else:
            state["log"].append(items)

    def archive_point():
        step = state["lbfgs_iter"]
        node = folder / "milestones" / f"{step:05d}"
        raw = save_curves(node / "predictions.npz", model)
        stats = state["current"]["stats"]
        save_checkpoint(node / "checkpoint.pt", {"identity": identity, "model": model.state_dict(),
                        "current": state["current"], "pairs": state["pairs"], "lbfgs_iter": step,
                        "lbfgs_evals": state["lbfgs_evals"], "best": state["best"], "stop": state["stop"]})
        write_json(node / "diagnostics.json", {"iteration": step, "lbfgs_evals": state["lbfgs_evals"], "time_seconds": elapsed_seconds() if step != milestones[0] else 0.,
                   **stats, "reg_alpha": config["reg_weight"] * stats["penalty_alpha"],
                   "reg_beta": config["reg_weight"] * stats["penalty_beta"], "raw_residual_rmse": raw, "stop_reason": state["stop"]})

    def persist():
        state["model"] = model.state_dict()
        state["refinement_seconds"] = elapsed_seconds()
        save_checkpoint(progress, state)
        write_csv(folder / "training_log.csv", state["log"])

    consider(state["current"]["stats"], state["lbfgs_iter"])
    if not progress.exists():
        log_point()
        archive_point()
        persist()
    # This recurses through the same saved pairs, in the same order, as V1.
    while state["stop"] is None:
        current = state["current"]
        stats, gradient = current["stats"], current["gradient"]
        if stats["grad_inf"] <= tol_grad:
            state["stop"] = "gradient_tolerance"
            break
        if state["lbfgs_iter"] >= milestones[-1]:
            state["stop"] = "maximum_iterations"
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
            state["stop"] = "directional_derivative_tolerance"
            break
        point = parameters_to_vector(params).detach().clone()
        trials = {0.: stats}

        def trial(base, length, search_direction):
            state["lbfgs_evals"] += 1
            vector_to_parameters(base + length * search_direction, params)
            try:
                trial_stats, trial_grad = evaluate(model, obs)
            except FloatingPointError:
                state["invalid_trials"] += 1
                return float("inf"), torch.zeros_like(gradient)
            trials[float(length)] = trial_stats
            consider(trial_stats, step)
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
        if new_stats["grad_inf"] <= tol_grad:
            state["stop"] = "gradient_tolerance"
        elif not wolfe and (length == 0 or float(displacement.abs().max()) <= tol_change):
            state["stop"] = "line_search_stalled"
        elif float(displacement.abs().max()) <= tol_change:
            state["stop"] = "parameter_change_tolerance"
        elif abs(new_loss - stats["total"]) < tol_change:
            state["stop"] = "objective_change_tolerance"
        elif step == milestones[-1]:
            state["stop"] = "maximum_iterations"
        log_point()
        if step in milestones or state["stop"]:
            archive_point()
        if step % config["checkpoint_every"] == 0 or state["stop"]:
            persist()
            print(f"{experiment} step={step} loss={new_loss:.10g} grad_inf={new_stats['grad_inf']:.5g}", flush=True)

    log_point()
    archive_point()
    persist()
    best = state["best"]
    vector_to_parameters(best["parameters"].clone(), params)
    save_checkpoint(folder / "final.pt", {"identity": identity, "model": model.state_dict(),
                    "selected": {k: v for k, v in best.items() if k != "parameters"}, "terminal_model": state["model"],
                    "terminal_optimizer_checkpoint": "resume.pt"})
    raw = save_curves(folder / "predictions.npz", model)
    stop = state["stop"]
    stats = best["stats"]
    write_json(folder / "diagnostics.json", {"identity": identity, "recovery": state["recovery"], "iteration": state["lbfgs_iter"],
               "lbfgs_evals": state["lbfgs_evals"], "invalid_trials": state["invalid_trials"], "wolfe_fallbacks": state["wolfe_fallbacks"],
               "runtime_seconds": elapsed_seconds(), "stop_reason": stop, "status": "completed_not_converged" if stop in
               ("maximum_iterations", "line_search_stalled") else "completed_converged", "selected_iteration": best["step"],
               "selected": stats, "terminal": state["current"]["stats"], "raw_residual_rmse": raw,
               "reg_alpha": config["reg_weight"] * stats["penalty_alpha"], "reg_beta": config["reg_weight"] * stats["penalty_beta"]})
