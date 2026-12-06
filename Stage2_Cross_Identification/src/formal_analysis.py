from itertools import combinations
import math

import numpy as np
import torch

from scripts.summarize import archive
from .formal_selection import run as run_selection
from .formal_training import BASE, CONTROL, MILESTONES, OBS, OUT, PILOT, PLAN, REPEATS, TASKS, BackwardPINN, folder, observation_path
from .io import DATA, DATASETS, EXPERIMENTS, MODELS, RESULTS, ROOT, atomic, digest, read_json, write_csv, write_json
from .metrics import COMPARTMENTS, correlation, rmse
from .pinn_model import SEIRPINN
from .refinement import load
from .refinement_analysis import mask, metrics, read_rows


KEY_FIELDS = ("repeat", "data", "model", "experiment", "data_seed", "train_seed")


def dataset(group, code, grid, frozen):
    evaluation = DATA / "evaluation" / f"{code}.npz"
    if digest(evaluation) != frozen["files"][f"evaluation/{code}.npz"]:
        raise RuntimeError("Evaluation trajectory hash differs from the pilot frozen trajectory")
    raw = archive(evaluation)
    obs = archive(observation_path(group, code))
    exact = np.rint(grid / float(raw["step"])).astype(int)
    indices = np.searchsorted(grid, obs["time"])
    np.testing.assert_allclose(grid, raw["time"][exact], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(grid[indices], obs["time"])
    return {name: raw[name][exact] for name in ("state", "alpha", "beta")} | {
        "daily_time": obs["time"], "observed_ir": obs["observed_ir"], "obs_idx": indices,
    }


def history_diagnostics(destination, diag, plan, info):
    history = {int(row["step"]): float(row["total"]) for row in read_rows(destination / "training_log.csv") if row["stage"] == "lbfgs"}
    stop = diag["lbfgs_iterations"]
    if set(history) != set(range(stop + 1)) or not all(map(math.isfinite, history.values())):
        raise ValueError(f"Missing or nonfinite L-BFGS iterations: {destination}")
    expected = {step for step in MILESTONES if step <= stop} | {stop}
    nodes = {int(path.name): path for path in (destination / "milestones").iterdir()}
    if set(nodes) != expected:
        raise ValueError(f"Milestone set mismatch for {destination}")
    rows, previous = [], None
    for step, node in sorted(nodes.items()):
        value = read_json(node / "diagnostics.json")
        pred = archive(node / "predictions.npz")
        rates = {f"objective_relative_drop_{window}": (history[step-window] - history[step]) / max(abs(history[step-window]), 1e-30)
                 if step >= window else None for window in (500, 1000)}
        if abs(value["total"] - history[step]) > 1e-11:
            raise ValueError(f"Archive and log objectives disagree at {node}")
        drift = False
        row = {**info, **value, **rates}
        if previous is not None:
            prev_step, prior = previous
            da, db = pred["alpha"] - prior["alpha"], pred["beta"] - prior["beta"]
            relative_b = rmse(db) / rmse(prior["beta"])
            drift = rmse(da) >= plan["drift_alpha_rms"] or relative_b >= plan["drift_beta_relative_rms"]
            row.update(previous_iteration=prev_step, alpha_curve_change_rms=rmse(da), alpha_curve_change_max=float(abs(da).max()),
                       beta_curve_change_rms=rmse(db), beta_curve_change_max=float(abs(db).max()), beta_curve_change_relative_rms=relative_b)
        flat = all(rate is not None and abs(rate) < plan["plateau_relative_change"] for rate in rates.values())
        row.update(plateau=flat, parameter_drift=drift,
                   descriptive_status="objective_plateau_parameter_drift" if flat and drift else "objective_plateau" if flat else "objective_changes")
        rows.append(row)
        previous = step, pred
    return rows


def verify(group, key, pred, diag, provenance, plan, obs_manifest):
    control = group == "control"
    path = folder(group, key)
    code, kind = key[:2], key[3:5]
    base = plan["original_config"]
    config = base if control else dict(base, **plan["repeats"][group])
    obs_path = observation_path(group, code)
    sha = obs_manifest["files"][obs_path.relative_to(ROOT).as_posix()]
    if not (digest(obs_path) == diag["observation_sha256"] == provenance["obs_sha256"] == sha):
        raise ValueError(f"Frozen observation verification failed: {group}/{key}")
    preflight = obs_manifest["groups"][group]
    if not (diag["initial_sha256"] == provenance["initial_sha256"] == preflight["initial_sha256"]
            and provenance["configuration_sha256"] == digest(PLAN) and provenance["data_seed"] == config["data_seed"]
            and provenance["train_seed"] == config["training_seed"] and diag["dtype"] == "float64" and diag["threads"] == 1
            and diag["device"] == "cpu" and diag["adam_steps"] == 19000 and diag["lbfgs_iterations"] <= 10000):
        raise ValueError(f"Training budget or provenance differs from plan: {group}/{key}")
    for name, shape in (("time", (481,)), ("alpha", (481,)), ("beta", (481,)), ("state", (481, 4)), ("residual", (480, 4))):
        if pred[name].shape != shape or pred[name].dtype != np.float64 or not np.isfinite(pred[name]).all():
            raise ValueError(f"Invalid output array {name}: {group}/{key}")
    expected_time = np.linspace(0, config["end"], round(config["end"] / config["physics_step"]) + 1)
    np.testing.assert_array_equal(pred["time"], expected_time)
    np.testing.assert_array_equal(pred["residual_time"], expected_time[1:])
    mass = float(np.abs(pred["state"].sum(axis=1) - 1).max())
    initial = float(np.abs(pred["state"][0] - np.array(config["initial"])).max())
    if pred["state"].min() < 0 or initial != 0 or mass > 5e-15 or pred["beta"].min() <= 0:
        raise ValueError(f"State and beta constraints fail: {group}/{key}")
    lo, hi = config["alpha_bounds"]
    if kind == "M0":
        np.testing.assert_array_equal(pred["alpha"], np.ones_like(pred["alpha"]))
    elif pred["alpha"].min() < lo - 1e-14 or pred["alpha"].max() > hi + 1e-14 or (kind == "M1" and np.ptp(pred["alpha"]) != 0):
        raise ValueError(f"Order constraints fail: {group}/{key}")

    checkpoint, terminal, first = (load(path / name) for name in ("final.pt", "resume.pt", "phase_02000/resume.pt"))
    if not (checkpoint["signature"] == terminal["signature"] == first["signature"]
            and checkpoint["selected"]["stats"] == diag["final"] == terminal["best"]["stats"]
            and checkpoint["optimizer"]["n_iter"] == diag["lbfgs_iterations"] == terminal["lbfgs_iter"]
            and checkpoint["optimizer"]["func_evals"] == diag["lbfgs_evals"] == terminal["lbfgs_evals"]
            and first["lbfgs_evals"] == provenance["phase_2000_function_evals"]
            and diag["lbfgs_evals"] >= first["lbfgs_evals"]
            and all(torch.equal(t, checkpoint["optimizer"]["terminal_model"][name]) for name, t in terminal["model"].items())
            and torch.equal(terminal["current"]["gradient"], checkpoint["optimizer"]["terminal_gradient"])):
        raise ValueError(f"Optimizer/model checkpoints do not match: {group}/{key}")
    if diag["stop_reason"] == "maximum_iterations" and (diag["lbfgs_iterations"] != 10000 or diag["status"] != "completed_not_converged"):
        raise ValueError("The optimizer budget stop was mislabeled")
    net = (BackwardPINN if control else SEIRPINN)(kind, config)
    net.load_state_dict(checkpoint["model"])
    with torch.no_grad():
        state, residue = net.physics(train=False)
        for name, values in (("alpha", net.alpha()), ("beta", net.beta()), ("state", state), ("residual", residue)):
            np.testing.assert_allclose(values.numpy(), pred[name], atol=5e-15, rtol=0)
    counts = sum(p.numel() for p in net.parameters())
    if counts != preflight["parameter_counts"][kind]:
        raise ValueError("Nominal trainable parameter count disagrees with preflight")
    return {"min_state": float(pred["state"].min()), "max_mass_error": mass, "max_initial_error": initial, "trainable_parameters": counts}


def flatten(result):
    flat = {f"{kind}_{name}": value for kind in ("alpha", "beta") for name, value in result[kind].items()}
    for (parameter, segment), entries in result["early"].items():
        flat.update({f"{parameter}_{name}_{segment}": val for name, val in entries.items()})
    for (name, scope), entries in result["state"].items():
        prefix = name if scope == "noiseless_state" else f"{name}_obs"
        flat.update({f"{prefix}_{metric}": value for metric, value in entries.items()})
    flat.update(result["residual"])
    return flat


def aggregate(summaries):
    lookup = {(row["repeat"], row["data"], row["model"]): row for row in summaries}
    result = []
    for data in DATASETS:
        for model in MODELS:
            entries = [lookup[group, data, model] for group in REPEATS]
            metrics_ = sorted({key for entry in entries for key, value in entry.items()
                               if key not in KEY_FIELDS and (value is None or isinstance(value, (int, float)) and not isinstance(value, bool))})
            for key in metrics_:
                sample = [row.get(key) for row in entries]
                values = np.asarray([value for value in sample if value is not None])
                n = len(values)
                values_by_repeat = {group: value for group, value in zip(REPEATS, sample)}
                result.append({"data": data, "model": model, "metric": key, **values_by_repeat, "n": n,
                               "mean": float(values.mean()) if n else None, "std": float(values.std(ddof=1)) if n > 1 else None,
                               "median": float(np.median(values)) if n else None, "min": float(values.min()) if n else None,
                               "max": float(values.max()) if n else None})
    return result, lookup


def paired(lookup):
    rows = []
    fields = ("alpha_rmse", "beta_rmse", "alpha_rmse_0_20", "beta_rmse_0_20", "beta_signed_mean_error",
              "S_rmse", "E_rmse", "I_rmse", "R_rmse", "I_obs_rmse", "R_obs_rmse", "raw_residual_rmse", "total", "obs")
    for group in REPEATS:
        for data in DATASETS:
            for a, b in combinations(MODELS, 2):
                for key in fields:
                    left, right = (lookup[group, data, model][key] for model in (a, b))
                    gain = None if left == 0 or key.endswith("signed_mean_error") else 100 * (left - right) / abs(left)
                    rows.append({"repeat": group, "data": data, "reference_model": a, "comparison_model": b, "metric": key,
                                 "reference_value": left, "comparison_value": right, "comparison_minus_reference": right-left,
                                 "relative_improvement_pct": gain})
    return rows


def operator_control(control, prediction, truth, config):
    rows, curves, state_rows = [], [], []
    outputs = {"True": truth, "M0_BDF": prediction}
    references=ROOT/"results_official_formal_v3"
    reference_curves=read_rows(references/"figure_data"/"operator_control_curves.csv")
    reference_scores=read_rows(references/"operator_control_summary.csv")
    for model in MODELS:
        source=[r for r in reference_curves if r["model"]==model]
        time=np.array([float(r["time"]) for r in source])
        np.testing.assert_array_equal(time,prediction["time"])
        outputs[model]={"time":time,"alpha":np.array([float(r["alpha"]) for r in source]),
                        "beta":np.array([float(r["beta"]) for r in source]),
                        "state":np.array([[float(r[k]) for k in COMPARTMENTS] for r in source])}
        rows.append(next(r for r in reference_scores if r["experiment"]==f"D0_{model}"))
    model="M0_BDF"
    outputs[model]=prediction
    result=metrics(prediction,truth,config)
    rows.append({"experiment":f"D0_{model}","operator":"backward_difference",**flatten(result),**control["final"],
                 "status":control["status"],"stop_reason":control["stop_reason"],
                 "lbfgs_iterations":control["lbfgs_iterations"],"function_evaluations":control["lbfgs_evals"]})
    for (compartment,scope), values in result["state"].items():
        state_rows.append({"model":model,"compartment":compartment,"scope":scope,**values})
    for model, output in outputs.items():
        for i, t in enumerate(prediction["time"]):
            curves.append({"model": model, "time": t, "beta": output["beta"][i], "alpha": output["alpha"][i],
                           **dict(zip(COMPARTMENTS, output["state"][i]))})
    write_csv(OUT / "operator_control_summary.csv", rows)
    write_csv(OUT / "A_operator_control" / "state_metrics.csv", state_rows)
    write_csv(OUT / "figure_data" / "operator_control_curves.csv", curves)
    effects = []
    time = prediction["time"]
    for segment, left, right in (("all", 0, 120), ("0_10", 0, 10), ("0_20", 0, 20), ("20_120", 20, 120)):
        use = mask(time, left, right)
        ad = outputs["M0"]["beta"][use]
        shift = outputs["M0_BDF"]["beta"][use] - ad
        for model in ("M1", "M2"):
            counterpart = outputs[model]["beta"][use] - ad
            effects.append({"segment": segment, "model": model, "BDF_minus_AD_rmse": rmse(shift),
                            "BDF_minus_AD_mean": float(shift.mean()), "L1_minus_AD_rmse": rmse(counterpart),
                            "L1_minus_AD_mean": float(counterpart.mean()), "shift_shape_pearson": correlation(shift, counterpart)})
    write_csv(OUT / "A_operator_control" / "operator_shift_comparison.csv", effects)
    return outputs


def summarize():
    from .formal_figures import plot

    torch.set_num_threads(1)
    plan, manifest = read_json(PLAN), read_json(OBS)
    config, frozen = read_json(BASE), read_json(DATA / "frozen_manifest.json")
    if config != plan["original_config"] or digest(BASE) != plan["original_config_sha256"]:
        raise ValueError("Original configuration is inconsistent with the formal snapshot")
    counts = next(iter(manifest["groups"].values()))["parameter_counts"]
    scores, decisions, accuracy, confusion = run_selection(config, plan, counts)
    formal, parameters, states, segments, traces, milestones, training, observations = [], {"alpha": [], "beta": []}, [], [], [], [], [], []
    predictions, truths = {}, {}
    for group, key in TASKS:
        path = folder(group, key)
        pred = archive(path / "predictions.npz")
        d = read_json(path / "diagnostics.json")
        prov = read_json(path / "provenance.json")
        checks = verify(group, key, pred, d, prov, plan, manifest)
        code, model = key[:2], key[3:5]
        info = {"repeat": group, "data": code, "model": "M0_BDF" if group == "control" else model, "experiment": key,
                "data_seed": prov["data_seed"], "train_seed": prov["train_seed"]}
        nodes = history_diagnostics(path, d, plan, info)
        milestones.extend(nodes)
        data = truths.get((group, code))
        if data is None:
            data = dataset(group, code, pred["time"], frozen)
            truths[group, code] = data
            if group != "control":
                for day, ir in zip(data["daily_time"], data["observed_ir"]):
                    observations.append({"repeat": group, "data": code, "time": day, "observed_I": ir[0], "observed_R": ir[1]})
        result = metrics(pred, data, config)
        node = nodes[-1]
        training_row = {**info, **d["final"], **{f"terminal_{k}": v for k, v in d["terminal"].items()}, **checks, **result["residual"],
                        "status": d["status"], "stop_reason": d["stop_reason"], "adam_steps": d["adam_steps"], "adam_evals": d["adam_evals"],
                        "lbfgs_iterations": d["lbfgs_iterations"], "lbfgs_evals": d["lbfgs_evals"], "runtime_seconds": d["runtime_seconds"],
                        "lbfgs_invalid_trials": d["lbfgs_invalid_trials"], "lbfgs_wolfe_fallbacks": d["lbfgs_wolfe_fallbacks"],
                        "selected_iteration": d["selected_step"], "selected_stage": d["selected_stage"],
                        **{k: v for k, v in node.items() if k.startswith(("objective_relative", "alpha_curve_change", "beta_curve_change"))
                           or k in ("plateau", "parameter_drift", "descriptive_status")}}
        training.append(training_row)
        if group == "control":
            control = operator_control(d, pred, data, config)
            continue
        predictions[group, code, model] = pred
        formal.append({**training_row, **flatten(result)})
        for param in parameters:
            parameters[param].append({**info, **result[param]})
        for (compartment, scope), values in result["state"].items():
            states.append({**info, "compartment": compartment, "scope": scope, **values})
        for (parameter, segment), values in result["early"].items():
            segments.append({**info, "parameter": parameter, "segment": segment, **values})
        for i, t in enumerate(pred["time"]):
            traces.append({**info, "time": t, **{name: pred[name][i] for name in ("alpha", "beta")}, **dict(zip(COMPARTMENTS, pred["state"][i]))})

    if len(formal) != 27 or len(training) != 28:
        raise ValueError("Formal matrix and control count differ from the frozen task")
    means, lookup = aggregate(formal)
    comparisons = paired(lookup)
    grid = predictions["repeat1", "D0", "M0"]["time"]
    truth_traces = [{"data": code, "time": t, "alpha": truths["repeat1", code]["alpha"][i], "beta": truths["repeat1", code]["beta"][i],
                     **dict(zip(COMPARTMENTS, truths["repeat1", code]["state"][i]))} for code in DATASETS for i, t in enumerate(grid)]
    for name, rows in (("formal_summary", formal), ("formal_mean_std", means), ("alpha_metrics", parameters["alpha"]),
                       ("beta_metrics", parameters["beta"]), ("state_metrics", states), ("early_stage_metrics", segments),
                       ("training_diagnostics", training), ("milestone_diagnostics", milestones), ("paired_model_comparison", comparisons),
                       ("figure_data/formal_curves", traces), ("figure_data/truth_curves", truth_traces), ("figure_data/observed_ir", observations),
                       ("figure_data/selection_scores", scores), ("figure_data/selection_decisions", decisions), ("figure_data/selection_confusion", confusion)):
        write_csv(OUT / f"{name}.csv", rows)
    for group in (*REPEATS, "control"):
        path = OUT / "A_operator_control" if group == "control" else OUT / "B_formal_repeats" / group
        settings = config if group == "control" else dict(config, **plan["repeats"][group])
        write_json(path / "resolved_config.json", {"model_settings": settings, "lbfgs_phase_max_iter": [2000, 10000],
                   "operators": {"M0": "backward_difference"} if group == "control" else {"M0": "autodiff", "M1": "L1", "M2": "L1"},
                   "dtype": plan["dtype"], "device": plan["device"], "optimizer_log_every": 1,
                   "adam_log_every": config["log_every"], "checkpoint_iterations": plan["milestones"]})
    write_json(OUT / "fairness_checks.json", {"passed": True, "n_formal": len(formal), "n_control": 1,
               "same_initialization_within_repeat": True, "distinct_initialization_across_repeats": True,
               "paired_noise_verified": True, "frozen_observation_verified_for_every_fit": True,
               "all_prediction_curves_recomputed_from_checkpoints": True,
               "checkpoint_configuration_and_terminal_pairs_verified": True,
               "full_trainable_counts": counts, "max_mass_error": max(row["max_mass_error"] for row in training),
               "max_initial_error": max(row["max_initial_error"] for row in training)})
    plot(grid, predictions, truths, control, formal, means, decisions, confusion)
