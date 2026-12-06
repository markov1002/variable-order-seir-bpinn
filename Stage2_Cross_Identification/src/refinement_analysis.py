import csv
import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
import torch

from scripts.summarize import archive, load_dataset
from .caputo import CaputoL1
from .dynamics import rhs
from .io import DATA, DATASETS, EXPERIMENTS, RESULTS, read_json, write_csv, write_json
from .metrics import COMPARTMENTS, alpha_metrics, beta_metrics, correlation, rmse, state_metrics
from .refinement import A, B, C, CONFIG, OUT


SEGMENTS = (("0_10", 0, 10), ("0_20", 0, 20), ("0_30", 0, 30), ("20_30", 20, 30),
            ("30_90", 30, 90), ("90_120", 90, 120), ("20_120", 20, 120))
NESTED_KEYS = ("D0_M1_to_M2", "D1_M1_to_M2")


def mask(time, left, right):
    return (time >= left) & ((time <= right) if right == 120 else (time < right))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def decide_nesting():
    config = read_json(CONFIG)
    manifest = read_json(DATA / "frozen_manifest.json")
    reasons = []
    for key in NESTED_KEYS:
        dataset = key[:2]
        mapped = read_json(B / key / "mapping_validation.json")
        prediction = archive(A / f"{dataset}_M2" / "predictions.npz")
        truth = load_dataset(dataset, prediction["time"], manifest)
        delta = prediction["alpha"] - truth["alpha"]
        early = rmse(delta[mask(prediction["time"], 0, 20)])
        endpoint = float(abs(delta[0]))
        diag = read_json(A / f"{dataset}_M2" / "diagnostics.json")
        gap = diag["selected"]["total"] - mapped["mapped_M2_total"]
        reasons.append({"data": dataset, "alpha_early_rmse": early, "alpha_initial_abs_error": endpoint,
                        "A_stop_reason": diag["stop_reason"], "A_gradient_inf": diag["selected"]["grad_inf"],
                        "A_M2_minus_mapped_M2_objective": gap,
                        "material_early_deviation": early >= 0.01 or endpoint >= 0.02})
    trigger = any(row["material_early_deviation"] for row in reasons)
    for row in reasons:
        row["paired_path_test_triggered"] = trigger
    decision = {"run_both": trigger, "rule": "Run both if at least one A series has alpha [0,20) RMSE >= 0.01 or alpha day-0 absolute error >= 0.02",
                "thresholds": {"alpha_early_rmse": 0.01, "alpha_initial_abs_error": 0.02}, "groups": reasons,
                "original_optimizer_tolerance_grad": config["lbfgs"]["tolerance_grad"],
                "role": "Descriptive decision on running B only, never on choosing checkpoints or stopping training"}
    write_json(B / "decision.json", decision)
    write_json(OUT / "nesting_validation.json", {"passed": True, "groups": [read_json(B / key / "mapping_validation.json") for key in NESTED_KEYS],
                                                "decision": decision})
    print(f"Nested optimization triggered: {trigger}; {reasons}", flush=True)
    return trigger


def operator_diagnostics():
    torch.set_num_threads(1)
    config = read_json(CONFIG)
    raw = archive(DATA / "evaluation" / "D0.npz")
    time, state, beta = (raw[k] for k in ("time", "state", "beta"))
    continuous = rhs(state, beta, config["sigma"], config["gamma"], np.stack)
    trajectory = CubicHermiteSpline(time, state, continuous, extrapolate=False)
    independent = CubicSpline(time, state, extrapolate=False)
    beta_curve = CubicSpline(time, beta, extrapolate=False)
    holdout = CubicHermiteSpline(time[::2], state[::2], continuous[::2], extrapolate=False)
    holdout_error = np.abs(holdout(time[1::2]) - state[1::2]).max(axis=0)
    if float(holdout_error.max()) > 1e-9:
        raise ValueError("Fine-grid holdout interpolation error above 1e-9")
    specs = (("Backward", None), ("L1_0.99981", 0.99981), ("L1_0.999999", 0.999999))
    deriv_rows, beta_rows, metric_rows, interpolation_rows = [], [], [], []
    base = archive(RESULTS / "D0_M1" / "predictions.npz")
    refined_path = A / "D0_M1" / "predictions.npz"
    refined = archive(refined_path) if refined_path.exists() else None
    comparison = []
    for step in (0.25, 0.125, 0.0625):
        t = np.arange(0, config["end"] + step, step)
        x, b = trajectory(t), beta_curve(t)
        xs = independent(t)
        dt = t[1:]
        expected = rhs(x[1:], b[1:], config["sigma"], config["gamma"], np.stack)
        denominator = x[1:, 0] * x[1:, 2]
        valid = np.isfinite(denominator) & (denominator >= 1e-8)
        if not np.any(valid):
            raise ValueError("No stable S·I denominators")
        exact_beta = -expected[valid, 0] / denominator[valid]
        backward = np.diff(x, axis=0) / step
        exact_gap = expected - backward
        np.testing.assert_allclose(exact_beta, b[1:][valid], rtol=1e-14, atol=1e-14)
        for k in np.flatnonzero(valid):
            beta_rows.append({"step": step, "method": "Continuous", "time": dt[k], "true_beta": b[k+1],
                              "implied_beta": -expected[k, 0] / denominator[k], "denominator_SI": denominator[k], "error": 0.})
        for n, t_now in enumerate(dt):
            for k, name in enumerate(COMPARTMENTS):
                deriv_rows.append({"step": step, "method": "Continuous", "time": t_now, "compartment": name,
                                   "continuous_derivative": expected[n, k], "derivative": expected[n, k],
                                   "absolute_error": 0., "residual": 0., "gap_to_backward": exact_gap[n, k]})
        interpolation_rows.append({"step": step, "hermite_vs_cubic_max": float(np.max(np.abs(x - xs))),
                                   "backward_interpolation_effect_max": float(np.max(np.abs(backward - np.diff(xs, axis=0) / step))),
                                   "denominator_min": float(denominator[valid].min()), "denominator_inverse_max": float((1 / denominator[valid]).max()),
                                   "denominator_excluded": int((~valid).sum())})
        l1 = CaputoL1(len(dt), step)
        for method, order in specs:
            estimate = backward if order is None else l1(torch.from_numpy(x), torch.tensor(order, dtype=torch.float64)).numpy()
            residual = estimate - expected
            difference = estimate - backward
            implied = np.full(len(dt), np.nan)
            implied[valid] = -estimate[valid, 0] / denominator[valid]
            beta_error = implied - b[1:]
            for n, t_now in enumerate(dt):
                for k, name in enumerate(COMPARTMENTS):
                    deriv_rows.append({"step": step, "method": method, "time": t_now, "compartment": name,
                                       "continuous_derivative": expected[n, k], "derivative": estimate[n, k],
                                       "absolute_error": abs(residual[n, k]), "residual": residual[n, k], "gap_to_backward": difference[n, k]})
                if valid[n]:
                    beta_rows.append({"step": step, "method": method, "time": t_now, "true_beta": b[n+1],
                                      "implied_beta": implied[n], "denominator_SI": denominator[n], "error": beta_error[n]})
            for segment, left, right in (("all", 0, 120), *SEGMENTS):
                group = mask(dt, left, right)
                beta_group = group & valid
                for i, name in enumerate((*COMPARTMENTS, "combined")):
                    values = residual[group] if name == "combined" else residual[group, i]
                    gaps = difference[group] if name == "combined" else difference[group, i]
                    row = {"step": step, "method": method, "order": order, "segment": segment, "compartment": name,
                           "n": int(group.sum()), "derivative_rmse": rmse(values), "physical_residual_rmse": rmse(values),
                           "signed_residual_mean": float(values.mean()), "gap_to_backward_rmse": rmse(gaps),
                           "max_abs_derivative_error": float(abs(values).max())}
                    if name == "S":
                        error = beta_error[beta_group]
                        row.update(beta_implied_rmse=rmse(error), beta_implied_bias=float(error.mean()),
                                   beta_implied_max_abs=float(abs(error).max()), beta_positive_error_fraction=float(np.mean(error > 0)))
                    metric_rows.append(row)
                if step == 0.25 and order == 0.99981:
                    for label, pred in (("original", base), ("refined", refined)):
                        if pred is None:
                            continue
                        observed_error = (pred["beta"][1:] - b[1:])[beta_group]
                        operator_error = beta_error[beta_group]
                        comparison.append({"version": label, "segment": segment, "n": int(beta_group.sum()),
                                           "operator_rmse": rmse(operator_error), "inferred_rmse": rmse(observed_error),
                                           "operator_to_inferred_rmse": rmse(operator_error) / rmse(observed_error),
                                           "operator_bias": float(operator_error.mean()), "inferred_bias": float(observed_error.mean()),
                                           "error_shape_pearson": correlation(operator_error, observed_error)})
    write_csv(OUT / "operator_diagnostics.csv", metric_rows)
    write_csv(C / "interpolation_validation.csv", interpolation_rows)
    write_csv(C / "D0_M1_error_comparison.csv", comparison)
    write_json(C / "method.json", {"frozen_grid_days": float(raw["step"]), "state_interpolant": "cubic Hermite using frozen SEIR RHS slopes",
                                   "comparison_interpolant": "not-a-knot cubic spline", "beta_interpolant": "not-a-knot cubic spline",
                                   "holdout_max_abs_by_compartment": dict(zip(COMPARTMENTS, holdout_error.tolist())),
                                   "min_valid_SI": 1e-8, "initial_included_in_derivatives": False,
                                   "continuous_rhs": "frozen beta applied to evaluated states", "order_one_limit": "backward difference"})
    write_csv(OUT / "figure_data" / "operator_derivative_curves.csv", deriv_rows)
    write_csv(OUT / "figure_data" / "operator_implied_beta.csv", beta_rows)
    print("C: completed frozen D0 operator evaluation", flush=True)


def metrics(pred, truth, config):
    t = pred["time"]
    alpha = alpha_metrics(t, pred["alpha"], truth["alpha"])
    if np.ptp(pred["alpha"]) <= 1e-14:
        alpha["std"] = 0.
    alpha.update(initial=float(pred["alpha"][0]), total_variation=float(np.abs(np.diff(pred["alpha"])).sum()))
    beta = beta_metrics(t, pred["beta"], truth["beta"])
    beta["initial"] = float(pred["beta"][0])
    early = {}
    for k in ("alpha", "beta"):
        error = pred[k] - truth[k]
        for label, lo, hi in SEGMENTS:
            residual = error[mask(t, lo, hi)]
            early[k, label] = {"rmse": rmse(residual), "signed_mean_error": float(residual.mean()), "mae": float(abs(residual).mean())}
    states = state_metrics(pred["state"], truth["state"], truth["observed_ir"], truth["obs_idx"], config["population"])
    state = {(row["compartment"], row["scope"]): {k: v for k, v in row.items() if k not in ("compartment", "scope", "n")}
             for row in states}
    residual = {f"raw_residual_{name}": rmse(arr) for name, arr in zip(COMPARTMENTS, pred["residual"].T)}
    residual["raw_residual_rmse"] = rmse(pred["residual"])
    return {"alpha": alpha, "beta": beta, "early": early, "state": state, "residual": residual}


def change(metric, before, after):
    if before is None or after is None:
        return {"delta": None, "relative_change_pct": None, "relative_improvement_pct": None}
    delta = after - before
    relative = None if before == 0 else 100 * delta / abs(before)
    if metric == "pearson":
        improvement = relative
    elif "signed" in metric or "bias" in metric:
        improvement = None if before == 0 else 100 * (abs(before) - abs(after)) / abs(before)
    elif any(label in metric for label in ("rmse", "mae", "relative_l2", "residual", "grad_", "penalty", "loss")) or metric in ("total", "obs", "phys", "reg", "reg_beta", "reg_alpha"):
        improvement = None if relative is None else -relative
    else:
        improvement = None
    return {"delta": delta, "relative_change_pct": relative, "relative_improvement_pct": improvement}


def metric_comparison(output, info, before, after):
    for k in dict.fromkeys([*before, *after]):
        v0, v1 = before.get(k), after.get(k)
        output.append({**info, "metric": k, "before": v0, "after": v1, **change(k, v0, v1)})


def diagnostics_fields(raw, metrics_, phase):
    stats = raw["final"] if phase == "original" else raw["selected"]
    added = 0. if phase == "original" else raw["runtime_seconds"]
    historical = raw["runtime_seconds"] if phase == "original" else raw["recovery"].get("historical_runtime_seconds", 0.)
    return {**stats, "reg_alpha": stats["penalty_alpha"] * 0.001, "reg_beta": stats["penalty_beta"] * 0.001,
            **metrics_["residual"], "iterations": raw["lbfgs_iterations"] if phase == "original" else raw["iteration"],
            "function_evaluations": raw["lbfgs_evals"], "runtime_seconds": historical + added, "added_runtime_seconds": added,
            "invalid_trials": raw.get("lbfgs_invalid_trials", raw.get("invalid_trials", 0)),
            "wolfe_fallbacks": raw.get("lbfgs_wolfe_fallbacks", raw.get("wolfe_fallbacks", 0)),
            **{f"terminal_{k}": x for k, x in raw["terminal"].items()}}


def optimizer_history(folder, config):
    history = {int(row["step"]): row for row in read_rows(folder / "training_log.csv")}
    curve_rows, advice = [], []
    prior = None
    for node in sorted((folder / "milestones").iterdir()):
        decision = read_json(node / "diagnostics.json")
        curves = archive(node / "predictions.npz")
        step = int(node.name)
        relative = {}
        for window in (500, 1000):
            reference = history.get(step - window)
            relative[f"objective_relative_drop_{window}"] = None if reference is None else (
                (float(reference["total"]) - decision["total"]) / max(abs(float(reference["total"])), 1e-30))
        row = {"experiment": folder.name, **decision, **relative}
        if prior:
            old_step, old = prior
            da, db = (curves[k] - old[k] for k in ("alpha", "beta"))
            rb = rmse(db) / max(rmse(old["beta"]), 1e-30)
            row.update(previous_iteration=old_step, alpha_change_rmse=rmse(da), alpha_change_max=float(abs(da).max()),
                       beta_change_rmse=rmse(db), beta_change_max=float(abs(db).max()), beta_change_relative_rms=rb)
            flat = all(value is not None and abs(value) < 1e-4 for value in relative.values())
            drift = rmse(da) >= 1e-3 or rb >= 0.01
            adequate = decision["stop_reason"] and decision["stop_reason"] not in ("maximum_iterations", "line_search_stalled")
            row["diagnostic"] = ("original_stop_tolerance" if adequate else "low_objective_change_with_parameter_drift" if flat and drift else
                                 "plateau_without_optimizer_convergence" if flat else "objective_still_changes")
        advice.append(row)
        for i, t in enumerate(curves["time"]):
            curve_rows.append({"experiment": folder.name, "iteration": step, "time": t, "alpha": curves["alpha"][i],
                               "beta": curves["beta"][i], **dict(zip(COMPARTMENTS, curves["state"][i]))})
        prior = step, curves
    return advice, curve_rows, list(history.values())


def summarize():
    from .refinement_figures import plot
    from .refinement_report import report

    config = read_json(CONFIG)
    manifest = read_json(DATA / "frozen_manifest.json")
    nesting = read_json(OUT / "nesting_validation.json")
    params_alpha, params_beta, states, early, optim, summaries = [], [], [], [], [], []
    curves, milestones, milestone_curves, history, node_comparisons = [], [], [], [], []
    result = {}

    def compare(key, tag, source, target, truth, before, after):
        info = {"experiment": key, "comparison": tag, "data": key[:2]}
        v0, v1 = metrics(before, truth, config), metrics(after, truth, config)
        row = dict(info)
        for param, dest in (("alpha", params_alpha), ("beta", params_beta)):
            metric_comparison(dest, info, v0[param], v1[param])
            left, right = v0[param]["rmse"], v1[param]["rmse"]
            row.update({f"{param}_rmse_before": left, f"{param}_rmse_after": right,
                        f"{param}_rmse_improvement_pct": change("rmse", left, right)["relative_improvement_pct"]})
        for param, label in v0["early"]:
            metric_comparison(early, {**info, "parameter": param, "segment": label}, v0["early"][param, label], v1["early"][param, label])
        for name, scope in v0["state"]:
            metric_comparison(states, {**info, "compartment": name, "scope": scope}, v0["state"][name, scope], v1["state"][name, scope])
        field0, field1 = source["fields"], target["fields"]
        metric_comparison(optim, info, field0, field1)
        row.update(total_before=field0["total"], total_after=field1["total"],
                   total_improvement_pct=change("total", field0["total"], field1["total"])["relative_improvement_pct"],
                   status=target["diag"]["status"], stop_reason=target["diag"]["stop_reason"],
                   iteration=target["diag"]["iteration"], function_evaluations=target["diag"]["lbfgs_evals"],
                   added_runtime_seconds=target["diag"]["runtime_seconds"])
        summaries.append(row)

    for key in EXPERIMENTS + (NESTED_KEYS if nesting["decision"]["run_both"] else ()):
        nested = key in NESTED_KEYS
        data = key[:2]
        original_key = f"{data}_M2" if nested else key
        folder = (B if nested else A) / key
        final = archive(folder / "predictions.npz")
        t = final["time"]
        truth = load_dataset(data, t, manifest)
        old = archive(RESULTS / original_key / "predictions.npz")
        original_d = read_json(RESULTS / original_key / "diagnostics.json")
        diag = read_json(folder / "diagnostics.json")
        selected = metrics(final, truth, config)
        original_metric = metrics(old, truth, config)
        from_old = {"diag": original_d, "fields": diagnostics_fields(original_d, original_metric, "original")}
        to_new = {"diag": diag, "fields": diagnostics_fields(diag, selected, "refinement")}
        compare(key, "B_vs_original_M2" if nested else "A_vs_original", from_old, to_new, truth, old, final)
        cases = {"True": truth, "Original": old, "Refined": final}
        if nested:
            mapped = archive(folder / "milestones" / "00000" / "predictions.npz")
            path = A / original_key
            previous = archive(path / "predictions.npz")
            previous_d = read_json(path / "diagnostics.json")
            mapped_d = read_json(folder / "milestones" / "00000" / "diagnostics.json")
            mapped_fields = {k: mapped_d[k] for k in ("total", "obs", "phys", "reg", "penalty_alpha", "penalty_beta", "grad_inf", "grad_l2", "reg_alpha", "reg_beta")}
            mapped_fields.update(metrics(mapped, truth, config)["residual"], iterations=0, function_evaluations=1, runtime_seconds=0.)
            compare(key, "B_vs_A_M2", {"fields": diagnostics_fields(previous_d, metrics(previous, truth, config), "refinement")}, to_new, truth, previous, final)
            compare(key, "B_vs_mapped_start", {"fields": mapped_fields}, to_new, truth, mapped, final)
            cases.update({"A continuation": previous, "Mapped M1": mapped})
        for label, source in cases.items():
            for i, ti in enumerate(t):
                curves.append({"experiment": key, "version": label, "time": ti, "alpha": source["alpha"][i], "beta": source["beta"][i],
                               **dict(zip(COMPARTMENTS, source["state"][i]))})
        points, shapes, log = optimizer_history(folder, config)
        milestones.extend(points)
        milestone_curves.extend(shapes)
        history.extend({"experiment": key, **item} for item in log)
        for node in sorted((folder / "milestones").iterdir()):
            p = archive(node / "predictions.npz")
            node_m = metrics(p, truth, config)
            for param in ("alpha", "beta"):
                metric_comparison(node_comparisons, {"experiment": key, "iteration": int(node.name), "parameter": param}, original_metric[param], node_m[param])
        result[key] = {"truth": truth, "cases": cases, "diagnostics": diag, "metrics": selected, "baseline_metrics": original_metric,
                       "platform": points[-1], "time": t}

    for name, rows in (("refinement_summary", summaries), ("alpha_metrics_comparison", params_alpha), ("beta_metrics_comparison", params_beta),
                       ("state_metrics_comparison", states), ("early_stage_metrics", early), ("optimization_diagnostics", optim),
                       ("milestone_diagnostics", milestones), ("milestone_param_metrics", node_comparisons), ("figure_data/model_comparison_curves", curves),
                       ("figure_data/milestone_curves", milestone_curves), ("figure_data/optimizer_history", history)):
        write_csv(OUT / f"{name}.csv", rows)
    plot(result, summaries, history)
    report(result, summaries, nesting)
    print(f"Refinement report and plots written to {OUT}", flush=True)
