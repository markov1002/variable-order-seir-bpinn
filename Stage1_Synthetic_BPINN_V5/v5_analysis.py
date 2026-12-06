import csv
import json
import math

import arviz as az
import numpy as np
import torch

from spline_frac_seir_bpinn_v5 import ROOT, SEEDS, check_chain, load_group, read_json, v4
from v5_core import TERM_KEYS


SEGMENTS = (*v4.SEGS, (0, 20), (20, 120))
COMP = tuple(v4.COMP)


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def csv_write(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.DictWriter(file, columns)
        w.writeheader()
        w.writerows(rows)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def subgrid(t, left, right):
    return (t >= left) & ((t <= right) if right == 120 else (t < right))


def interval(draws, truth, time):
    metrics, v4_band = v4.interval_metrics(draws, truth, time)
    lo, hi, ave = (v4_band[key] for key in ("lo", "hi", "mean"))
    diff = ave-truth
    widths = hi-lo
    metrics.update(mae=float(np.abs(diff).mean()), relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(truth)),
                   width_median=float(np.median(widths)), width_min=float(widths.min()), width_max=float(widths.max()))
    return metrics, dict(**v4_band, sd=draws.std(axis=0, ddof=1), contains=(truth >= lo) & (truth <= hi), truth=truth)


def diag_scalar(a, structural=False):
    result = {"rank_rhat": None, "rank_split_rhat": None, "folded_rhat": None, "bulk_ess": None, "tail_ess": None,
              "mcse_mean": None, "structural_constant": structural, "constant_within_chain": bool(np.any(np.ptp(a, axis=1) == 0))}
    if not structural and not result["constant_within_chain"]:
        for label, function in (
            ("rank_split_rhat", lambda: az.rhat(a, method="z_scale")),
            ("folded_rhat", lambda: az.rhat(a, method="folded")),
            ("bulk_ess", lambda: az.ess(a, method="bulk")),
            ("tail_ess", lambda: az.ess(a, method="tail", prob=(0.05, 0.95))),
            ("mcse_mean", lambda: az.mcse(a, method="mean")),
        ):
            value = float(function())
            result[label] = value if math.isfinite(value) else None
        r, f = result["rank_split_rhat"], result["folded_rhat"]
        if r is not None and f is not None:
            result["rank_rhat"] = max(r, f)
    return result


def efficiency(row, total_calls, formal_calls, wall):
    for key in ("bulk_ess", "tail_ess"):
        value = row[key]
        row[f"{key}_per_1000_calls"] = None if value is None else 1000*value/total_calls
        row[f"{key}_per_1000_formal_calls"] = None if value is None else 1000*value/formal_calls
        row[f"{key}_per_wall_second"] = None if value is None else value/wall


def diag_group(rows):
    active = [row for row in rows if not row["structural_constant"]]
    out = {"n": len(rows), "active": len(active), "structural_constants": len(rows)-len(active)}
    for key, short, extract in (("rank_rhat", "rhat", max), ("folded_rhat", "folded", max), ("bulk_ess", "bulk", min),
                                 ("tail_ess", "tail", min), ("mcse_mean", "mcse", max)):
        a = [row[key] for row in active if row[key] is not None]
        out.update({f"{short}_worst": extract(a) if a else None, f"{short}_median": float(np.median(a)) if a else None})
    for key, bad in (("rank_rhat", lambda x: x > 1.01), ("bulk_ess", lambda x: x < 400), ("tail_ess", lambda x: x < 400)):
        out[f"{key}_outside_threshold"] = sum(r[key] is None or bad(r[key]) for r in active)
    out["invalid"] = sum(any(r[k] is None for k in ("rank_rhat", "bulk_ess", "tail_ess")) for r in active)
    out["passed"] = not any(out[f"{k}_outside_threshold"] for k in ("rank_rhat", "bulk_ess", "tail_ess"))
    return out


def collect(experiment, last, rep):
    chains = []
    for chain in range(len(SEEDS)):
        path = experiment.path / "chains" / f"chain_{chain}.npz"
        check_chain(experiment, path, chain)
        record = arrays(path)
        raw = torch.from_numpy(record["theta"])
        expected = rep.to_centered(torch.from_numpy(record["z"]))
        torch.testing.assert_close(raw, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(record["inv_mass"], np.ones(161))
        if (not np.isfinite(record["energy"]).all() or
                int(record["total_calls"]) != int(record["setup_calls"]) + int(record["potential_calls"].sum())):
            raise ValueError(f"Nonfinite samples or call account mismatch: chain {chain}")
        chains.append(record)
    if len({c["initial_z"].tobytes() for c in chains}) != len(chains):
        raise ValueError("Chains have identical initial coordinates")
    return chains


def trace_rows(chains):
    by_step, by_chain = [], []
    exclude = {"theta", "z", "initial_z", "initial_theta", "inv_mass"}
    for i, chain in enumerate(chains):
        for stage_id, stage in ((0, "warmup"), (1, "sampling")):
            s = chain["stage"] == stage_id
            calls = chain["potential_calls"][s]
            energy = chain["energy"][s]
            by_chain.append({"chain": i, "seed": int(chain["seed"]), "stage": stage, "draws": int(s.sum()),
                             "divergences": int(chain["divergence"][s].sum()), "init_radius": float(np.linalg.norm(chain["initial_z"])),
                             "initial_step_size": float(chain["initial_step"]), "step_size_min": float(chain["step_used"][s].min()),
                             "step_size_max": float(chain["step_used"][s].max()), "step_size_mean": float(chain["step_used"][s].mean()),
                             "final_step_size": float(chain["step_next"][s][-1]), "acceptance_probability": float(chain["acceptance_probability"][s].mean()),
                             "actual_state_update_rate": float(chain["actual_state_update"][s].mean()),
                             "tree_depth_median": float(np.median(chain["attempted_tree_depth"][s])),
                             "tree_depth_max": int(chain["attempted_tree_depth"][s].max()), "tree_depth_cap_fraction": float((chain["attempted_tree_depth"][s] == 9).mean()),
                             "mean_potential_calls": float(calls.mean()), "potential_calls_max": int(calls.max()),
                             "stage_potential_calls": int(calls.sum()), "setup_potential_calls": int(chain["setup_calls"]),
                             "budget_exhausted_fraction": float((calls == 511).mean()), "elapsed_seconds": float(chain["wall_seconds"]),
                             "ebfmi": float(az.bfmi(energy)[0]), "theta_jump_median": float(np.median(chain["theta_jump"][s])),
                             "alpha_jump_median": float(np.median(chain["alpha_jump_rmse"][s])),
                             "beta_jump_median": float(np.median(chain["beta_jump_rmse"][s]))})
        for j, s in enumerate(chain["stage"]):
            row = {"chain": i, "iteration": j+1, "phase": "sampling" if s else "warmup"}
            for key, value in chain.items():
                if key not in exclude and value.shape == chain["stage"].shape:
                    row[key] = value[j].item()
            by_step.append(row)
    return by_step, by_chain


def drift_checks(chains, alpha, beta, t):
    from scipy.stats import spearmanr

    points = [int(np.argmin(abs(t-h))) for h in (0, 10, 20, 60, 100, 120)]
    rows = []
    for i, chain in enumerate(chains):
        s = chain["stage"] == 1
        series = {"log_total": chain["log_total"][s], "white_radius": chain["z_radius"][s],
                  **{f"log_{term}": chain[f"log_{term}"][s] for term in TERM_KEYS[1:]}}
        for key, draw in (("alpha", alpha), ("beta", beta)):
            series.update({f"{key}_day_{t[j]:g}": draw[i, :, j] for j in points})
        for key, a in series.items():
            sd = a.std(ddof=1)
            mid = len(a) // 2
            delta = float(a[mid:].mean()-a[:mid].mean())
            rho = float(spearmanr(np.arange(len(a)), a).statistic) if sd else None
            rel = delta/sd if sd else None
            rows.append(dict(chain=i, series=key, first_half=float(a[:mid].mean()), second_half=float(a[mid:].mean()),
                             half_shift=delta, half_shift_over_sd=rel, spearman_with_iteration=rho,
                             marked_trend=bool(sd and abs(rel) >= 0.75 and abs(rho) >= 0.4)))
    return rows


def summarize(experiment):
    from v5_figures import plot_all

    out = experiment.path
    last, data, rep = load_group(experiment)
    chains = collect(experiment, last, rep)
    n = experiment.samples
    t, days = last.model.t_eval, data["t_obs"]
    times = [read_json(out/"chains"/f"chain_{i}_runtime.json") for i in range(4)]
    wall = max(c["finished_unix"] for c in times) - min(c["started_unix"] for c in times)
    calls = sum(int(c["total_calls"]) for c in chains)
    formal_calls = sum(int(c["potential_calls"][c["stage"] == 1].sum()) for c in chains)
    theta, z = (np.stack([c[k] for c in chains]) for k in ("theta", "z"))
    with torch.no_grad():
        raw = torch.from_numpy(theta.reshape(-1, 161))
        alpha, beta, state, day_state, p = (o.numpy() for o in last.predict(raw))
        net, gate, _, _ = raw.split(last.splits, dim=-1)
        collocation_state = last.state(net, gate, last.col).numpy()
    truths = {"alpha": v4.alpha_true_fn(t, last.model.cfg.alpha_profile), "beta": v4.beta_true_fn(t)}
    truths.update({name: np.interp(t, data["t_fine"], data["u_fine"][:, j]) for j, name in enumerate(COMP)})
    draws = {"alpha": alpha.reshape(4, n, -1), "beta": beta.reshape(4, n, -1)}
    draws.update({name: state[..., j].reshape(4, n, -1) for j, name in enumerate(COMP)})
    state_grids = (state, day_state, collocation_state)
    constraint = dict(all_nonnegative=all(x.min() >= 0 for x in state_grids),
                      max_mass_error=float(max(abs(x.sum(-1)-1).max() for x in state_grids)),
                      initial_max_absolute_error=float(max(abs(x[:,0]-last.model.u0_fixed.numpy()).max() for x in state_grids)))
    if not constraint["all_nonnegative"] or constraint["max_mass_error"] > 1e-14 or constraint["initial_max_absolute_error"] != 0:
        raise ValueError("State constraints failed on formal draws")
    term_draws = {term: np.stack([c[f"log_{term}"][c["stage"] == 1] for c in chains]) for term in TERM_KEYS}
    v4.atomic_npz(out / "joint_posterior_samples.npz", chains=np.arange(4), seeds=np.array(SEEDS), z=z, theta=theta,
                  state=state.reshape(4,n,len(t),4), daily_state=day_state.reshape(4,n,len(days),4), alpha=draws["alpha"], beta=draws["beta"],
                  p=p.reshape(4,n), logpost=np.stack(list(term_draws.values()), -1), term_names=np.array(TERM_KEYS),
                  time=t, observation_time=days, free_indices=last.free.numpy(), fixed_hidden=last.map_full[last.fixed].numpy())
    traces, sampler = trace_rows(chains)
    function_rows, parameter_rows, log_diag = [], [], []
    diagnostics = {}
    for key, x in draws.items():
        group = []
        for j, time in enumerate(t):
            row = {"group": key, "time": time, **diag_scalar(x[..., j], structural=key in COMP and j == 0)}
            efficiency(row, calls, formal_calls, wall)
            group.append(row)
        diagnostics[key] = diag_group(group)
        for keyname, operation in (("rank_rhat", max), ("bulk_ess", min), ("tail_ess", min)):
            eligible = [r for r in group if r[keyname] is not None]
            diagnostics[key][f"{keyname}_worst_day"] = operation(eligible, key=lambda r: r[keyname])["time"] if eligible else None
        function_rows.extend(group)
    offset = 0
    for block, indices in last.blocks.items():
        blockrows = []
        group_name = f"param_{block}"
        for j, original in enumerate(indices.tolist()):
            row = {"group": group_name, "free_index": offset+j, "v4_index": original, **diag_scalar(theta[..., offset+j])}
            efficiency(row, calls, formal_calls, wall)
            blockrows.append(row)
        diagnostics[group_name] = diag_group(blockrows)
        parameter_rows.extend(blockrows)
        offset += len(indices)
    diagnostics["all_free"] = diag_group(parameter_rows)
    for term, values in term_draws.items():
        row = {"term": term, **diag_scalar(values)}
        efficiency(row, calls, formal_calls, wall)
        log_diag.append(row)
    formal = [row for row in sampler if row["stage"] == "sampling"]
    for row in formal:
        i = row["chain"]
        for name in ("alpha", "beta"):
            ess = [float(az.ess(draws[name][i, :, j][None, :], method="bulk")) for j in range(len(t))]
            row[f"{name}_min_single_chain_bulk_ess"] = min(ess)
            row[f"{name}_ess_per_total_wall_second"] = min(ess)/row["elapsed_seconds"]
            row[f"{name}_ess_per_1000_formal_calls"] = 1000*min(ess)/row["stage_potential_calls"]
    drift = drift_checks(chains, draws["alpha"], draws["beta"], t)
    chart, bands, segments, correlation = {}, {}, [], []
    for name, truth in truths.items():
        draw = draws[name].reshape(-1, len(t))
        metrics, band = interval(draw, truth, t)
        chart[name], bands[name] = metrics, band
        if name in COMP:
            chart[name].update(rmse_people=metrics["rmse"]*last.model.cfg.N, mae_people=metrics["mae"]*last.model.cfg.N,
                               width_people=metrics["width"]*last.model.cfg.N)
        for start, end in SEGMENTS:
            s = subgrid(t, start, end)
            segments.append(dict(parameter=name, start=start, end=end, n=int(s.sum()),
                                 rmse=rms(band["mean"][s]-truth[s]), inclusion=float(band["contains"][s].mean()),
                                 mean_width=float((band["hi"][s]-band["lo"][s]).mean())))
    ca, cb = (draws[k].reshape(-1, len(t)) for k in ("alpha", "beta"))
    corr = np.array([np.corrcoef(x,y)[0,1] for x,y in zip(ca.T,cb.T)])
    per_chain_corr = np.array([[np.corrcoef(a,b)[0,1] for a,b in zip(x.T,y.T)] for x,y in zip(draws["alpha"],draws["beta"])])
    corr_rows = [{"time": x, "pearson": y, **{f"chain_{i}": value for i,value in enumerate(per_chain_corr[:,j])}} for j,(x,y) in enumerate(zip(t,corr))]
    for start,end in SEGMENTS:
        sub = corr[subgrid(t,start,end)]
        correlation.append(dict(start=start,end=end,pearson_mean=float(sub.mean()), pearson_abs_mean=float(abs(sub).mean()),
                                pearson_min=float(sub.min()),pearson_max=float(sub.max())))
    predictive, predictive_metrics, predictive_draws = {}, {}, {}
    rng = np.random.default_rng(0)
    for name in ("I", "R"):
        j = COMP.index(name)
        y = data["y_obs"][:, j]
        pp = np.maximum(0, day_state[:, :, j] + rng.normal(size=day_state[:, :, j].shape)*data["sd_obs"][:,j])
        pp[:, 0] = day_state[:, 0, j]
        predictive_draws[name] = pp.reshape(4, n, len(days))
        lo, med, hi = np.percentile(pp, [2.5,50,97.5], axis=0)
        inside = (y >= lo) & (y <= hi)
        predictive[name] = dict(lo=lo, med=med, hi=hi, mean=pp.mean(0), sd=pp.std(0,ddof=1), truth=y, contains=inside)
        predictive_metrics[name] = dict(n=len(days)-1, coverage=float(inside[1:].mean()), width=float((hi-lo)[1:].mean()),
                                        width_people=float((hi-lo)[1:].mean()*last.model.cfg.N))

    divergences = sum(r["divergences"] for r in formal)
    gate_pass = all(diagnostics[k]["passed"] for k in ("all_free", "alpha", "beta", *COMP)) and divergences == 0
    strong_drift = sum(r["marked_trend"] for r in drift)
    exhausted = sum(r["budget_exhausted_fraction"] for r in formal)
    converged = bool(gate_pass and not strong_drift and exhausted == 0)
    summary = dict(experiment=experiment.name, stage=experiment.stage, formal_n=4*n,
                   samples_each=n, warmup_each=experiment.warmup, chains=4,
                   conditional_hidden_seed=experiment.config["sampling"]["hidden_map_seed"],
                   feature_sha256=experiment.config["feature_sha256"], geometry_sha256=experiment.config["geometry_sha256"],
                   config_sha256=experiment.signature,
                   interval_status="technical_test" if experiment.stage=="interface" else "conditional" if converged else "provisional",
                   convergence_passed=(converged if experiment.stage=="formal" else None),
                   diagnostic_thresholds_passed=gate_pass, marked_drift_count=strong_drift,
                   terms=chart, diagnostics=diagnostics, sampler=sampler, state_constraints=constraint, predictive=predictive_metrics,
                   correlation=correlation, wall_seconds=wall, total_calls=calls, formal_calls=formal_calls,
                   chain_runtime=times, arviz=az.__version__, diagnostics_targets=dict(rank_rhat_max=1.01, bulk_min=400, tail_min=400))
    summary["formal_successive_curve_rmse_median"] = {
        k:float(np.median(np.sqrt(np.mean(np.diff(draws[k],axis=1)**2,axis=2)))) for k in ("alpha","beta")
    }
    v4.atomic_json(out / "posterior_summary.json", summary)
    v4.atomic_npz(out / "posterior_summary.npz", time=t, days=days, correlation=corr, correlation_chain=per_chain_corr,
                  **{f"{k}_{name}": vec for k, row in bands.items() for name,vec in row.items()},
                  **{f"predictive_{k}_{name}": vec for k,row in predictive.items() for name,vec in row.items()})
    v4.atomic_npz(out / "predictive_samples.npz", days=days, predictive_seed=0, **predictive_draws)
    for name, rows in (("parameter_metrics", [{"parameter": k, **chart[k]} for k in ("alpha","beta")]),
                       ("state_metrics", [{"compartment": k, **chart[k]} for k in COMP]),
                       ("predictive_metrics", [{"compartment": k, **m} for k,m in predictive_metrics.items()]),
                       ("early_stage_metrics", segments), ("sampling_diagnostics", sampler), ("sampling_trace", traces),
                       ("parameter_rhat_ess", parameter_rows), ("function_rhat_ess", function_rows), ("log_posterior_diagnostics", log_diag),
                       ("log_posterior_terms", [{k:v for k,v in r.items() if k in ("chain","iteration","phase","stage") or k.startswith("log_")} for r in traces]),
                       ("posterior_drift", drift), ("alpha_beta_correlation", corr_rows), ("correlation_by_segment", correlation)):
        csv_write(out / f"{name}.csv", rows)
    plot_all(out, t, days, bands, predictive, draws, p.reshape(4,n), theta, traces, function_rows, corr_rows, summary)
    print(f"Completed {experiment.name} evaluation ({experiment.stage}).", flush=True)
    return summary
