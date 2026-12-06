"""Check the four EqWeight MAP fits and export comparable numbers and figures."""
import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path

from run_m3 import INPUT, ROOT, TimeVaryingRemoval, digest, formal_model, gaussian_nll, write_csv, write_json
from src.fix1.diagnostics import autocorrelation
from src.fix1.model import column_derivatives
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import torch


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b, message):
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-9, err_msg=message)


def export_records(path, records):
    write_csv(path, [list(records[0])] + [[row[k] for k in records[0]] for row in records])


def collect(label, model, vector, archive):
    parts = model.unpack(vector)
    with torch.no_grad():
        pred = model.state(parts, model.t_obs_all)[:, 2:]
        sd = model.noise(parts, pred)
        nll = gaussian_nll(model.y_obs, pred[1:], sd[1:]).numpy()
        states = model.state(parts, model.t_col).numpy()
        beta = model.beta_B(parts["b"], model.basis(model.t_col, model.Kb)).numpy()
        alpha = model.alpha(parts, model.t_col).numpy()
        gamma = (model.gamma_values(parts, model.basis(model.t_col, model.Kg)).numpy()
                 if label == "M3" else np.full(len(alpha), model.gamma))
    physics = model.physical(parts, create_graph=False).detach().numpy()
    scaled = physics / model.denom.numpy()
    terms = {k: float(value.detach()) for k, value in model.terms(vector).items()}
    close(sum(terms.values()), archive["best_loss"], f"{label} MAP total")
    for name, expected in archive["loss_terms"].items():
        close(terms[name], expected, f"{label} {name}")

    counts = model.counts
    fit_people = pred.numpy() * model.cfg.N
    sd_people = sd.numpy() * model.cfg.N
    residual = counts - fit_people
    z = residual / sd_people
    close(nll.sum(), terms["observation"], f"{label} NLL accounting")
    close(beta.min(), archive["estimates"]["beta_min"], f"{label} beta min")
    close(beta.max(), archive["estimates"]["beta_max"], f"{label} beta max")
    assert all(np.isfinite(x).all() for x in (states, pred.numpy(), physics, nll, beta, alpha, gamma))
    assert states.min() >= 0.0 and gamma.min() > 0 and beta.min() > 0
    close(states.sum(1), 1.0, f"{label} mass")
    close(residual[0], 0.0, f"{label} hard condition I/R")
    summary = dict(model=label, scored_days=len(nll), obs_nll_population_fraction=float(nll.sum()),
                   obs_nll_people=float(nll.sum() + nll.size * np.log(model.cfg.N)),
                   beta_min=float(beta.min()), beta_max=float(beta.max()),
                   E0_people=archive["estimates"]["E0_people"],
                   eta_I=archive["estimates"]["eta_I"], eta_R=archive["estimates"]["eta_R"],
                   mass_max_abs=float(np.abs(states.sum(1) - 1).max()),
                   R_decreasing_collocation_intervals=archive["checks"]["R_decreases_dense"])
    for j, name in enumerate("IR"):
        obs = counts[1:, j]
        error = residual[1:, j]
        rmse = np.sqrt(np.mean(error**2))
        relative = np.linalg.norm(error) / np.linalg.norm(obs)
        raw_acf = autocorrelation(error, 1)
        standard_acf = autocorrelation(z[1:, j], 1)
        close(rmse, archive["observation"][name]["rmse_people"], f"{label} {name} RMSE")
        close(relative, archive["observation"][name]["relative_l2"], f"{label} {name} relative RMSE")
        close(standard_acf, archive["observation"][name]["standardized_acf_lag1"], f"{label} {name} ACF")
        summary.update({f"{name}_rmse_people": float(rmse), f"{name}_relative_rmse": float(relative),
                        f"{name}_acf1_raw": raw_acf, f"{name}_acf1_standardized": standard_acf,
                        f"{name}_nll_people": float(nll[:, j].sum() + len(nll) * np.log(model.cfg.N))})
    for j, name in enumerate("SEIR"):
        rmse = np.sqrt(np.mean(physics[:, j]**2))
        weighted = np.sqrt(np.average(physics[:, j]**2, weights=model.tau.numpy()))
        close(rmse, archive["physical"][name]["raw_rmse"], f"{label} {name} physics RMSE")
        summary.update({f"physics_{name}_rmse": float(rmse),
                        f"physics_{name}_normalized_rmse": float(np.sqrt(np.mean(scaled[:, j]**2))),
                        f"physics_{name}_time_weighted_rmse": float(weighted)})
    shared_terms = ("observation", "physics", "network_prior", "beta_prior", "gate_prior", "e0_prior", "noise_prior")
    objective = dict(model=label, total_map=sum(terms.values()), shared_terms_sum=sum(terms[k] for k in shared_terms),
                     **terms, **{k: 0.0 for k in ("gamma_level_prior", "gamma_smooth_prior") if k not in terms})
    opt = archive["optimization"]
    timing = dict(model=label, machine="local Windows CPU" if label == "M3" else "formal HPC archive",
                  **{k: opt[k] for k in ("adam_steps", "lbfgs_steps", "best_step", "elapsed_seconds", "termination",
                                        "converged", "final_grad_inf", "final_grad_l2", "lbfgs_function_evaluations",
                                        "lbfgs_internal_iterations")})
    return dict(summary=summary, objective=objective, timing=timing, states=states, beta=beta, alpha=alpha, gamma=gamma,
                fit=fit_people, sd=sd_people, residual=residual, z=z, nll=nll, physics=physics, scaled=scaled)


def check_m3_ode(model, vector, result):
    days = model.t_col[1:].detach().requires_grad_(True)
    states = model.state(model.unpack(vector), days)
    derivative = column_derivatives(states, days, create_graph=False).detach().numpy()
    s, e, i, _ = states.detach().numpy().T
    incidence = result["beta"][1:] * s * i
    latent_exit = model.sigma * e
    infectious_exit = result["gamma"][1:] * i
    explicit = derivative - np.stack((-incidence, incidence - latent_exit, latent_exit - infectious_exit,
                                       infectious_exit), axis=1)
    max_difference = float(np.max(np.abs(explicit - result["physics"])))
    assert max_difference < 1e-15
    return max_difference


def figures(results, t, d, counts, population, empirical_dates, empirical):
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    colors = {"M0": "#0072B2", "M1": "#E69F00", "M2": "#007C63", "M3": "#B43360"}
    styles = {"M0": "--", "M1": "-.", "M2": ":", "M3": "-"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "legend.fontsize": 8.5,
                        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                        "grid.alpha": 0.22, "axes.labelsize": 10})
    epoch = datetime.combine(d[0], datetime.min.time())
    mesh_dates = [epoch + timedelta(days=float(day)) for day in t]

    def save(fig, ax, name):
        ax[-1].set_xlabel("Date (2020)")
        ax[-1].xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
        ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax[-1].set_xlim(d[0], d[-1])
        fig.savefig(out / name, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def layout(n):
        fig, axes = plt.subplots(n, 1, sharex=True, figsize=(7.3, 2.75 if n == 1 else 4.8),
                                 squeeze=False, layout="constrained")
        return fig, axes[:, 0]

    def line(ax, x, y, model, label=None):
        ax.plot(x, y, styles[model], color=colors[model], linewidth=1.55, label=label or model)

    fig, axes = layout(2)
    for j, channel in enumerate(("Active infections, I", "Cumulative removals, R")):
        ax = axes[j]
        ax.scatter(d, counts[:, j] / 1e3, label="Observed", color="0.28", s=9, alpha=0.65, zorder=2)
        for key, row in results.items():
            vals = row["states"][:, 2 + j] * population / 1e3
            line(ax, mesh_dates, vals, key)
        ax.set_ylabel(f"{channel}\n(thousands)")
    axes[0].legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, borderaxespad=0)
    save(fig, axes, "01_IR_historical_fits.png")

    fig, axes = layout(1)
    for key, row in results.items():
        line(axes[0], mesh_dates, row["beta"], key)
    axes[0].set_ylabel(r"$\beta(t)$ (day$^{-1}$)")
    axes[0].legend(ncol=4, loc="upper right", frameon=False)
    save(fig, axes, "02_beta_trajectories.png")

    fig, axes = layout(1)
    axes[0].axhline(results["M0"]["gamma"][0], linewidth=1.15, linestyle="--", color="0.45",
                    label="Fixed reference (0.04/day)")
    axes[0].plot(empirical_dates, empirical, color="#426C8C", alpha=0.8, linewidth=0.85, marker=".",
                 markersize=2.4, label="Observed 7-day rate (window end)")
    line(axes[0], mesh_dates, results["M3"]["gamma"], "M3", r"M3 $\gamma(t)$")
    axes[0].set_ylabel(r"Removal rate (day$^{-1}$)")
    axes[0].legend(ncol=2, frameon=False)
    save(fig, axes, "03_gamma_and_empirical_rate.png")

    fig, axes = layout(2)
    line(axes[0], mesh_dates, results["M2"]["alpha"], "M2")
    axes[0].set_ylabel(r"M2 MAP $\alpha(t)$")
    line(axes[1], mesh_dates, results["M3"]["gamma"], "M3")
    axes[1].set_ylabel(r"M3 MAP $\gamma(t)$ (day$^{-1}$)")
    save(fig, axes, "04_alpha_vs_gamma.png")

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.3, 6.0), layout="constrained")
    for j, channel in enumerate("IR"):
        axes[j].axhline(0, color="0.35", linewidth=0.8)
        for key, row in results.items():
            line(axes[j], d[1:], row["residual"][1:, j] / 1e3, key)
        axes[j].set_ylabel(f"{channel} residual\n(thousands)")
    axes[2].axhline(0, color="0.35", linewidth=0.8)
    for key in ("M1", "M2", "M3"):
        line(axes[2], d[1:], results[key]["residual"][1:, 1] / 1e3, key)
    axes[2].set_ylabel("R residual, detail\n(thousands)")
    axes[0].legend(ncol=4, loc="upper left", frameon=False)
    save(fig, axes, "05_IR_residuals.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-dir", type=Path, default=ROOT / "map")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    provenance = read_json(ROOT / "Input_Provenance.json")
    for item in provenance["copied_inputs"]:
        if digest(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Input has changed: {item['path']}")
    map_dir = args.map_dir
    if not (map_dir / "finished.json").exists():
        raise RuntimeError("The single M3 fit has not completed")
    results = {}
    base, _, _ = formal_model("M0")
    config = ROOT / "M3_Complete_Config.json"
    t = base.t_col.numpy()
    counts = base.counts
    dates = base.dates
    for label in ("M0", "M1", "M2"):
        model, saved, archive = formal_model(label)
        expected = provenance["italy_map_models"][int(label[1])]
        assert expected["model"] == model.cfg.name and expected["configuration_sha256"] == model.config_sha
        np.testing.assert_array_equal(model.t_col.numpy(), t)
        np.testing.assert_array_equal(model.counts, counts)
        assert dates == model.dates and model.cfg.N == base.cfg.N and model.cfg.sigma == base.cfg.sigma
        results[label] = collect(label, model, saved["theta"], archive)

    m3 = TimeVaryingRemoval(base)
    saved = torch.load(map_dir / "best_map.pt", map_location="cpu", weights_only=True)
    if (saved["configuration_sha256"] != digest(config) or saved["kind"] != "best"
            or saved["layout"] != dict(m3.slices) or saved["data_sha256"] != m3.cfg.data_sha256):
        raise ValueError("M3 checkpoint does not match the effective configuration")
    vector = saved["theta"]
    results["M3"] = collect("M3", m3, vector, read_json(map_dir / "metrics.json"))
    ode_difference = check_m3_ode(m3, vector, results["M3"])

    rows = ROOT / "tables"
    for key, name in (("summary", "model_comparison"), ("objective", "map_objective_components"),
                      ("timing", "optimization_comparison")):
        export_records(rows / (name + ".csv"), [entry[key] for entry in results.values()])

    d = [date.fromisoformat(day) for day in dates]
    day = np.arange(len(d))
    empirical_den = np.array([np.trapz(counts[i - 7:i + 1, 0]) for i in day[7:]])
    increments = counts[7:, 1] - counts[:-7, 1]
    assert np.all(empirical_den > 0)
    empirical = increments / empirical_den
    write_csv(rows / "gamma_empirical_7day.csv",
              [("start_date", "end_date", "start_day", "end_day", "delta_R_people", "I_exposure_person_days",
                "gamma_7day_per_day")] + list(zip(dates[:-7], dates[7:], day[:-7], day[7:], increments, empirical_den, empirical)))

    daily_rows = [("model", "date", "t_day", "included_in_likelihood", "I_obs_people", "R_obs_people",
                   "I_fit_people", "R_fit_people", "I_obs_sd_people", "R_obs_sd_people",
                   "I_residual_people", "R_residual_people", "I_standardized_residual", "R_standardized_residual",
                   "I_pointwise_nll_fraction", "R_pointwise_nll_fraction")]
    trajectory_rows = [("model", "t_day", "S", "E", "I", "R", "alpha", "beta_per_day", "gamma_per_day",
                        "reciprocal_gamma_days")]
    residual_rows = [("model", "t_day", "S", "E", "I", "R", "normalized_S", "normalized_E", "normalized_I", "normalized_R")]
    for label, result in results.items():
        daily_rows.extend((label, dates[i], i, bool(i), *counts[i], *result["fit"][i], *result["sd"][i],
                           *result["residual"][i], *(result["z"][i] if i else (None, None)),
                           *(result["nll"][i - 1] if i else (None, None))) for i in day)
        trajectory_rows.extend((label, *values) for values in zip(t, *result["states"].T, result["alpha"], result["beta"],
                                                                 result["gamma"], 1 / result["gamma"]))
        residual_rows.extend((label, *values) for values in zip(t[1:], *result["physics"].T, *result["scaled"].T))
    write_csv(rows / "daily_fit_and_residuals.csv", daily_rows)
    write_csv(rows / "state_and_parameter_curves.csv", trajectory_rows)
    write_csv(rows / "physics_residual_curves.csv", residual_rows)

    uniform = np.linspace(0, base.T, int(base.T * 4) + 1)
    g_min_idx = results["M3"]["gamma"].argmin()
    g_max_idx = results["M3"]["gamma"].argmax()
    a_min_idx = results["M2"]["alpha"].argmin()
    gamma_uniform = m3.gamma_values(m3.unpack(vector), m3.basis(torch.from_numpy(uniform), m3.Kg)).numpy()
    alpha_uniform = np.interp(uniform, t, results["M2"]["alpha"])
    modeled_end = np.interp(day[7:], t, results["M3"]["gamma"])
    def curve_info(values):
        return dict(min=float(values.min()), max=float(values.max()), time_mean=float(np.trapz(values, uniform) / base.T),
                    median=float(np.median(values)))
    summary = dict(
        scored_days=int(len(day) - 1), span_days=base.T, n_collocation_intervals=len(t)-1,
        explicit_M3_ode_max_residual_difference=ode_difference,
        gamma_M3=curve_info(gamma_uniform), reciprocal_gamma_days=curve_info(1 / gamma_uniform),
        empirical_7day=dict(n=len(empirical), min=float(empirical.min()), max=float(empirical.max()),
                            mean=float(empirical.mean()), median=float(np.median(empirical)),
                            corr_gamma_on_end_day=float(np.corrcoef(modeled_end, empirical)[0, 1])),
        shape=dict(alpha_gamma_uniform_pearson=float(np.corrcoef(alpha_uniform, gamma_uniform)[0, 1]),
                   alpha_gamma_daily_pearson=float(np.corrcoef(alpha_uniform[::4], gamma_uniform[::4])[0, 1]),
                   alpha_M2_start=float(alpha_uniform[0]), alpha_M2_end=float(alpha_uniform[-1]),
                   alpha_M2_min=float(results["M2"]["alpha"][a_min_idx]), alpha_M2_min_day=float(t[a_min_idx]),
                   gamma_M3_start=float(gamma_uniform[0]), gamma_M3_end=float(gamma_uniform[-1]),
                   gamma_M3_min_day=float(t[g_min_idx]), gamma_M3_max_day=float(t[g_max_idx]),
                   gamma_M3_min_on_formal_grid=float(results["M3"]["gamma"][g_min_idx]),
                   gamma_M3_max_on_formal_grid=float(results["M3"]["gamma"][g_max_idx])))
    write_json(rows / "removal_rate_summary.json", summary)
    figures(results, t, d, counts, base.cfg.N, empirical_dates=d[7:], empirical=empirical)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
