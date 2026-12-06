"""Reconstruct posterior histories on the training domain and simulate anchored I/R observations."""
import time

import numpy as np
import torch

from .fix1.geometry import arrays
from .fix1.common import write_json, write_csv
from .metrics import PROBS, quantiles, wis
from .solver import advance, continuation
from .windows import MODEL


def causal_h_scale(y_train, u_daily_ir, horizon, max_origins=28):
    """Strictly causal h-step increment residual RMS on t + h <= end (zero test leakage)."""
    end = len(y_train) - 1
    scales = np.zeros((len(u_daily_ir), horizon, 2), dtype=np.float64)
    lvl_now = np.maximum(y_train[end], 1e-8)
    for h in range(1, horizon + 1):
        t_hi = end - h
        t_lo = max(1, t_hi - max_origins + 1)
        idx = np.arange(t_lo, t_hi + 1)
        lvl_hist = np.maximum(0.5 * (y_train[idx] + y_train[idx + h]), 1e-8)
        ratio_i = np.clip(np.sqrt(lvl_now[0] / lvl_hist[:, 0]), 0.5, 2.5)
        ratio_r = np.clip(lvl_now[1] / lvl_hist[:, 1], 0.5, 2.5)
        ratio = np.column_stack((ratio_i, ratio_r))
        dy = y_train[idx + h] - y_train[idx]
        du = u_daily_ir[:, idx + h, :] - u_daily_ir[:, idx, :]
        scales[:, h - 1, :] = np.sqrt(np.mean(((dy[None] - du) * ratio[None]) ** 2, axis=1))
    return scales


@torch.no_grad()
def forecast(last, theta, horizon, seed, *, step=.25, chunk=128):
    start = time.perf_counter()
    m = last.model
    end = int(m.T)
    if len(m.counts) != end + 1:
        raise ValueError("Training prefix count length mismatch")
    integer = m.cfg.model == "M0"
    subs = round(1 / step)
    if subs * step != 1:
        raise ValueError("Forecast step must divide one day")
    grid = torch.linspace(0, end, end * subs + 1)
    history_cache = last.cache(grid[-1:] if integer else grid)
    two = m.basis(torch.tensor([float(end - MODEL["trend_days"]), float(end)]), m.Kb)
    ba = last.alpha_basis(grid[-1:])
    diagnostic_t = torch.arange(end + 1, dtype=torch.float64)
    days_cache = last.cache(diagnostic_t)
    diag_ba = last.alpha_basis(diagnostic_t)
    diag_bb = m.basis(diagnostic_t, m.Kb)

    y_train = m.counts.astype(np.float64) / float(m.cfg.N)
    max_origins = int(MODEL.get("max_innovation_origins", 28))
    future = np.arange(1, horizon * subs + 1) * step
    latent = {rule: [] for rule in ("R0", "R1")}
    observations = {rule: [] for rule in latent}
    nit = {rule: [] for rule in latent}
    failures = {rule: [] for rule in latent}
    future_b = {rule: [] for rule in latent}
    alpha_rows, beta_rows, noise_rows, boundaries = [], [], [], []
    generator = np.random.default_rng(seed)
    for start_index in range(0, len(theta), chunk):
        p = last.parts(theta[start_index:start_index + chunk])
        hist = last.state(p, history_cache).numpy()
        u_daily = last.state(p, days_cache).numpy()
        bd = m.beta_B(p["beta"], two).numpy()
        a = np.ones(len(hist)) if integer else last.alpha(p, ba)[:, 0].numpy()
        a_train = np.ones((len(hist), end + 1)) if integer else last.alpha(p, diag_ba).numpy()
        b_train = m.beta_B(p["beta"], diag_bb).numpy()
        alpha_rows.append(a_train)
        boundaries.append(a)
        beta_rows.append(b_train)
        noise_rows.append(m.eta({"eta": p["eta"]}).numpy())

        sd_h = causal_h_scale(y_train, u_daily[:, :, 2:], horizon, max_origins=max_origins)
        # Common random numbers make the rule comparison paired.
        normal = generator.standard_normal((len(hist), horizon, 2))
        s_tc = u_daily[:, -1, 0]
        for rule in latent:
            beta = continuation(bd[:, 1], bd[:, 0], s_tc, m.sigma, m.gamma, future, rule,
                                MODEL["trend_days"], MODEL["damping_days"])
            states, iterations, bad = advance(hist, a, beta, m.sigma, m.gamma, step, integer)
            for row in bad:
                row["draw"] += start_index
            failures[rule].extend(bad)
            future_b[rule].append(beta)
            latent[rule].append(states)
            nit[rule].append(iterations)
            daily_raw = states[:, subs - 1::subs, 2:]
            mean_ir = np.maximum(0.0, y_train[-1:][None] + (daily_raw - u_daily[:, -1:, 2:]))
            observations[rule].append((mean_ir + sd_h * normal) * m.cfg.N)

    info = {"seconds": time.perf_counter() - start, "draws": len(theta),
            "population": m.cfg.N, "step_days": step, "rules": {}}
    payload = dict(days=np.arange(1, horizon + 1) + end, substeps=future + end,
                   alpha_history=np.concatenate(alpha_rows), beta_history=np.concatenate(beta_rows),
                   eta=np.concatenate(noise_rows),
                   alpha_future=np.repeat(np.concatenate(boundaries)[:, None], len(future), axis=1))
    for rule in latent:
        u = np.concatenate(latent[rule])
        it = np.concatenate(nit[rule])
        y = np.concatenate(observations[rule])
        valid = np.isfinite(u).all(axis=(1, 2))
        mass = u[valid].sum(axis=-1) if valid.any() else None
        info["rules"][rule] = dict(solver_failures=failures[rule], failure_count=len(failures[rule]),
             valid_draws=int(valid.sum()), min_state=float(u[valid].min()) if valid.any() else None,
             max_mass_error_fraction=float(np.max(np.abs(mass - 1))) if valid.any() else None,
             max_mass_error_people=float(np.max(np.abs(mass * m.cfg.N - m.cfg.N))) if valid.any() else None,
             max_newton=int(it.max()), negative_measurement_draws=int((y < 0).sum()))
        payload.update({f"latent_{rule}": u, f"predictive_{rule}": y, f"iterations_{rule}": it,
                        f"beta_future_{rule}": np.concatenate(future_b[rule])})
    return payload, info


def select_rule(last, draws, target, seed, out):
    payload, solver = forecast(last, draws, len(target), seed)
    row = dict(validated=False, train_end=int(last.model.T), verification_days=7,
               score_rule="equal mean of I/R WIS divided by prefix channel range",
               solver=solver, rules={})
    raw = last.model.counts
    scale = np.maximum(np.ptp(raw, axis=0), 1)
    row["scale_people"] = scale.tolist()
    for rule in ("R0", "R1"):
        x = payload[f"predictive_{rule}"]
        if not np.isfinite(x).all():
            write_json(out / "rule_selection.json", row)
            raise RuntimeError("The training-only Laplace distribution did not produce all valid forecasts")
        a = wis(x, target).mean(axis=0)
        row["rules"][rule] = dict(I_WIS=float(a[0]), R_WIS=float(a[1]), standardized_wis=float((a / scale).mean()))
    row.update(validated=True, selected=min(row["rules"], key=lambda k: (row["rules"][k]["standardized_wis"], k)),
               reason="minimum equal-weight standardized WIS; exact ties prefer R0", draws=len(draws))
    return row


def save_forecast(out, payload, diagnostics, dates, counts, selected):
    payload.update(dates=np.array(dates), actual=counts, probabilities=PROBS)
    for key in ("R0", "R1"):
        x = payload[f"predictive_{key}"]
        payload[f"daily_quantiles_{key}"] = quantiles(x) if np.isfinite(x).all() else np.full((len(PROBS), *counts.shape), np.nan)
    for k in ("daily_quantiles", "predictive", "latent"):
        payload[f"{k}_selected"] = payload[f"{k}_{selected}"]
    arrays(out / "forecast.npz", **payload, selected=np.array(selected))
    header = ["rule", "date", "day", "channel", "observed", *[f"q{p:.3f}" for p in PROBS]]
    table = [header]
    for label in ("R0", "R1", "selected"):
        q = payload[f"daily_quantiles_{label}"]
        for i, day in enumerate(dates):
            for j, c in enumerate("IR"):
                table.append([label, day, int(payload["days"][i]), c, int(counts[i, j]),
                              *[float(v) if np.isfinite(v) else None for v in q[:, i, j]]])
    write_csv(out / "daily_predictive_quantiles.csv", table)
    write_json(out / "forecast_solver.json", diagnostics)
    parameter = {}
    for name in ("alpha_history", "beta_history", "eta"):
        x = payload[name]
        parameter[name] = dict(mean=x.mean(axis=0).tolist(), q025=np.quantile(x, .025, axis=0).tolist(),
                               median=np.quantile(x, .5, axis=0).tolist(), q975=np.quantile(x, .975, axis=0).tolist())
    write_json(out / "parameter_summary.json", parameter)
