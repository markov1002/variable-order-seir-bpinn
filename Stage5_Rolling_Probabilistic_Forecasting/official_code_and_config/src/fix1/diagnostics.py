"""MAP outputs using official I/R only and diagnostics of the four equations."""
import numpy as np
import torch

from .common import atomic, write_csv, write_json
from .model import gaussian_nll


def metrics(actual, fit, pop):
    error = fit - actual
    rmse = float(np.sqrt(np.mean(error**2)))
    mae = float(np.mean(np.abs(error)))
    span = np.ptp(actual)
    norm = np.linalg.norm(actual)
    return dict(rmse_normalized=rmse, rmse_people=rmse*pop, mae_normalized=mae, mae_people=mae*pop,
                relative_l2=float(np.linalg.norm(error)/norm) if norm else None, nrmse=rmse/float(span) if span else None,
                pearson=float(np.corrcoef(actual, fit)[0, 1]) if np.std(actual) and np.std(fit) else None)


def autocorrelation(values, lag):
    if lag >= len(values):
        return None
    z = values - np.mean(values)
    denom = z @ z
    return float((z[lag:] @ z[:-lag])/denom) if denom else None


def export_diagnostics(model, theta, out, optimizer, smoke):
    cfg = model.cfg
    parts = model.unpack(theta)
    states = model.state(parts, model.t_col).detach().numpy()
    states_daily = model.state(parts, model.t_obs_all).detach()
    fit = states_daily[:, 2:]
    sd = model.noise(parts, fit).detach()
    actual = torch.from_numpy(model.counts / cfg.N)
    nll = gaussian_nll(actual[1:], fit[1:], sd[1:]).numpy()
    residual = (actual - fit).numpy()
    z = residual[1:] / sd[1:].numpy()
    raw_physics = model.physical(parts, create_graph=False).detach().numpy()
    scaled_physics = raw_physics / model.denom.numpy()
    alpha = model.alpha(parts, model.t_col, model.basis(model.t_col, model.Ka) if cfg.model == "M2" else None).detach().numpy()
    beta = model.beta_B(parts["b"], model.basis(model.t_col, model.Kb)).detach().numpy()
    e0 = float(states[0, 1])
    quality = {}
    acf_rows = [("channel", "lag_days", "standardized_residual_acf", "raw_residual_acf")]
    for j, channel in enumerate("IR"):
        observed, fitted = actual[1:, j].numpy(), fit[1:, j].numpy()
        quality[channel] = metrics(observed, fitted, cfg.N)
        quality[channel].update(nll_normalized=float(nll[:, j].sum()),
                                nll_people=float(nll[:, j].sum() + len(nll)*np.log(cfg.N)),
                                standardized_residual_mean=float(z[:, j].mean()),
                                standardized_residual_sd=float(z[:, j].std(ddof=1)),
                                standardized_acf_lag1=autocorrelation(z[:, j], 1),
                                standardized_acf_lag7=autocorrelation(z[:, j], 7))
        for lag in range(1, 15):
            acf_rows.append((channel, lag, autocorrelation(z[:, j], lag), autocorrelation(residual[1:, j], lag)))
    sections = {}
    for label, indices in zip(("early", "middle", "late"), np.array_split(np.arange(1, cfg.n_obs), 3)):
        sections[label] = dict(start=model.dates[indices[0]], end=model.dates[indices[-1]], n=len(indices),
                               **metrics(actual[indices, 0].numpy(), fit[indices, 0].numpy(), cfg.N))

    physical = {}
    for j, channel in enumerate("SEIR"):
        values = raw_physics[:, j]
        physical[channel] = dict(raw_rmse=float(np.sqrt(np.mean(values**2))),
                                 raw_max_abs=float(np.abs(values).max()),
                                 normalized_residual_rmse=float(np.sqrt(np.mean(scaled_physics[:, j]**2))),
                                 time_weighted_raw_rmse=float(np.sqrt(np.average(values**2, weights=model.tau.numpy()))))
    delta = np.diff(states[:, 3])
    delta_daily = np.diff(states_daily[:, 3].numpy())
    eta = model.eta(parts).tolist()
    terms = {k: float(v.detach()) for k, v in model.terms(theta).items()}
    summary = dict(name=cfg.name, smoke=smoke, best_loss=sum(terms.values()), loss_terms=terms,
                   observation=quality, I_by_stage=sections, physical=physical,
                   checks=dict(mass_max_abs=float(np.abs(states.sum(1)-1).max()), state_minimum=float(states.min()),
                               state_nonnegative=bool(states.min() >= 0),
                               R_decreases_dense=int((delta < -1e-12).sum()),
                               R_decreases_daily=int((delta_daily < -1e-12).sum()),
                               worst_R_change_people=float(delta.min()*cfg.N),
                               initial_IR_error_people=(states_daily[0, 2:]*cfg.N-model.counts[0]).tolist(),
                               initial_SEIR_mass_error=float(states[0].sum()-1),
                               alpha_in_bounds=bool(np.all(alpha == 1) if cfg.model == "M0" else np.all((alpha >= cfg.alpha_lo) & (alpha < cfg.alpha_hi))),
                               beta_positive=bool(np.all(beta > 0)),
                               eta_in_bounds=bool(all(cfg.eta_min <= q <= cfg.eta_max for q in eta))),
                   estimates=dict(alpha_constant=float(alpha[0]) if cfg.model != "M2" else None,
                                  alpha_min=float(alpha.min()), alpha_max=float(alpha.max()),
                                  alpha_mean=float(np.trapz(alpha, model.t_col.numpy())/model.T),
                                  alpha_amplitude=float(np.ptp(alpha)), beta_min=float(beta.min()),
                                  beta_max=float(beta.max()),
                                  alpha_coefficients_raw=parts["a"].tolist() if "a" in parts else [],
                                  beta_coefficients_raw=parts["b"].tolist(),
                                  E0_normalized=e0, E0_people=e0*cfg.N, eta_I=eta[0], eta_R=eta[1]),
                   optimization=optimizer, scored_days=len(nll),
                   observation_nll_normalized=float(nll.sum()), observation_nll_people=float(nll.sum() + nll.size*np.log(cfg.N)))
    day_rows = [("date", "t_day", "x_network", "I_observed", "R_observed", "I_fitted", "R_fitted",
                 "I_noise_scale_people", "R_noise_scale_people", "I_residual_people", "R_residual_people",
                 "I_standardized_residual", "R_standardized_residual", "likelihood_included")]
    for j, day in enumerate(model.dates):
        t = model.t_obs_all[j].item()
        day_rows.append((day, t, 2*t/model.T-1, *model.counts[j], *(fit[j]*cfg.N).tolist(), *(sd[j]*cfg.N).tolist(),
                         *(residual[j]*cfg.N).tolist(), *(z[j-1].tolist() if j else (None, None)), bool(j)))
    write_csv(out / "daily_fit.csv", day_rows)
    t = model.t_col.numpy()
    prefix = [("t_day", "x_network", "S", "E", "I", "R", "alpha", "beta")]
    write_csv(out / "trajectory.csv", prefix + list(zip(t, 2*t/model.T-1, *states.T, alpha, beta)))
    write_csv(out / "physics.csv", [("t_day", "S", "E", "I", "R", "scaled_S", "scaled_E", "scaled_I", "scaled_R")]
              + list(zip(t[1:], *raw_physics.T, *scaled_physics.T)))
    write_csv(out / "residual_acf.csv", acf_rows)
    def save_arrays(temp):
        with temp.open("wb") as raw:
            np.savez_compressed(raw, t_day=t, dates=model.dates, day=model.t_obs_all.numpy(),
                                official_counts=model.counts, state=states, daily_state=states_daily.numpy(),
                                alpha=alpha, beta=beta, sd=sd.numpy(), residual=residual,
                                physics=raw_physics, scaled_physics=scaled_physics)
    atomic(out / "arrays.npz", save_arrays)
    write_json(out / "metrics.json", summary)
