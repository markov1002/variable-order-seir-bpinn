"""Real-data MAP model with equal-weight Poisson-sublinear I / proportional R likelihood,
Cox-de Boor single-knot right-boundary Neumann beta regularization, and mean-preserving M1/M2 alpha prior."""
from collections import OrderedDict
import math

import numpy as np
import torch

from . import v5_reference as v5


def clamped_knots(k, end):
    return np.r_[np.zeros(3), np.linspace(0, end, k - 2), np.full(3, end)]


def column_derivatives(u, t, create_graph):
    return torch.stack([torch.autograd.grad(col.sum(), t, create_graph=create_graph, retain_graph=True)[0]
                        for col in u.unbind(1)], dim=1)


def gaussian_nll(observations, means, sd):
    return 0.5 * ((observations - means) / sd).square() + sd.log() + 0.5 * math.log(2 * math.pi)


class RealModel(v5.SplineFracSEIRBPINN):
    """The inherited MLP, simplex gate, state, transforms and L1 use physical day coordinates."""

    def __init__(self, cfg, dates, days, counts, config_sha):
        self.cfg = cfg
        self.dates = dates
        self.counts = counts
        self.config_sha = config_sha
        self.T = float(cfg.T)
        self.sigma, self.gamma = cfg.sigma, cfg.gamma
        self.net_u = v5.MLP([1] + [cfg.width_u] * cfg.depth_u + [4])
        self.obs_idx = [2, 3]
        self.learn_e0 = True
        y = counts / cfg.N
        self.I0, self.R0 = map(float, y[0])
        self.e0_room = min(1 - self.I0 - self.R0, cfg.e0_max_times_I0 * self.I0)
        self.e0_raw0 = v5.logit(cfg.e0_init_ratio * self.I0 / self.e0_room)
        self.t_obs_all = torch.tensor(days)
        self.t_obs = self.t_obs_all[1:]
        self.y_obs = torch.tensor(y[1:])
        self.obs_scale_ref_I = torch.sqrt(self.y_obs[:, 0].square().mean()).clamp_min(1e-12)
        self.noise_floor = torch.tensor(cfg.noise_floor_people) / cfg.N
        self.eta_raw0 = v5.logit((cfg.eta_initial - cfg.eta_min) / (cfg.eta_max - cfg.eta_min))

        t_col = v5.make_mesh(self.T, cfg.col_h, cfg.col_tg, cfg.col_ng, cfg.col_r)
        self.t_col = torch.from_numpy(t_col)
        self.tau = self.t_col.diff()
        if cfg.model != "M0":
            self._prep_l1()
        # Reported I/R set scales only. I supplies the scale of the latent-E equation.
        i, r = (np.interp(t_col[1:], days, z) for z in y.T)
        refs = np.stack([2 * i + r, i, i, r], axis=1)
        self.denom = torch.tensor(refs + cfg.phys_floor * refs.max(axis=0))
        e_level = self.gamma / self.sigma * y[:, 0].mean()
        offset = np.r_[1 - y.mean(0).sum() - e_level, e_level, y.mean(0)]
        self.c_u = torch.log(torch.as_tensor(offset))
        self.Ka, self.Kb = cfg.n_alpha_basis, cfg.n_beta_basis
        self.t_eval = t_col.copy()
        self.Bb_col = self.basis(self.t_col[1:], self.Kb)
        self.Ba_col = self.basis(self.t_col[1:], self.Ka) if cfg.model == "M2" else None

        # Neutral epidemic threshold prior center beta_0 = gamma (R_0 = 1)
        self.cb0 = math.log(math.expm1(max(self.gamma - 1e-6, 1e-5)))

        # Exact Cox-de Boor single-knot right-boundary Neumann zero-slope on Qb: ONLY b[-1] - b[-2]
        beta_ridge_sd = getattr(cfg, "beta_ridge_sd", 1.6)
        tau_bound_b = getattr(cfg, "tau_bound_beta", 0.40)
        h_b = self.T / (self.Kb - cfg.spline_degree)
        d2_b = torch.tensor(v5.second_diff(self.Kb), dtype=torch.float64)
        qb = (120.0 / 17.0 / h_b) ** 3 * (d2_b.T @ d2_b) / cfg.tau_beta**2 + torch.eye(self.Kb, dtype=torch.float64) / beta_ridge_sd**2
        d1_b = torch.zeros((1, self.Kb), dtype=torch.float64)
        d1_b[0, -2], d1_b[0, -1] = -1.0, 1.0
        self.Qb = qb + (120.0 / 17.0 / h_b) * (d1_b.T @ d1_b) / tau_bound_b**2

        # Mean-preserving M1/M2 alpha prior + dual-end single-knot Neumann zero-slope on M2
        alpha_center = getattr(cfg, "alpha_center", 0.85)
        self.ca0 = v5.logit((alpha_center - cfg.alpha_lo) / (cfg.alpha_hi - cfg.alpha_lo))
        alpha_level_sd = getattr(cfg, "alpha_level_sd", 1.8)
        alpha_dev_sd = getattr(cfg, "alpha_dev_sd", 0.85)
        tau_bound_a = getattr(cfg, "tau_bound_alpha", 0.30)
        if self.Ka == 1:
            self.Qa = torch.eye(1, dtype=torch.float64) / alpha_level_sd**2
        elif self.Ka > 1:
            h_a = self.T / (self.Ka - cfg.spline_degree)
            d2_a = torch.tensor(v5.second_diff(self.Ka), dtype=torch.float64)
            ones_proj = torch.ones((self.Ka, self.Ka), dtype=torch.float64) / self.Ka
            perp_proj = torch.eye(self.Ka, dtype=torch.float64) - ones_proj
            q_ridge = ones_proj / alpha_level_sd**2 + perp_proj / alpha_dev_sd**2
            d1_a = torch.zeros((2, self.Ka), dtype=torch.float64)
            d1_a[0, 0], d1_a[0, 1] = -1.0, 1.0
            d1_a[1, -2], d1_a[1, -1] = -1.0, 1.0
            self.Qa = (
                (120.0 / 5.0 / h_a) ** 3 * (d2_a.T @ d2_a) / cfg.tau_alpha**2
                + q_ridge
                + (120.0 / 5.0 / h_a) * (d1_a.T @ d1_a) / tau_bound_a**2
            )
        else:
            self.Qa = torch.zeros((0, 0), dtype=torch.float64)

        self.p_raw0 = v5.logit((cfg.gate_initial - cfg.p_lo) / (cfg.p_hi - cfg.p_lo))

        sizes = [("u", self.net_u.n_params), ("p", 1), ("a", self.Ka), ("b", self.Kb), ("e0", 1), ("eta", 2)]
        self.slices = OrderedDict()
        self.D = 0
        for key, size in sizes:
            if size:
                self.slices[key] = (self.D, self.D + size)
                self.D += size

    def basis(self, t, k):
        return torch.from_numpy(v5.bspline_basis(t.detach().numpy(), k, 0, self.T, self.cfg.spline_degree))

    def init(self):
        gen = torch.Generator().manual_seed(self.cfg.seed)
        parts = {"u": self.net_u.init(gen), "p": torch.tensor([self.p_raw0]),
                 "b": torch.full((self.Kb,), self.cb0), "e0": torch.tensor([self.e0_raw0]),
                 "eta": torch.full((2,), self.eta_raw0)}
        if self.Ka:
            parts["a"] = torch.full((self.Ka,), self.ca0)
        return self.pack(parts)

    def u0(self, parts):
        e = self.e0_value(parts)
        i, r = torch.full_like(e, self.I0), torch.full_like(e, self.R0)
        return torch.stack((1 - e - i - r, e, i, r), dim=-1)

    def alpha(self, parts, t, basis=None):
        if self.cfg.model == "M0":
            return torch.ones_like(t)
        if self.cfg.model == "M1":
            return self.alpha_B(parts["a"], torch.ones((len(t), 1)))
        return self.alpha_B(parts["a"], self.basis(t, self.Ka) if basis is None else basis)

    def eta(self, parts):
        lo, hi = self.cfg.eta_min, self.cfg.eta_max
        return lo + (hi - lo) * torch.sigmoid(parts["eta"])

    def effective_means(self, means):
        eff_i = torch.sqrt(self.obs_scale_ref_I * means[..., 0].clamp_min(1e-16))
        eff_r = means[..., 1].clamp_min(1e-16)
        return torch.stack((eff_i, eff_r), dim=-1)

    def noise(self, parts, means):
        eff = self.effective_means(means)
        return torch.sqrt(self.noise_floor.square() + (self.eta(parts) * eff).square())

    def rhs(self, state, beta):
        s, e, i, _ = state.unbind(1)
        incidence = beta * s * i
        return torch.stack((-incidence, incidence - self.sigma * e,
                            self.sigma * e - self.gamma * i, self.gamma * i), dim=1)

    def physical(self, parts, create_graph=True):
        t = self.t_col[1:]
        beta = self.beta_B(parts["b"], self.Bb_col)
        if self.cfg.model == "M0":
            t = t.detach().requires_grad_(True)
            right = self.state(parts, t)
            derivative = column_derivatives(right, t, create_graph)
        else:
            state = self.state(parts, self.t_col)
            right = state[1:]
            derivative = self.caputo_l1(state, self.alpha(parts, t, self.Ba_col))
        return derivative - self.rhs(right, beta)

    def terms(self, theta):
        parts = self.unpack(theta)
        means = self.state(parts, self.t_obs)[:, self.obs_idx]
        observation = gaussian_nll(self.y_obs, means, self.noise(parts, means)).sum()
        residuals = self.physical(parts) / self.denom
        cfg = self.cfg
        physics = 0.5 * cfg.w_phys * (self.tau[:, None] * (residuals / cfg.sigma_f).square()).sum()
        weights = 0.5 * cfg.w_reg * (parts["u"] / self.net_u.std).square().sum()
        db = parts["b"] - self.cb0
        beta = 0.5 * db @ self.Qb @ db
        alpha = theta.new_zeros(())
        if self.Ka:
            da = parts["a"] - self.ca0
            alpha = 0.5 * da @ self.Qa @ da
        gate = 0.5 * ((parts["p"][0] - self.p_raw0) / cfg.p_prior_sd).square()
        e0 = 0.5 * ((parts["e0"][0] - self.e0_raw0) / cfg.e0_prior_sd).square()
        noise = 0.5 * ((parts["eta"] - self.eta_raw0) / cfg.eta_raw_sd).square().sum()
        return dict(observation=observation, physics=physics, network_prior=weights,
                    alpha_prior=alpha, beta_prior=beta, gate_prior=gate, e0_prior=e0, noise_prior=noise)

    def potential(self, theta):
        return sum(self.terms(theta).values())

    def hidden_features(self, theta, t):
        weights = self.unpack(theta)["u"]
        features = self.to_x(t)
        for offset, left, right in self.net_u.layout[:-1]:
            layer = weights[offset:offset + left * right + right]
            features = torch.tanh(features @ layer[:left * right].view(left, right) + layer[left * right:])
        return features


class ConditionalMAP:
    """V5 last-layer conditioning with dimensions discovered from the real MAP checkpoint."""

    def __init__(self, model, theta):
        self.model = model
        self.map_full = theta.detach().clone()
        begin = model.slices["u"][0]
        self.fixed = torch.arange(begin, begin + model.net_u.layout[-1][0])
        self.free = torch.arange(len(self.fixed), model.D)
        self.reference = self.map_full[self.free].clone()

    def full(self, free):
        return self.map_full.index_copy(0, self.free, free)

    def potential(self, free):
        return self.model.potential(self.full(free))

    def cached_state(self, free, t, features):
        """Evaluate the output layer on a saved basis for values at fixed times."""
        p = self.model.unpack(self.full(free))
        offset, a, b = self.model.net_u.layout[-1]
        layer = p["u"][offset:]
        state = torch.softmax(features @ layer[:a * b].view(a, b) + layer[a * b:] + self.model.c_u, dim=1)
        w = (torch.exp(self.model.p_exp(p["p"][0]) * torch.log((t / self.model.T).clamp_min(1e-300)))
             * (t > 0)).unsqueeze(1)
        return (1 - w) * self.model.u0(p) + w * state
