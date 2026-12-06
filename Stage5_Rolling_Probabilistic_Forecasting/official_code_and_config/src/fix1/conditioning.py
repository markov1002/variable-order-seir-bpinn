"""The V1 target with hidden layers and the gate fixed at the original MAP."""
import math
from types import SimpleNamespace

import torch

from . import v5_reference as v5
from .common import ROOT, digest, load
from .model import RealModel, column_derivatives, gaussian_nll
from .train import read_checkpoint


PROTOCOL = "v5-fix1-hidden-and-original-map-gate"
DIMENSIONS = dict(Italy_M0=155, Italy_M1=156, Italy_M2=163,
                  Malaysia_M0=168, Malaysia_M1=169, Malaysia_M2=180)
BLOCKS = dict(u="output", a="alpha", b="beta", e0="E0", eta="eta")


class Conditional:
    def __init__(self, name, *, window=None, checkpoint=None, smoke=False):
        self.model = m = RealModel(*(load(name) if window is None else window))
        path = ROOT / "original_map" / name / "best_map.pt" if checkpoint is None else checkpoint
        saved = read_checkpoint(path, m, "best")
        if saved["smoke"] != smoke:
            raise ValueError("MAP checkpoint smoke/formal setting mismatch")
        self.source_sha = digest(path)
        self.map_full = saved["theta"]
        self.last = offset, self.width_in, self.width_out = m.net_u.layout[-1]
        if m.slices["u"][0] != 0 or len(m.net_u.layout) != 3:
            raise ValueError("Unexpected state network layout")
        self.hidden_indices = torch.arange(offset)
        original_free = torch.arange(offset, m.D)
        self.gate_index, gate_end = m.slices["p"]
        if (gate_end != self.gate_index + 1
                or self.gate_index != m.slices["u"][1]
                or not torch.equal(saved["fixed_indices"], self.hidden_indices)
                or not torch.equal(saved["free_indices"], original_free)
                or not torch.equal(saved["free_reference"], self.map_full[original_free])
                or not torch.equal(saved["hidden_parameters"], self.map_full[self.hidden_indices])
                or not torch.equal(saved["output_parameters"], self.map_full[offset:m.slices["u"][1]])):
            raise ValueError("V1 checkpoint layout or frozen values disagree")
        self.gate_raw = self.map_full[self.gate_index]
        self.gate_exponent = m.p_exp(self.gate_raw)
        self.fixed = torch.cat((self.hidden_indices, torch.tensor([self.gate_index])))
        self.free = original_free[original_free != self.gate_index]
        self.reference = self.map_full[self.free]
        self.blocks = {}
        next_index = 0
        for key, (start, end) in m.slices.items():
            if key == "p":
                continue
            count = end - max(start, offset)
            self.blocks[BLOCKS[key]] = (next_index, next_index + count)
            next_index += count
        if (window is None and len(self.free) != DIMENSIONS[name]) or next_index != len(self.free):
            raise ValueError("Unexpected Fix1 free dimension")
        torch.testing.assert_close(torch.cat((self.fixed, self.free)).sort().values, torch.arange(m.D), atol=0, rtol=0)
        self.output_std = m.net_u.std[offset:]
        self.hidden_prior = 0.5 * m.cfg.w_reg * (self.map_full[self.hidden_indices] / m.net_u.std[:offset]).square().sum()
        self.gate_prior = 0.5 * ((self.gate_raw - m.p_raw0) / m.cfg.p_prior_sd).square()
        self.obs = self.cache(m.t_obs)
        self.days = self.cache(m.t_obs_all)
        self.col = self.cache(m.t_col)
        self.eval_t = torch.linspace(0, m.T, 2 * int(m.T) + 1)
        self.dense = self.cache(self.eval_t)
        self.Bb_dense = m.basis(self.eval_t, m.Kb)
        self.Ba_dense = self.alpha_basis(self.eval_t)
        self.Ba_col = m.Ba_col if m.cfg.model == "M2" else self.alpha_basis(m.t_col[1:])
        self.phys_weight = (m.cfg.w_phys * m.tau[:, None]).sqrt() / (m.cfg.sigma_f * m.denom)
        self.time_derivative = None
        if m.cfg.model == "M0":
            t = m.t_col[1:]
            features, self.time_derivative = torch.func.jvp(self.features, (t,), (torch.ones_like(t),))
            torch.testing.assert_close(features, self.col[0][1:], atol=1e-14, rtol=1e-14)
        self.verify_checkpoint_cache(saved)

    def verify_checkpoint_cache(self, saved):
        m = self.model
        torch.testing.assert_close(saved["t_observations"], m.t_obs_all, atol=0, rtol=0)
        torch.testing.assert_close(saved["t_collocation"], m.t_col, atol=0, rtol=0)
        for label, table in (("observations", self.days[0]), ("collocation", self.col[0])):
            torch.testing.assert_close(saved["hidden_features"][label], table, atol=2e-15, rtol=2e-14)

    def features(self, t):
        return self.model.hidden_features(self.map_full, t)

    def cache(self, t):
        return self.features(t), (t / self.model.T).clamp_min(1e-300).log(), t > 0

    def full(self, free):
        return self.map_full.expand(*free.shape[:-1], -1).index_copy(-1, self.free, free)

    def parts(self, free):
        return {key: free[..., lo:hi] for key, (lo, hi) in self.blocks.items()}

    def initial(self, parts):
        return self.model.u0({"e0": parts["E0"]})

    def state_components(self, p, cache):
        features, time_log, positive = cache
        net = p["output"]
        size = self.width_in * self.width_out
        weights = net[..., :size].reshape(*net.shape[:-1], self.width_in, self.width_out)
        state = torch.softmax(features @ weights + net[..., None, size:] + self.model.c_u, dim=-1)
        w = (torch.exp(self.gate_exponent * time_log) * positive).unsqueeze(-1)
        return state, w, weights

    def state(self, p, cache):
        state, w, _ = self.state_components(p, cache)
        return (1 - w) * self.initial(p).unsqueeze(-2) + w * state

    def integer_state(self, p, rows=slice(None)):
        t = self.model.t_col[1:][rows]
        soft, w, weights = self.state_components(p, tuple(x[1:][rows] for x in self.col))
        logits_dt = self.time_derivative[rows] @ weights
        soft_dt = soft * (logits_dt - (soft * logits_dt).sum(dim=-1, keepdim=True))
        initial = self.initial(p)
        dt = w * soft_dt + (w * self.gate_exponent / t[:, None]) * (soft - initial)
        return (1 - w) * initial + w * soft, dt

    def alpha_basis(self, times):
        if self.model.Ka == 0:
            return None
        if self.model.Ka == 1:
            return torch.ones((len(times), 1))
        return self.model.basis(times, self.model.Ka)

    def alpha(self, p, basis):
        if self.model.Ka:
            return self.model.alpha_B(p["alpha"], basis)
        net = p["output"]
        return net.new_ones((*net.shape[:-1], len(self.eval_t)))

    def observation(self, p, cache):
        mean = self.state(p, cache)[..., 2:]
        eta = self.model.eta({"eta": p["eta"]})
        eff = self.model.effective_means(mean)
        sd = (self.model.noise_floor.square() + (eta.unsqueeze(-2) * eff).square()).sqrt()
        return mean, sd

    def physical(self, p, rows=None):
        m = self.model
        if rows is None:
            rows = slice(None)
        beta = m.beta_B(p["beta"], m.Bb_col[rows])
        if m.cfg.model == "M0":
            state, derivative = self.integer_state(p, rows)
        else:
            all_states = self.state(p, self.col)
            state = all_states[1:][rows]
            if rows == slice(None):
                derivative = m.caputo_l1(all_states, self.alpha(p, self.Ba_col))
            else:
                # Restrict L1 rows when differentiating a block of output residuals.
                order = self.alpha(p, self.Ba_col[rows])
                exponent = (1 - order)[:, None]
                left = (exponent * m.log_left[rows]).exp() * m.l1_lower[rows]
                right = (exponent * m.log_right[rows]).exp() * m.l1_strict[rows]
                derivative = ((-torch.lgamma(2 - order)).exp()[:, None] *
                              (left - right) * m.inv_tau) @ all_states.diff(dim=0)
        return state, derivative, derivative - m.rhs(state, beta)

    def terms(self, free):
        m = self.model
        p = self.parts(free)
        mean, sd = self.observation(p, self.obs)
        weighted = self.physical(p)[2] * self.phys_weight
        beta = p["beta"] - m.cb0
        alpha = p.get("alpha")
        alpha_loss = free.new_zeros(())
        if alpha is not None:
            alpha = alpha - m.ca0
            alpha_loss = 0.5 * alpha @ m.Qa @ alpha
        return dict(observation=gaussian_nll(m.y_obs, mean, sd).sum(), physics=0.5 * weighted.square().sum(),
                    network_prior=self.hidden_prior + 0.5 * m.cfg.w_reg * (p["output"] / self.output_std).square().sum(),
                    alpha_prior=alpha_loss, beta_prior=0.5 * beta @ m.Qb @ beta,
                    gate_prior=self.gate_prior,
                    e0_prior=0.5 * ((p["E0"][0] - m.e0_raw0) / m.cfg.e0_prior_sd).square(),
                    noise_prior=0.5 * ((p["eta"] - m.eta_raw0) / m.cfg.eta_raw_sd).square().sum())

    def potential(self, free):
        return sum(self.terms(free).values())

    def predict(self, free):
        p = self.parts(free)
        return self.alpha(p, self.Ba_dense), self.model.beta_B(p["beta"], self.Bb_dense), self.state(p, self.dense)

    def prior(self):
        m = self.model
        dimension = m.slices["eta"][0]
        base = SimpleNamespace(D=dimension, slices={k: v for k, v in m.slices.items() if k != "eta"},
                               cfg=m.cfg, net_u=m.net_u, p_raw0=m.p_raw0, e0_raw0=m.e0_raw0,
                               ca0=m.ca0, cb0=m.cb0, Qa=m.Qa, Qb=m.Qb)
        mean, q, b = v5.prior_geometry(base)
        take = self.free[self.free < dimension]
        if torch.count_nonzero(q[self.fixed][:, take]):
            raise ValueError("Prior couples fixed and free parameters")
        q, b = q[take][:, take], b[take][:, take]
        eta_sd = m.cfg.eta_raw_sd
        return (torch.cat((mean[take], torch.full((2,), m.eta_raw0))),
                torch.block_diag(q, torch.eye(2) / eta_sd**2),
                torch.block_diag(b, torch.eye(2) * eta_sd))


def verify_equivalence(last):
    m = last.model
    generator = torch.Generator().manual_seed(1748)
    checks = []
    for scale in (0.0, 0.005, 0.02, 0.05):
        free = (last.reference + scale * torch.randn(len(last.free), generator=generator)).requires_grad_()
        original = m.unpack(last.full(free))
        p = last.parts(free)
        torch.testing.assert_close(original["p"][0], last.gate_raw, atol=0, rtol=0)
        report = {"perturbation_raw_sd": scale}

        def compare(label, actual, expected, atol):
            torch.testing.assert_close(actual, expected, atol=atol, rtol=3e-9)
            delta = (actual - expected).detach()
            report[label] = {"max_abs": float(delta.abs().max()),
                             "relative_l2": float(delta.norm() / expected.detach().norm().clamp_min(1e-20))}

        for label, cache, times in (("state_obs", last.days, m.t_obs_all), ("state_col", last.col, m.t_col),
                                    ("state_dense", last.dense, last.eval_t)):
            compare(label, last.state(p, cache), m.state(original, times), 2e-14)
        if m.cfg.model == "M0":
            times = m.t_col[1:].detach().requires_grad_()
            expected = column_derivatives(m.state(original, times), times, True)
            compare("integer_derivative", last.integer_state(p)[1], expected, 2e-14)
        compare("four_physics_residuals", last.physical(p)[2], m.physical(original), 2e-14)
        old, new = m.terms(last.full(free)), last.terms(free)
        for key in old:
            compare(key, new[key], old[key], 2e-8)
        potential, prior = sum(new.values()), sum(old.values())
        compare("potential", potential, prior, 2e-8)
        compare("free_gradient", torch.autograd.grad(potential, free)[0],
                torch.autograd.grad(prior, free)[0], 2e-8)
        checks.append(report)
    return checks
