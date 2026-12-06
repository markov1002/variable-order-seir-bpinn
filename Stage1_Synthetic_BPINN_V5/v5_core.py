"""V5 last-layer conditional model and instrumented NUTS from the local pilot."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
SEEDS = (11, 22, 33, 44)
PLAN = dict(warmup=1000, samples=500, max_tree_depth=9, target_accept=0.8, save_every=25,
            seeds=list(SEEDS), adapt_mass_matrix=False, adapt_step_size=True, threads=1, dtype="float64",
            initialization_scale=0.5, hidden_map_seed=0, device="cpu", thinning=None)
TERM_KEYS = ("total", "observation", "physical", "output_prior", "alpha_prior", "beta_prior", "gate_prior")

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def load_v4():
    source = ROOT / "inputs" / "spline_frac_seir_bpinn_v4.py"
    spec = importlib.util.spec_from_file_location("v4_reference", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v4 = load_v4()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class LastLayer:
    def __init__(self, model, map_full):
        self.model = model
        self.map_full = map_full
        self.last = model.net_u.layout[-1]
        lo, hi = model.slices["u"]
        off, a, b = self.last
        if (model.D != 1281 or model.learn_e0 or len(model.net_u.layout) != 3
                or off + a * b + b != hi - lo or (a, b) != (32, 4)):
            raise ValueError("Unexpected V4 parameter layout")
        layer_indices = [torch.arange(lo + offset, lo + offset + width_in * width_out + width_out)
                         for offset, width_in, width_out in model.net_u.layout]
        self.fixed = torch.cat(layer_indices[:-1])
        self.blocks = {"output": layer_indices[-1]}
        self.blocks.update({label: torch.arange(*model.slices[key]) for label, key in (("gate", "p"), ("alpha", "a"), ("beta", "b"))})
        self.free = torch.cat(list(self.blocks.values()))
        if len(self.fixed) != 1120 or [len(i) for i in self.blocks.values()] != [132, 1, 8, 20]:
            raise ValueError("Incorrect block sizes")
        torch.testing.assert_close(torch.cat((self.fixed, self.free)).sort().values, torch.arange(model.D), atol=0, rtol=0)
        self.reference = map_full[self.free].contiguous()
        self.output_std = model.net_u.std[off:off + a * b + b]
        self.feature_sha = hashlib.sha256(map_full[self.fixed].numpy().tobytes()).hexdigest()
        self.obs = self.cache(model.t_obs)
        self.col = self.cache(model.t_col)
        self.eval = self.cache(torch.from_numpy(model.t_eval))
        self.days = self.cache(model.t_obs_all)
        self.phys_weight = (model.cfg.w_phys * model.tau).sqrt().unsqueeze(1) / model.cfg.sigma_f
        self.constant = model.cfg.w_reg * 0.5 * (map_full[self.fixed] / model.net_u.std[:off]).square().sum()
        lengths = [len(idx) for idx in self.blocks.values()]
        self.splits = lengths

    def cache(self, t):
        features = self.model.to_x(t)
        start = self.model.slices["u"][0]
        for offset, a, b in self.model.net_u.layout[:-1]:
            layer = self.map_full[start + offset:start + offset + a*b + b]
            features = torch.tanh(features @ layer[:a*b].view(a, b) + layer[a*b:])
        return features.contiguous(), torch.log((t / self.model.T).clamp_min(1e-300)), t > 0

    def full(self, theta):
        return self.map_full.expand(*theta.shape[:-1], -1).index_copy(-1, self.free, theta)

    def state(self, output, gate, cache):
        features, time_log, positive = cache
        _, a, b = self.last
        logits = features @ output[..., :a*b].reshape(*output.shape[:-1], a, b) + output[..., None, a*b:]
        state = torch.softmax(logits + self.model.c_u, -1)
        w = (torch.exp(self.model.p_exp(gate) * time_log) * positive).unsqueeze(-1)
        return (1 - w) * self.model.u0_fixed + w * state

    def residuals(self, theta):
        net, gate, a, b = theta.split(self.splits)
        model = self.model
        y = (model.y_obs - self.state(net, gate, self.obs)[:, model.obs_idx]) / model.sd_obs
        state = self.state(net, gate, self.col)
        phys = model.residual(state, model.alpha_B(a, model.Ba_col), model.beta_B(b, model.Bb_col))
        return y, phys

    def weighted(self, theta):
        y, phys = self.residuals(theta)
        return torch.cat((y.ravel(), (phys * self.phys_weight).ravel()))

    def terms(self, theta):
        net, gate, a, b = theta.split(self.splits)
        m = self.model
        data, phys = self.residuals(theta)
        da, db = a - m.ca0, b - m.cb0
        pieces = (0.5 * data.square().sum(), m.cfg.w_phys * 0.5 * (m.tau[:, None] * (phys / m.cfg.sigma_f).square()).sum(0).sum(),
                  m.cfg.w_reg * 0.5 * (net / self.output_std).square().sum(),
                  0.5 * da @ (m.Qa @ da), 0.5 * db @ (m.Qb @ db), 0.5 * ((gate[0] - m.p_raw0) / m.cfg.p_prior_sd).square())
        return torch.stack((sum(pieces), *pieces))

    def predict(self, theta):
        net, gate, a, b = theta.split(self.splits, dim=-1)
        m = self.model
        return (m.alpha_B(a, m.Ba_eval), m.beta_B(b, m.Bb_eval), self.state(net, gate, self.eval),
                self.state(net, gate, self.days), m.p_exp(gate[..., 0]))


def check_close(actual, expected, atol=1e-9, rtol=1e-9):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return float((actual - expected).abs().max().detach())


def make_geometry(last, output):
    m = last.model
    mu_all, q_all, b_all = v4.prior_geometry(m)
    mu, q = mu_all[last.free], q_all[last.free][:, last.free]
    fixed_cross = q_all[last.free][:, last.fixed]
    if torch.count_nonzero(fixed_cross):
        raise ValueError("Unexpected coupling between fixed and free prior blocks")
    identity = torch.eye(len(mu))
    b = torch.linalg.solve_triangular(torch.linalg.cholesky(q).T, identity, upper=True)
    whiten = check_close(b.T @ q @ b, identity, atol=1e-12, rtol=1e-12)
    check_close(b, b_all[last.free][:, last.free], 1e-12, 1e-12)
    from torch.func import jvp, vmap
    x0 = torch.zeros_like(mu)

    def weighted(x):
        return last.weighted(last.reference + b @ x)

    def column(direction):
        return jvp(weighted, (x0,), (direction,))[1]

    jac = torch.cat([vmap(column)(rows) for rows in identity.split(8)], 0).T.contiguous()
    h = identity + jac.T @ jac
    h = (h + h.T) / 2
    l = torch.linalg.cholesky(h)
    rep = v4.GNCoordinates(b, l, last.reference)
    generator = torch.Generator().manual_seed(4109)
    direction = torch.randn(len(mu), generator=generator)
    direction /= direction.norm()
    coarse = 1e-4
    coarse_fd = (weighted(coarse*direction) - weighted(-coarse*direction)) / (2*coarse)
    step = 1e-5
    fd = (weighted(step*direction) - weighted(-step*direction)) / (2*step)
    directional = jac @ direction
    # Tiny initial V4 mesh intervals amplify cancellation in finite differences.
    relative_fd = float((directional - fd).norm() / directional.norm())
    if relative_fd > 1e-5:
        raise ValueError(f"Jacobian finite-difference relative directional error {relative_fd}")
    reverse_point = x0.detach().clone().requires_grad_()
    probe = torch.randn(len(fd), generator=generator)
    reverse, = torch.autograd.grad(weighted(reverse_point).dot(probe), reverse_point)
    reverse_error = check_close(reverse, jac.T @ probe, 2e-7, 2e-9)
    z = torch.randn(len(mu), generator=generator)
    errors = {"prior_whitening_max_abs": whiten, "cholesky_relative_error": float((l @ l.T - h).norm() / h.norm()),
              "jacobian_fd_direction_max_abs": float((jac @ direction - fd).abs().max()),
              "jacobian_fd_steps": [coarse, step], "jacobian_coarse_fd_max_abs": float((jac @ direction - coarse_fd).abs().max()),
              "jacobian_fd_relative_l2": relative_fd, "jacobian_reverse_mode_max_abs": reverse_error,
              "roundtrip_sampler_max_abs": check_close(rep.to_sampler(rep.to_centered(z)), z, 2e-8, 2e-8),
              "log_abs_det_omitted_constant": rep.log_abs_det}
    if errors["cholesky_relative_error"] > 1e-12:
        raise ValueError("Cholesky reconstruction mismatch")
    eig = torch.linalg.eigvalsh(h)
    errors.update(gn_min_eigenvalue=float(eig[0]), gn_max_eigenvalue=float(eig[-1]), damping=0)
    v4.atomic_npz(output, fixed_indices=last.fixed.numpy(),
                  free_indices=last.free.numpy(), fixed_hidden=last.map_full[last.fixed].numpy(),
                  theta_map=last.reference.numpy(), theta_map_full=last.map_full.numpy(), prior_mean=mu.numpy(),
                  Q=q.numpy(), B=b.numpy(), J=jac.numpy(), H0=h.numpy(), L=l.numpy(), A=rep.A.numpy(),
                  t_col=m.t_col.numpy(), t_eval=m.t_eval, feature_hash=np.array(last.feature_sha))
    return rep, errors


def verify_conditioning(last, rep):
    m = last.model
    report = []
    gen = torch.Generator().manual_seed(1748)
    for scale in (0., 0.005, 0.02, 0.05):
        free = (last.reference + scale * torch.randn(len(last.reference), generator=gen)).requires_grad_()
        full = last.full(free)
        param = m.unpack(full)
        raw = m.losses(param)
        target = m.total(raw)
        ours = last.terms(free)
        og, = torch.autograd.grad(ours[0], free)
        vg, = torch.autograd.grad(target, free)
        net, gate, a, b = free.split(last.splits)
        p = last.predict(free)
        old_residual = m.residual_terms(param)
        new_residual = last.residuals(free)
        report.append(dict(scale=scale, state_eval=check_close(p[2], m.state(param, torch.from_numpy(m.t_eval)), 1e-13, 1e-13),
                           state_collocation=check_close(last.state(net, gate, last.col), m.state(param, m.t_col), 1e-13, 1e-13),
                           state_obs=check_close(last.state(net, gate, last.obs), m.state(param, m.t_obs), 1e-13, 1e-13),
                           alpha=check_close(p[0], m.alpha_B(param["a"], m.Ba_eval), 1e-13, 1e-13),
                           beta=check_close(p[1], m.beta_B(param["b"], m.Bb_eval), 1e-13, 1e-13),
                           gate=check_close(p[4], m.p_exp(param["p"][0]), 1e-13, 1e-13),
                           observed_residual=check_close(new_residual[0], old_residual[0]),
                           physical_residual=check_close(new_residual[1], old_residual[1]),
                           observation_loss=check_close(ours[1], raw["data"]),
                           weighted_residual=check_close(last.weighted(free), m.weighted_residual(full)),
                           constant_adjusted_potential=check_close(ours[0] + last.constant, target, atol=2e-8),
                           gradient_max_abs=check_close(og, vg, atol=2e-8)))
    z = (0.5 * torch.randn(len(last.reference), generator=gen)).requires_grad_()
    free = rep.to_centered(z)
    terms = last.terms(free)
    g, = torch.autograd.grad(terms[0], free, retain_graph=True)
    gz, = torch.autograd.grad(terms[0], z)
    if not torch.isfinite(terms).all() or not torch.isfinite(gz).all():
        raise FloatingPointError("Nonfinite transformed objective")
    return {"conditional_checks": report, "hidden_prior_constant": float(last.constant),
            "chain_rule_max_abs": check_close(gz, rep.A.T @ g, atol=1e-9),
            "free_indices": last.free.tolist(), "fixed_dimensions": len(last.fixed),
            "full_dimensions": m.D, "free_dimensions": len(last.free),
            "physics_points": len(m.tau), "feature_sha256": last.feature_sha}


def _sample(chain, seed, last, rep, frozen, frozen_sha, attempt, done, warmup, samples):
    import pyro
    from pyro.infer import MCMC, NUTS

    start = time.perf_counter()
    calls = 0
    previous_calls = 0
    setup_calls = 0
    rows, pending_z, pending_theta = [], [], []
    saved = 0
    init = PLAN["initialization_scale"] * torch.randn(161, generator=torch.Generator().manual_seed(seed))
    initial = init.clone().requires_grad_()
    initial_theta = rep.to_centered(initial)
    init_value = last.terms(initial_theta)[0]
    init_grad, = torch.autograd.grad(init_value, initial)
    if not (torch.isfinite(init_value) and torch.isfinite(init_grad).all()):
        raise FloatingPointError(f"Chain {chain} initialization nonfinite at fixed dispersed start")
    v4.atomic_npz(attempt / "initial.npz", z=init.numpy(), theta=initial_theta.detach().numpy(),
                  potential=float(init_value.detach()), gradient=init_grad.numpy(), gate=last.model.p_exp(initial_theta[132]).detach().numpy())
    v4.atomic_json(attempt / "initial.json", dict(chain=chain, seed=seed, radius=float(init.norm()),
                   potential=float(init_value.detach()), grad_l2=float(init_grad.norm()), grad_inf=float(init_grad.abs().max()),
                   config_sha256=frozen_sha, feature_sha256=frozen["feature_sha256"], geometry_sha256=frozen["geometry_sha256"]))
    status_file = attempt / "status.json"

    def finite_grad(grad):
        if not torch.isfinite(grad).all():
            raise FloatingPointError(f"Nonfinite sampler gradient at potential call {calls}")
        return grad

    def potential(params):
        nonlocal calls
        calls += 1
        z = params["z"]
        value = last.terms(rep.to_centered(z))[0]
        if not torch.isfinite(value):
            raise FloatingPointError(f"Nonfinite potential at call {calls}")
        if z.requires_grad:
            z.register_hook(finite_grad)
        return value

    class TracedNUTS(NUTS):
        def setup(self, warmup_steps, *args, **kwargs):
            nonlocal setup_calls, previous_calls
            super().setup(warmup_steps, *args, **kwargs)
            self.initial_step = float(self.step_size)
            setup_calls = previous_calls = calls
            self.tree_nesting = 0
            mass = self.mass_matrix_adapter.inverse_mass_matrix[("z",)]
            torch.testing.assert_close(mass, torch.ones(161), rtol=0, atol=0)

        def _sample_r(self, name):
            r, unscaled = super()._sample_r(name)
            if name.startswith("r_t="):
                _, pe, _ = self._fetch_from_cache()
                self.initial_energy = float(pe + self._kinetic_energy(unscaled))
            return r, unscaled

        def _build_tree(self, z, r, z_grads, log_slice, direction, tree_depth, energy_current):
            root = self.tree_nesting == 0
            self.tree_nesting += 1
            try:
                tree = super()._build_tree(z, r, z_grads, log_slice, direction, tree_depth, energy_current)
            finally:
                self.tree_nesting -= 1
            if root:
                self.depth = tree_depth + 1
                self.diverging = bool(tree.diverging)
                self.sums = self.sums + float(tree.sum_accept_probs)
                self.proposals += int(tree.num_proposals)
            return tree

        def sample(self, params):
            self.step_used = float(self.step_size)
            self.depth, self.diverging, self.sums, self.proposals = 0, False, 0., 0
            self.initial_energy = math.nan
            previous = self._mean_accept_prob
            draw = super().sample(params)
            n = self._t if self._t <= self._warmup_steps else self._t - self._warmup_steps
            actual = self.sums / self.proposals
            expected = previous + n * (self._mean_accept_prob - previous)
            if not math.isclose(actual, expected, rel_tol=0, abs_tol=2e-10):
                raise ValueError("Pyro acceptance-statistic instrumentation mismatch")
            self.acceptance_probability = actual
            return draw

    def persist(status, error=None):
        nonlocal saved
        if pending_z:
            end = saved + len(pending_z)
            v4.atomic_npz(attempt / f"draws_{saved:04d}_{end:04d}.npz", z=np.stack(pending_z), theta=np.stack(pending_theta),
                          config_sha256=np.array(frozen_sha))
            pending_z.clear()
            pending_theta.clear()
            saved = end
        if rows:
            v4.atomic_npz(attempt / "trace.npz", **{key: np.array([r[key] for r in rows]) for key in rows[0]})
        meta = dict(status=status, chain=chain, iterations=len(rows), saved_draws=saved,
                    elapsed_seconds=time.perf_counter()-start, total_potential_calls=calls, exact_resume=False)
        if error is not None:
            meta["error"] = repr(error)
        v4.atomic_json(status_file, meta)

    prev_theta = initial_theta.detach()
    prev_z = init
    prev_alpha, prev_beta = (x.detach() for x in last.predict(prev_theta)[:2])

    @torch.no_grad()
    def hook(kernel, params, stage, index):
        nonlocal previous_calls, prev_theta, prev_z, prev_alpha, prev_beta
        z = params["z"].detach()
        theta = rep.to_centered(z)
        if not torch.isfinite(theta).all() or not math.isfinite(kernel.initial_energy):
            raise FloatingPointError(f"Nonfinite state or Hamiltonian at chain {chain}, iteration {index}")
        draw = stage.lower().startswith("sample")
        step = float(kernel.step_size)
        n_calls = calls - previous_calls
        ps = last.terms(theta)
        if not torch.isfinite(ps).all() or not math.isfinite(step) or step <= 0:
            raise FloatingPointError(f"Nonfinite posterior terms or step size at iteration {index}")
        alpha, beta = last.predict(theta)[:2]
        rows.append(dict(stage=int(draw), index=index, step_used=kernel.step_used, step_next=step,
                         potential_calls=n_calls, acceptance_probability=kernel.acceptance_probability,
                         actual_state_update=not torch.equal(z, prev_z), attempted_tree_depth=kernel.depth,
                         divergence=kernel.diverging, energy=kernel.initial_energy,
                         z_radius=float(z.norm()), z_jump=float((z-prev_z).norm()), theta_jump=float((theta-prev_theta).norm()),
                         alpha_jump_rmse=float((alpha-prev_alpha).square().mean().sqrt()), beta_jump_rmse=float((beta-prev_beta).square().mean().sqrt()),
                         **{f"log_{key}": -float(value) for key, value in zip(TERM_KEYS, ps)}))
        previous_calls, prev_theta, prev_z, prev_alpha, prev_beta = calls, theta, z.clone(), alpha, beta
        if draw:
            warmup_step = rows[warmup - 1]["step_next"]
            if step != warmup_step or kernel.step_used != warmup_step or n_calls > 511:
                raise ValueError("Formal step size changed or potential count exceeded the 511-call budget")
            pending_z.append(z.numpy().copy())
            pending_theta.append(theta.numpy().copy())
        if (not draw and (index+1) % 25 == 0) or (draw and len(pending_z) >= 25) or len(rows) in (warmup, warmup+samples):
            persist("running")
        if len(rows) % 50 == 0 or len(rows) in (warmup, warmup+samples):
            recent = rows[-50:]
            print(f"chain{chain} {len(rows)}/{warmup+samples} step={step:.5g} calls(mean)={np.mean([r['potential_calls'] for r in recent]):.1f} "
                  f"elapsed={time.perf_counter()-start:.1f}s", flush=True)

    pyro.set_rng_seed(seed)
    kernel = TracedNUTS(potential_fn=potential, adapt_step_size=True, adapt_mass_matrix=False, full_mass=False,
                        target_accept_prob=PLAN["target_accept"], max_tree_depth=PLAN["max_tree_depth"], jit_compile=False)
    mcmc = MCMC(kernel, num_samples=samples, warmup_steps=warmup, initial_params={"z": init}, hook_fn=hook, disable_progbar=True)
    try:
        persist("running")
        mcmc.run()
        formal = mcmc.get_samples()["z"].numpy()
        persist("running")
        if len(rows) != warmup+samples or sum(r["stage"] for r in rows) != samples or calls != setup_calls + sum(r["potential_calls"] for r in rows):
            raise ValueError("Sampling accounting mismatch")
        archive_z, archive_theta = [], []
        for path in sorted(attempt.glob("draws_*.npz")):
            with np.load(path, allow_pickle=False) as data:
                archive_z.append(data["z"])
                archive_theta.append(data["theta"])
        np.testing.assert_array_equal(formal, np.concatenate(archive_z))
        theta = np.concatenate(archive_theta)
        if theta.shape != (samples, 161) or not np.isfinite(theta).all():
            raise ValueError("Formal draws are incomplete")
        formal_div = [i for i, row in enumerate(rows[warmup:]) if row["divergence"]]
        pyro_div = mcmc.diagnostics()["divergences"]["chain 0"]
        if formal_div != pyro_div:
            raise ValueError("Formal divergence flags disagree with Pyro")
        mass = kernel.mass_matrix_adapter.inverse_mass_matrix[("z",)].numpy()
        np.testing.assert_array_equal(mass, np.ones(161))
        v4.atomic_npz(done, z=formal, theta=theta, seed=seed, chain=chain, initial_z=init.numpy(), initial_theta=initial_theta.detach().numpy(),
                      config_sha256=np.array(frozen_sha), feature_sha256=np.array(frozen["feature_sha256"]),
                      geometry_sha256=np.array(frozen["geometry_sha256"]), inv_mass=mass, initial_step=kernel.initial_step,
                      setup_calls=setup_calls, total_calls=calls, wall_seconds=time.perf_counter()-start, complete=np.array(True),
                      **{key: np.array([r[key] for r in rows]) for key in rows[0]})
        persist("completed")
        print(f"chain{chain} completed: {samples} draws, {len(formal_div)} formal divergences, {calls} potential calls.", flush=True)
    except BaseException as error:
        persist("interrupted_or_failed", error)
        raise


