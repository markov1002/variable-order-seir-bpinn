"""Pyro NUTS and instrumentation adapted from the validated V5-fix1 sampler."""
import math
import os
import time

import numpy as np
import torch

from .common import write_json
from .geometry import arrays


def peak_rss():
    if os.name == "nt":
        try:
            import psutil
        except ImportError:
            return 0
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def sample(chain, seed, last, rep, frozen, frozen_sha, attempt, done, plan):
    import pyro
    from pyro.infer import MCMC, NUTS

    warmup, samples = plan["warmup"], plan["samples"]
    dim = len(last.free)
    start = time.perf_counter()
    calls = 0
    previous_calls = 0
    setup_calls = 0
    rows, pending_z, pending_theta = [], [], []
    saved = 0
    timing = {}
    init = plan["initialization_scale"] * torch.randn(dim, generator=torch.Generator().manual_seed(seed))
    initial = init.clone().requires_grad_()
    initial_theta = rep.to_centered(initial)
    init_value = last.potential(initial_theta)
    init_grad, = torch.autograd.grad(init_value, initial)
    if not (torch.isfinite(init_value) and torch.isfinite(init_grad).all()):
        raise FloatingPointError(f"Chain {chain} initialization nonfinite at fixed dispersed start")
    arrays(attempt / "initial.npz", z=init.numpy(), theta=initial_theta.detach().numpy(),
                  potential=float(init_value.detach()), gradient=init_grad.numpy(), gate=last.gate_exponent.numpy(),
                  gate_raw=last.gate_raw.numpy())
    write_json(attempt / "initial.json", dict(chain=chain, seed=seed, radius=float(init.norm()),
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
        value = last.potential(rep.to_centered(z))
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
            torch.testing.assert_close(mass, torch.ones(dim), rtol=0, atol=0)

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
            arrays(attempt / f"draws_{saved:04d}_{end:04d}.npz", z=np.stack(pending_z), theta=np.stack(pending_theta),
                          config_sha256=np.array(frozen_sha))
            pending_z.clear()
            pending_theta.clear()
            saved = end
        if rows:
            arrays(attempt / "trace.npz", **{key: np.array([r[key] for r in rows]) for key in rows[0]})
        meta = dict(status=status, chain=chain, iterations=len(rows), saved_draws=saved,
                    elapsed_seconds=time.perf_counter()-start, total_potential_calls=calls, exact_resume=False)
        if error is not None:
            meta["error"] = repr(error)
        write_json(status_file, meta)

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
        pieces = last.terms(theta)
        ps = dict(total=sum(pieces.values()), **pieces)
        if not torch.isfinite(torch.stack(list(ps.values()))).all() or not math.isfinite(step) or step <= 0:
            raise FloatingPointError(f"Nonfinite posterior terms or step size at iteration {index}")
        alpha, beta = last.predict(theta)[:2]
        rows.append(dict(stage=int(draw), index=index, step_used=kernel.step_used, step_next=step,
                         potential_calls=n_calls, acceptance_probability=kernel.acceptance_probability,
                         actual_state_update=not torch.equal(z, prev_z), attempted_tree_depth=kernel.depth,
                         divergence=kernel.diverging, energy=kernel.initial_energy,
                         z_radius=float(z.norm()), z_jump=float((z-prev_z).norm()), theta_jump=float((theta-prev_theta).norm()),
                         alpha_jump_rmse=float((alpha-prev_alpha).square().mean().sqrt()), beta_jump_rmse=float((beta-prev_beta).square().mean().sqrt()),
                         **{f"log_{key}": -float(value) for key, value in ps.items()}))
        previous_calls, prev_theta, prev_z, prev_alpha, prev_beta = calls, theta, z.clone(), alpha, beta
        if draw:
            warmup_step = rows[warmup - 1]["step_next"]
            if step != warmup_step or kernel.step_used != warmup_step or (n_calls > (1 << plan["max_tree_depth"]) - 1):
                raise ValueError("Formal step size changed or potential count exceeded the configured tree-depth budget")
            pending_z.append(z.numpy().copy())
            pending_theta.append(theta.numpy().copy())
        if len(rows) == warmup:
            timing["warmup_end"] = time.perf_counter()
        if len(rows) == warmup + samples:
            timing["formal_end"] = time.perf_counter()
        if (not draw and (index+1) % plan["save_every"] == 0) or (draw and len(pending_z) >= plan["save_every"]) or len(rows) in (warmup, warmup+samples):
            persist("running")
        if len(rows) % 50 == 0 or len(rows) in (warmup, warmup+samples):
            recent = rows[-50:]
            print(f"chain{chain} {len(rows)}/{warmup+samples} step={step:.5g} calls(mean)={np.mean([r['potential_calls'] for r in recent]):.1f} "
                  f"elapsed={time.perf_counter()-start:.1f}s", flush=True)

    pyro.set_rng_seed(seed)
    kernel = TracedNUTS(potential_fn=potential, adapt_step_size=plan["adapt_step_size"],
                        adapt_mass_matrix=plan["adapt_mass_matrix"], full_mass=False,
                        target_accept_prob=plan["target_accept"], max_tree_depth=plan["max_tree_depth"], jit_compile=False)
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
        if theta.shape != (samples, dim) or not np.isfinite(theta).all():
            raise ValueError("Formal draws are incomplete")
        formal_div = [i for i, row in enumerate(rows[warmup:]) if row["divergence"]]
        pyro_div = mcmc.diagnostics()["divergences"]["chain 0"]
        if formal_div != pyro_div:
            raise ValueError("Formal divergence flags disagree with Pyro")
        mass = kernel.mass_matrix_adapter.inverse_mass_matrix[("z",)].numpy()
        np.testing.assert_array_equal(mass, np.ones(dim))
        arrays(done, z=formal, theta=theta, seed=seed, chain=chain, initial_z=init.numpy(), initial_theta=initial_theta.detach().numpy(),
                      config_sha256=np.array(frozen_sha), feature_sha256=np.array(frozen["feature_sha256"]),
                      geometry_sha256=np.array(frozen["geometry_sha256"]), inv_mass=mass, initial_step=kernel.initial_step,
                      setup_calls=setup_calls, total_calls=calls, wall_seconds=time.perf_counter()-start,
                      warmup_wall_seconds=timing["warmup_end"]-start,
                      formal_wall_seconds=timing["formal_end"]-timing["warmup_end"],
                      peak_rss_bytes=peak_rss(), smoke=frozen["smoke"], warmup=warmup, samples=samples,
                      final_step=rows[warmup - 1]["step_next"], complete=np.array(True),
                      conditioning_protocol=np.array(frozen["conditioning_protocol"]),
                      gate_raw=last.gate_raw.numpy(), gate_exponent=last.gate_exponent.numpy(),
                      **{key: np.array([r[key] for r in rows]) for key in rows[0]})
        persist("completed")
        print(f"chain{chain} completed: {samples} draws, {len(formal_div)} formal divergences, {calls} potential calls.", flush=True)
    except BaseException as error:
        persist("interrupted_or_failed", error)
        raise

