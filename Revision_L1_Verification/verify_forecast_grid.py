"""Integration checks for the unmodified EqWeight forecast orchestration."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import importlib

import numpy as np
import torch

from verify_l1 import setup, save_csv


class SyntheticLastLayer:
    def __init__(self, config, syn, state, cutoff, horizon, fraction_shift):
        self.syn, self.state_values = syn, state
        self.time = np.arange(len(state)) * .25
        self.cached_times = []
        self.model = SimpleNamespace(T=float(cutoff), sigma=config["sigma"], gamma=config["gamma"],
                                     Kb=20, cfg=SimpleNamespace(model="M2", N=config["population"]))
        self.model.counts = state[:cutoff*4+1:4, 2:].copy()*self.model.cfg.N
        self.model.counts[-1] += fraction_shift*self.model.cfg.N
        self.model.basis = lambda times, k: times
        self.model.beta_B = lambda raw, times: torch.from_numpy(syn.true_beta(times.numpy()))[None, :]
        self.model.eta = lambda params: torch.ones((1,2))

    def cache(self, times):
        self.cached_times.append(times.numpy().copy())
        return times

    def alpha_basis(self, times):
        return times

    def parts(self, theta):
        return {"beta": theta, "eta": theta}

    def state(self, params, times):
        return torch.from_numpy(self.state_values[np.rint(4*times.numpy()).astype(int)])[None,:,:]

    def alpha(self, params, times):
        return torch.from_numpy(self.syn.true_alpha("D2", times.numpy()))[None,:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config, _, syn, solver, _, _ = setup(args.root.resolve())
    api = importlib.import_module("verified_stage5.forecast")
    _, u, _ = syn.trajectory("D2", .25, config)
    rows = []
    for cutoff in (43,63,83):
        shift = np.array([1e-4,2e-4])
        last = SyntheticLastLayer(config, syn, u, cutoff, 14, shift)
        def fixed_beta(beta_end, beta_start, s_tc, sigma, gamma, days, rule, trend, damping):
            return syn.true_beta(cutoff+days)[None,:]
        def zero_innovations(y_train, daily, horizon, max_origins):
            return np.zeros((len(daily), horizon, 2))
        with patch.object(api, "continuation", fixed_beta), patch.object(api, "causal_h_scale", zero_innovations):
            payload, diagnostics = api.forecast(last, torch.zeros((1,1)), 14, 0)
        times = payload["substeps"]
        h = .25
        prefix = u[None,:cutoff*4+1]
        a = syn.true_alpha("D2", np.array([cutoff], dtype=float))
        direct, _, failed = solver.advance(prefix, a, syn.true_beta(times)[None,:],
                                           config["sigma"], config["gamma"], h)
        assert not failed
        np.testing.assert_array_equal(last.cached_times[0], np.arange(cutoff*4+1)*h)
        np.testing.assert_array_equal(times, cutoff+np.arange(1,57)*h)
        np.testing.assert_array_equal(payload["days"], times[3::4])
        np.testing.assert_array_equal(payload["alpha_future"], np.full((1,56), a[0]))
        for rule in ("R0","R1"):
            x = payload["latent_"+rule]
            y = payload["predictive_"+rule]/config["population"]
            assert diagnostics["rules"][rule]["failure_count"] == 0
            np.testing.assert_array_equal(x, direct)
            np.testing.assert_allclose(y-x[:,3::4,2:], np.broadcast_to(shift,y.shape), atol=5e-16, rtol=0)
            rows.append(dict(cutoff=cutoff, rule=rule, history_nodes=len(last.cached_times[0]),
                             last_history_day=float(last.cached_times[0][-1]), first_future_day=float(times[0]),
                             last_future_day=float(times[-1]), latent_max_abs_vs_direct=float(np.max(np.abs(x-direct))),
                             observation_shift_i=float((y-x[:,3::4,2:])[0,0,0]),
                             observation_shift_r=float((y-x[:,3::4,2:])[0,0,1]),
                             max_abs_observation_shift_error=float(np.max(np.abs(y-x[:,3::4,2:]-shift))),
                             failures=diagnostics["rules"][rule]["failure_count"]))
    save_csv(args.out, "forecast_grid_and_anchor.csv", rows)
    print("EqWeight forecast grid/anchor checks finished", flush=True)


if __name__ == "__main__":
    main()

