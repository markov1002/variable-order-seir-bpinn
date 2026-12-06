"""Local, read-only supplemental checks on two narrow archive paths."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np

from verify_l1 import setup, grid, metrics, apply_reference, observed_orders, save_csv, sha


def stage1(args, syn, klass):
    model_path = args.root/"Stage1_Synthetic_BPINN_V5/inputs/model.json"
    meta = json.loads(model_path.read_text(encoding="utf-8"))
    cfg = meta["model"]
    if not args.stage1_input.exists():
        print("Stage 1 frozen input unavailable", flush=True)
        return
    assert sha(args.stage1_input) == meta["file_sha256"]["data.npz"]
    v5 = sys.modules[klass.__module__]
    with np.load(args.stage1_input, allow_pickle=False) as source:
        t, u = source["t_fine"], source["u_fine"]
        initial_gap = float(np.max(np.abs(u[0] - source["u0"])))
    rows = []
    for label, times in (("uniform_0.25", grid(cfg["T"], .25)),
                         ("uniform_0.05", grid(cfg["T"], .05)),
                         ("official_graded", v5.make_mesh(cfg["T"], cfg["col_h"], cfg["col_tg"],
                                                          cfg["col_ng"], cfg["col_r"]))):
        states = np.column_stack([np.interp(times, t, col) for col in u.T])
        right = times[1:]
        alpha = v5.alpha_true_fn(right, cfg["alpha_profile"])
        beta = v5.beta_true_fn(right)
        estimated = apply_reference(klass, times, states, alpha)
        force = syn.rhs(states[1:], beta, cfg["sigma"], cfg["gamma"], np.stack)
        rows.append(dict(grid=label, nodes=len(times), fine_export_nodes=len(t),
                         fine_export_min_step=float(np.min(np.diff(t))),
                         fine_export_max_step=float(np.max(np.diff(t))),
                         frozen_initial_max_gap=initial_gap,
                         max_frozen_mass_error=float(np.max(np.abs(u.sum(axis=1)-1))),
                         frozen_min_state=float(u.min()), **metrics(estimated, force)))
    save_csv(args.out, "stage1_frozen_data_residual.csv", rows)


def forecast_sensitivity(args, cfg, syn, solver):
    # Use a common archived D2 history to hold the trajectory function fixed.
    with np.load(args.root/"Stage2_Cross_Identification/data/evaluation/D2.npz",
                 allow_pickle=False) as ref:
        t, u = ref["time"], ref["state"]
    rows = []
    for cutoff in (43, 63, 83):
        all_paths = {}
        a = syn.true_alpha("D2", np.array([cutoff],dtype=float))
        for h in (.25,.125,.0625,.03125,.015625):
            t_prefix = grid(cutoff,h)
            t_future = cutoff+np.arange(1,round(14/h)+1)*h
            history = np.column_stack([np.interp(t_prefix,t,col) for col in u.T])
            result, _, bad = solver.advance(history[None], a,
                                            syn.true_beta(t_future)[None], cfg["sigma"], cfg["gamma"], h)
            if bad:
                raise RuntimeError(bad)
            all_paths[h] = result[0,round(1/h)-1::round(1/h)]
        reference = all_paths[.015625]
        for h, path in all_paths.items():
            for n, compartment in enumerate("SEIR"):
                row = dict(cutoff=cutoff, h=h, reference_h=.015625, source_history_h=.01,
                           compartment=compartment, **metrics(path[:,n],reference[:,n]))
                previous = next((p for p in rows if p["cutoff"] == cutoff and p["h"] == 2*h and
                                 p["compartment"] == compartment), None)
                observed_orders(row, previous)
                rows.append(row)
    save_csv(args.out, "stage5_forecast_step_sensitivity.csv", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage1-input", required=True, type=Path)
    args = parser.parse_args()
    config, _, syn, solver, klasses, _ = setup(args.root.resolve())
    stage1(args, syn, klasses["V5"])
    forecast_sensitivity(args, config, syn, solver)
    print("Supplemental checks finished")


if __name__ == "__main__":
    main()

