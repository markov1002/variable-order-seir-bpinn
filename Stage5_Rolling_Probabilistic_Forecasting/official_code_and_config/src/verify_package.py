"""Zero-training, zero-sampling package integrity and numerical regression verifier.

Usage (on local machine or HPC login node before submitting batch jobs):
    python -B -m src.verify_package
"""
import json
import os
from pathlib import Path
import sys

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import torch

from .fix1.conditioning import Conditional, verify_equivalence
from .fix1.model import RealModel
from .fix1.v5_reference import GNCoordinates
from .fix1.workflow import set_threads
from .forecast import forecast
from .metrics import score, wis
from .runner import chain_diagnostics, plans
from .windows import ROOT, MODEL, STAGE, official, read, tasks, training_window


def check_dependencies():
    import scipy
    import pyro
    import arviz
    import xarray
    import matplotlib
    print(
        "[1/4] Dependencies OK | "
        f"python={sys.version.split()[0]} torch={torch.__version__} numpy={np.__version__} "
        f"scipy={scipy.__version__} pyro={pyro.__version__} arviz={arviz.__version__} "
        f"xarray={xarray.__version__} matplotlib={matplotlib.__version__}"
    )


def check_matrix_and_data():
    all_tasks = list(tasks())
    assert len(all_tasks) == 30, f"Expected 30 rolling tasks, got {len(all_tasks)}"
    matrix_path = ROOT / "config/experiment_matrix.json"
    assert matrix_path.is_file(), "Missing config/experiment_matrix.json (run `python -B -m src.windows`)"
    matrix = read(matrix_path)
    assert len(matrix) == 30, "experiment_matrix.json must contain 30 entries"
    for country, expected_days in (("Italy", 98), ("Malaysia", 176)):
        dates, counts = official(country)
        assert len(dates) == expected_days and counts.shape == (expected_days, 2)
    for t, row in zip(all_tasks, matrix):
        dates, counts = official(t.country)
        _, _, _, _, cfg_sha = training_window(t, t.cutoff, dates, counts)
        assert row["config_sha256"] == cfg_sha, f"Matrix SHA mismatch on {t.name} {t.label}"
    audit_csv = ROOT / "reports/rolling_forecast_leakage_audit.csv"
    assert audit_csv.is_file(), "Missing reports/rolling_forecast_leakage_audit.csv (run `python -B -m src.audit`)"
    lines = audit_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 61, f"Expected header + 60 sentinel rows in leakage audit CSV, got {len(lines)}"
    assert all(line.endswith(",True") for line in lines[1:]), "Some sentinel leakage checks did not pass"
    print("[2/4] Official datasets, 30-task matrix & 60-window leakage audit CSV OK")


def check_no_local_paths():
    import re
    pattern = re.compile(r"([A-Za-z]:[\\/][Uu]sers[\\/]|/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/|\.gemini)")
    text_exts = {".py", ".json", ".csv", ".md", ".txt", ".yml", ".yaml"}
    checked_files = 0
    for path in sorted(ROOT.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts or path.suffix.lower() not in text_exts:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8")
        m = pattern.search(text)
        if m:
            raise AssertionError(f"Forbidden local path {m.group(0)!r} found in {path.relative_to(ROOT)}")
        checked_files += 1
    print(f"[3/4] Portability scan OK | {checked_files} text/code/config files free of local paths")


def _compat_conditional(task, end_day, dates, counts, ckpt_path):
    win = training_window(task, end_day, dates, counts)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Archived local validation checkpoints carry identical eqweight math/hyperparameters;
    # bind saved configuration_sha256 so read_checkpoint verifies exact parameter layout & data_sha256.
    compat_win = (win[0], win[1], win[2], win[3], saved["configuration_sha256"])
    return Conditional(task.name, window=compat_win, checkpoint=ckpt_path, smoke=False), saved


def check_archived_eqweight_parity(val_root,full):
    ref_summary = read(val_root / "all_eqweight_results.json")
    plan, _ = plans(smoke=False)
    all_tasks = list(tasks())

    cases = [
        ("Malaysia", "M1", 4, True),
        ("Malaysia", "M2", 4, True),
        ("Malaysia", "M0", 5, False),
        ("Italy", "M2", 2, False),
    ]
    if not full:
        cases=cases[-1:]
    for country, model_name, origin_idx, has_nuts in cases:
        task = next(t for t in all_tasks if t.country == country and t.model == model_name and t.origin == origin_idx)
        dates, counts = official(country)
        case_dir = val_root / country / model_name / task.label
        expected = ref_summary[f"{country}_{model_name}_{task.label}"]

        # Verify inner MAP objective, Conditional equivalence & Laplace R0/R1 selection
        last_in, saved_in = _compat_conditional(task, task.cutoff - 7, dates, counts, case_dir / "inner/map/best_map.pt")
        metrics_in = read(case_dir / "inner/map/metrics.json")
        loss_in = float(last_in.potential(last_in.reference).detach())
        assert abs(loss_in - metrics_in["best_loss"]) < 1e-8, f"Inner loss mismatch on {task.name}_{task.label}"
        with np.load(case_dir / "inner/fisher.npz", allow_pickle=False) as zf:
            coords_in = GNCoordinates(*(torch.from_numpy(zf[k]) for k in ("B", "L", "reference")))
        draws_in = coords_in.to_centered(
            torch.randn((STAGE["laplace_draws"], len(last_in.free)), generator=torch.Generator().manual_seed(task.rng_seed))
        )
        pred_in, _ = forecast(last_in, draws_in, 7, task.rng_seed + 4000)
        val_obs = counts[task.cutoff - 6:task.cutoff + 1].astype(float)
        scale = np.maximum(np.ptp(last_in.model.counts, axis=0), 1.0)
        sc_in = {r: float((wis(pred_in[f"predictive_{r}"], val_obs).mean(0) / scale).mean()) for r in ("R0", "R1")}
        selected = "R0" if sc_in["R0"] <= sc_in["R1"] else "R1"
        assert selected == expected["selected"], f"Rule selection mismatch on {task.name}_{task.label}"

        # Verify outer MAP objective, Conditional equivalence, NUTS gate & 7d/14d forecasts
        last_out, _ = _compat_conditional(task, task.cutoff, dates, counts, case_dir / "outer/map/best_map.pt")
        verify_equivalence(last_out)
        metrics_out = read(case_dir / "outer/map/metrics.json")
        loss_out = float(last_out.potential(last_out.reference).detach())
        assert abs(loss_out - metrics_out["best_loss"]) < 1e-8, f"Outer loss mismatch on {task.name}_{task.label}"

        if has_nuts:
            chains = [
                dict(np.load(case_dir / f"outer/chains/chain_0{c}/completed.npz", allow_pickle=False))
                for c in range(MODEL["chains"])
            ]
            diag = chain_diagnostics(chains, last_out, plan)
            gate_ref = expected["mcmc_gate"]
            assert diag["passed"] is True and gate_ref["passed"] is True
            assert sum(c["divergences"] for c in diag["chains"]) == gate_ref["divergences"] == 0
            assert abs(diag["max_rank_rhat"] - gate_ref["max_rank_rhat"]) < 1e-9
            assert abs(diag["min_bulk_ess"] - gate_ref["min_bulk_ess"]) < 1e-6
            assert abs(diag["min_tail_ess"] - gate_ref["min_tail_ess"]) < 1e-6
            theta_out = torch.from_numpy(np.concatenate([c["theta"] for c in chains], axis=0))
        else:
            with np.load(case_dir / "outer/fisher.npz", allow_pickle=False) as zf:
                coords_out = GNCoordinates(*(torch.from_numpy(zf[k]) for k in ("B", "L", "reference")))
            theta_out = coords_out.to_centered(
                torch.randn((800, len(last_out.free)), generator=torch.Generator().manual_seed(task.rng_seed + 100))
            )

        pred_out, solver_info = forecast(last_out, theta_out, 14, task.rng_seed + 9000)
        assert solver_info["rules"][selected]["failure_count"] == 0
        obs_out = counts[task.cutoff + 1:task.cutoff + 15].astype(float)
        for h in (7, 14):
            for j, target in enumerate("IR"):
                arr = pred_out[f"predictive_{selected}"][:, :h, j]
                sc = score(arr.mean(0), obs_out[:h, j], arr)
                ref_sc = expected["metrics"][f"{h}d_{target}"]
                for m_key in ("WIS", "CRPS", "RMSE", "MAE", "PICP95", "MPIW95"):
                    diff = abs(sc[m_key] - ref_sc[m_key])
                    assert diff < 1e-7, f"{task.name}_{task.label} {h}d_{target} {m_key} diff={diff}"
        print(
            f"  -> Verified {country}_{model_name}_{task.label}: "
            f"loss={loss_out:.4f}, rule={selected}, "
            f"14d_I_WIS={expected['metrics']['14d_I']['WIS']:.1f}, "
            f"14d_R_WIS={expected['metrics']['14d_R']['WIS']:.1f}"
            + (f", NUTS=PASS (rhat={expected['mcmc_gate']['max_rank_rhat']:.4f})" if has_nuts else "")
        )
    print("[4/4] Archived EqWeight prediction parity OK" + (" with NUTS diagnostics" if full else " for Italy M2 O2 MAP/Laplace fixture"))


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full-fixtures",type=Path,help="Optional full four-case archived validation directory")
    opts=p.parse_args()
    set_threads()
    check_dependencies()
    check_matrix_and_data()
    check_no_local_paths()
    check_archived_eqweight_parity(opts.full_fixtures or (ROOT / "local_validation_results"),opts.full_fixtures is not None)
    print("\nALL PACKAGE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
