"""Restartable prefix MAP, nested rule selection, 4-chain Pyro NUTS and evaluation.

Scheduler-agnostic entrypoint supporting:
  1. Six-group mode:      python -B -u -m src.runner Italy_M2
  2. Single-cutoff mode:  python -B -u -m src.runner Malaysia_M2 --origin 4
  3. Array-index mode:    python -B -u -m src.runner --task-index 28   (0..29)
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import hashlib
import multiprocessing
import os
import shutil
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import torch

from .fix1.common import write_json
from .fix1.conditioning import Conditional
from .fix1.geometry import prepare
from .fix1.sampling import sample, peak_rss
from .fix1.train import train
from .fix1.v5_reference import GNCoordinates
from .fix1.workflow import set_threads, lock, load_prepared, identity, validate_chain, chain_file
from .forecast import forecast, select_rule, save_forecast
from .windows import ROOT, RESULTS, MODEL, STAGE, read, sha, tasks, official, training_window


def plans(smoke, tier=0):
    source = read(ROOT / "config/vendor/sampling_plan.json")
    plan = dict(source["sampler"], **{k: MODEL[k] for k in ("chains", "warmup", "samples", "target_accept", "max_tree_depth")})
    if smoke:
        plan.update({k: v for k, v in MODEL["smoke"].items() if k != "laplace_draws"})
        plan["save_every"] = 4
    elif tier > 0:
        escalations = source.get("escalations", [])
        if tier > len(escalations):
            raise ValueError(f"Unsupported sampling escalation tier {tier}")
        plan.update(escalations[tier - 1])
    return plan, source["polish"]


def get_last(task, end, data, out, smoke):
    window = training_window(task, end, *data)
    return Conditional(task.name, window=window, checkpoint=out / "map/best_map.pt", smoke=smoke)


def ensure_map(task, end, data, out, smoke):
    window = training_window(task, end, *data)
    train(task.name, out / "map", smoke=smoke, window=window)
    return get_last(task, end, data, out, smoke)


def ensure_fisher(last, out, smoke):
    _, polish = plans(smoke)
    if not (out / "prepared.json").exists():
        prepare(last, out, polish, smoke)
    return load_prepared(last, out, smoke, polish)


def coordinates(path, last):
    with np.load(path / "fisher.npz", allow_pickle=False) as z:
        if (not np.array_equal(z["free_indices"], last.free.numpy())
                or not np.array_equal(z["fixed_values"], last.map_full[last.fixed].numpy())
                or z["L"].shape != (len(last.free), len(last.free))):
            raise ValueError("Fisher does not belong to this window")
        return GNCoordinates(*(torch.from_numpy(z[k]) for k in ("B", "L", "reference")))


def nested(task, data, out, smoke):
    end = task.cutoff - STAGE["validation_horizon"]
    fit = out / "inner"
    last = ensure_map(task, end, data, fit, smoke)
    prep = ensure_fisher(last, fit, smoke)
    # Selection has a separate provenance from the inner training contract.
    valid = data[1][end + 1:task.cutoff + 1]
    marker = out / "rule_selection.json"
    sig = identity(prep, dict(validation=valid.tolist(), seed=task.rng_seed, smoke=smoke))
    if marker.exists():
        row = read(marker)
        if row.get("validated") and row["selection_contract"] == sig:
            return row
    coords = coordinates(fit, last)
    count = MODEL["smoke"]["laplace_draws"] if smoke else STAGE["laplace_draws"]
    z = torch.randn((count, len(last.free)), generator=torch.Generator().manual_seed(task.rng_seed))
    draws = coords.to_centered(z)
    try:
        row = select_rule(last, draws, valid, task.rng_seed + 4000, out)
    except BaseException as e:
        write_json(fit / "laplace_failure.json", dict(reason=repr(e), fisher=read(fit / "fisher_validation.json")))
        raise
    row.update(selection_contract=sig, validated_dates=list(data[0][end + 1:task.cutoff + 1]),
               fisher=read(fit / "fisher_validation.json"), smoke=smoke)
    write_json(marker, row)
    return row


def _inner_worker(task, out, smoke):
    set_threads()
    data = official(task.country)
    nested(task, data, out, smoke)


def _outer_map_worker(task, out, smoke):
    set_threads()
    data = official(task.country)
    last = ensure_map(task, task.cutoff, data, out, smoke)
    ensure_fisher(last, out, smoke)


def worker(task, out, index, smoke, tier=0):
    set_threads()
    data = official(task.country)
    last = get_last(task, task.cutoff, data, out, smoke)
    plan, polish = plans(smoke, tier=tier)
    prep = load_prepared(last, out, smoke, polish)
    contract = identity(prep, plan)
    done = chain_file(out, index)
    if done.exists():
        validate_chain(done, index, plan, contract, last, smoke)
        return
    attempt = done.parent / "attempts" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
    attempt.mkdir(parents=True)
    feature = hashlib.sha256(last.map_full[last.hidden_indices].numpy().tobytes()).hexdigest()
    write_json(attempt / "contract.json", dict(plan=plan, contract_sha256=contract, exact_resume=False, **prep))
    sample(index, plan["seeds"][index], last, coordinates(out, last), dict(prep, feature_sha256=feature),
           contract, attempt, done, plan)
    validate_chain(done, index, plan, contract, last, smoke)


def draw_chains(task, last, out, prep, smoke, only_chain=None, tier=0):
    plan, _ = plans(smoke, tier=tier)
    contract = identity(prep, plan)
    if only_chain is not None:
        worker(task, out, only_chain, smoke, tier=tier)
        return None
    ctx = multiprocessing.get_context("spawn")
    workers = []
    start = time.perf_counter()
    try:
        for i in range(plan["chains"]):
            done = chain_file(out, i)
            if done.exists():
                validate_chain(done, i, plan, contract, last, smoke)
                continue
            p = ctx.Process(target=worker, args=(task, out, i, smoke, tier))
            p.start()
            workers.append(p)
        for p in workers:
            p.join()
        if any(p.exitcode for p in workers):
            raise RuntimeError(f"Chain failure {[(p.pid, p.exitcode) for p in workers]}")
    finally:
        for p in workers:
            if p.is_alive():
                p.terminate()
                p.join()
    output = []
    for i in range(plan["chains"]):
        p = chain_file(out, i)
        validate_chain(p, i, plan, contract, last, smoke)
        with np.load(p, allow_pickle=False) as z:
            output.append(dict(z))
    if workers or not (out / "parallel.json").exists():
        write_json(out / "parallel.json", dict(
            worker_count=len(workers),
            elapsed_seconds=time.perf_counter() - start,
            pid=[p.pid for p in workers],
            peak_coordinator_bytes=peak_rss(),
            sum_chain_peak_bytes=sum(int(c["peak_rss_bytes"]) for c in output),
        ))
    return output


def chain_diagnostics(chains, last, plan, tier=0):
    import arviz as az
    import xarray as xr
    a = np.stack([x["theta"] for x in chains])
    with torch.no_grad():
        alpha, beta, _ = last.predict(torch.from_numpy(a.reshape(-1, a.shape[-1])))
    f = np.concatenate([a, alpha.numpy().reshape(*a.shape[:2], -1), beta.numpy().reshape(*a.shape[:2], -1)], axis=-1)
    x = xr.Dataset({"x": (("chain", "draw", "index"), f)})
    r = az.rhat(x, method="rank").x.values
    bulk = az.ess(x, method="bulk").x.values
    tail = az.ess(x, method="tail").x.values

    def finite_reduce(values, op):
        return float(op(values[np.isfinite(values)])) if np.isfinite(values).any() else None

    counts = []
    for c in chains:
        formal = c["stage"] == 1
        counts.append(dict(
            divergences=int(c["divergence"][formal].sum()),
            max_depth_count=int((c["attempted_tree_depth"][formal] == plan["max_tree_depth"]).sum()),
            acceptance=float(c["acceptance_probability"][formal].mean()),
            elapsed_seconds=float(c["wall_seconds"]),
            peak_bytes=int(c["peak_rss_bytes"]),
            potential_calls=int(c["potential_calls"][formal].sum()),
        ))
    # M0 alpha is constant by definition. ArviZ appropriately returns NaN there.
    keep = np.ones(f.shape[-1], dtype=bool)
    if last.model.cfg.model == "M0":
        keep[a.shape[-1]:a.shape[-1] + alpha.shape[-1]] = False
    failed = (~np.isfinite(r) | ~np.isfinite(bulk) | ~np.isfinite(tail) | (r > 1.01) | (bulk < 400) | (tail < 400)) & keep
    return dict(
        sampling_tier=int(tier),
        warmup=int(plan["warmup"]),
        samples=int(plan["samples"]),
        target_accept=float(plan["target_accept"]),
        max_tree_depth=int(plan["max_tree_depth"]),
        shape=list(a.shape),
        chains=counts,
        max_rank_rhat=finite_reduce(r[keep], np.max),
        min_bulk_ess=finite_reduce(bulk[keep], np.min),
        min_tail_ess=finite_reduce(tail[keep], np.min),
        failed_diagnostic_variables=int(failed.sum()),
        passed=bool(not failed.any() and not any(c["divergences"] for c in counts)),
    )


def complete(out):
    marker = out / "completed.json"
    if not marker.is_file():
        return False
    d = read(marker)
    if not d.get("hashes") or any(not (out / k).is_file() or sha(out / k) != v for k, v in d["hashes"].items()):
        raise ValueError(f"Invalid completion: {out}")
    return True


def run_task(task, base, smoke=False, until="forecast", parallel_map=False, only_chain=None):
    set_threads()
    out = task.path(base)
    data = official(task.country)
    lock_name = f"chain_{only_chain:02d}.lock" if only_chain is not None else "run.lock"
    with lock(out / lock_name):
        if complete(out):
            return
        if only_chain is not None:
            last = get_last(task, task.cutoff, data, out, smoke)
            _, polish = plans(smoke)
            prep = load_prepared(last, out, smoke, polish)
            draw_chains(task, last, out, prep, smoke, only_chain=only_chain)
            return
        if parallel_map:
            ctx = multiprocessing.get_context("spawn")
            p_in = ctx.Process(target=_inner_worker, args=(task, out, smoke))
            p_out = ctx.Process(target=_outer_map_worker, args=(task, out, smoke))
            try:
                p_in.start()
                p_out.start()
                p_in.join()
                p_out.join()
                if p_in.exitcode or p_out.exitcode:
                    raise RuntimeError(f"Parallel MAP/Fisher failure: inner={p_in.exitcode}, outer={p_out.exitcode}")
            finally:
                for proc in (p_in, p_out):
                    if proc.is_alive():
                        proc.terminate()
                        proc.join()
            choice = nested(task, data, out, smoke)
            last = get_last(task, task.cutoff, data, out, smoke)
            prep = ensure_fisher(last, out, smoke)
        else:
            choice = nested(task, data, out, smoke)
            last = ensure_map(task, task.cutoff, data, out, smoke)
            prep = ensure_fisher(last, out, smoke)
        if until == "map":
            return
        max_tier = 0 if smoke else len(read(ROOT / "config/vendor/sampling_plan.json").get("escalations", []))
        start_tier = 1 if (not smoke and max_tier >= 1 and (out / "tier0_failed_diagnostics.json").is_file()) else 0
        chains = None
        plan = None
        for tier in range(start_tier, max_tier + 1):
            plan, _ = plans(smoke, tier=tier)
            chains = draw_chains(task, last, out, prep, smoke, tier=tier)
            diagnostics = chain_diagnostics(chains, last, plan, tier=tier)
            write_json(out / "mcmc_diagnostics.json", diagnostics)
            if diagnostics["passed"] or tier == max_tier:
                break
            failed_dir = out / f"chains_tier{tier}_failed"
            if failed_dir.exists():
                shutil.rmtree(failed_dir)
            if (out / "chains").exists():
                (out / "chains").rename(failed_dir)
            write_json(out / f"tier{tier}_failed_diagnostics.json", diagnostics)
            nxt, _ = plans(smoke, tier=tier + 1)
            print(
                f"{task.name} {task.label}: tier {tier} diagnostics did not pass; escalating to tier {tier + 1} "
                f"(warmup={nxt['warmup']}, samples={nxt['samples']}, target_accept={nxt['target_accept']})",
                flush=True,
            )
        if until == "nuts":
            return
        theta = torch.from_numpy(np.concatenate([x["theta"] for x in chains]))
        # Freeze both forecast distributions before reading any formal test outcomes.
        raw, solver = forecast(last, theta, 14, task.rng_seed + 9000)
        dates, counts = data
        selected = choice["selected"]
        save_forecast(out, raw, solver, dates[task.cutoff + 1:task.cutoff + 15], counts[task.cutoff + 1:task.cutoff + 15], selected)
        names = [
            "forecast.npz", "forecast_solver.json", "parameter_summary.json", "rule_selection.json",
            "daily_predictive_quantiles.csv", "mcmc_diagnostics.json", "fisher.npz", "map/best_map.pt",
            *[chain_file(out, i).relative_to(out).as_posix() for i in range(plan["chains"])],
        ]
        write_json(out / "completed.json", dict(
            smoke=smoke, group=task.name, origin=task.label,
            selected=selected, hashes={n: sha(out / n) for n in names},
        ))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("group", nargs="?", help="Model group name (e.g. Italy_M2, Malaysia_M1) or ALL")
    p.add_argument("--origin", type=int, choices=range(1, 6), help="Single cutoff origin index (1..5)")
    p.add_argument("--task-index", type=int, choices=range(30), help="0-based index into the 30-task matrix (0..29)")
    p.add_argument("--chain", type=int, choices=range(4), help="Run only one NUTS chain (0..3); requires prepared MAP/Fisher and --until nuts")
    p.add_argument("--parallel-map", action="store_true", help="Run inner and outer MAP+Fisher concurrently across 2 processes")
    p.add_argument("--smoke", action="store_true", help="Run ultra-short smoke verification into results/smoke")
    p.add_argument("--until", choices=("map", "nuts", "forecast"), default="forecast", help="Stop stage")
    p.add_argument("--results-dir", type=Path, default=None, help="Optional override for output results directory")
    args = p.parse_args()

    results_root = args.results_dir.resolve() if args.results_dir else RESULTS
    os.environ["STAGE5_RESULTS_DIR"] = str(results_root)

    all_tasks = list(tasks())
    if args.task_index is not None:
        if args.group is not None or args.origin is not None:
            p.error("--task-index cannot be combined with positional group or --origin")
        chosen = [all_tasks[args.task_index]]
    else:
        if not args.group:
            p.error("Specify either positional group (e.g. Malaysia_M2) or --task-index {0..29}")
        if args.group == "ALL":
            chosen = [t for t in all_tasks if args.origin is None or t.origin == args.origin]
        else:
            chosen = [t for t in all_tasks if t.name == args.group and (args.origin is None or t.origin == args.origin)]
        if not chosen:
            p.error(f"Unknown country/model group: {args.group}")

    if args.smoke and len(chosen) > 1:
        p.error("Specify a single origin or --task-index for --smoke runs")
    if args.chain is not None and (args.until != "nuts" or len(chosen) != 1):
        p.error("--chain requires a single cutoff task and --until nuts (after --until map has completed)")

    target_base = results_root / ("smoke" if args.smoke else "formal")
    for task in chosen:
        run_task(task, target_base, smoke=args.smoke, until=args.until,
                 parallel_map=args.parallel_map, only_chain=args.chain)

    if not args.smoke and args.until == "forecast" and args.chain is None:
        from .aggregate import if_ready
        # Update group receipt whenever all 5 origins of a group are complete
        for gname in sorted({t.name for t in chosen}):
            gtasks = [t for t in all_tasks if t.name == gname]
            if all((t.path(target_base) / "completed.json").is_file() for t in gtasks):
                paths = {t.label: sha(t.path(target_base) / "completed.json") for t in gtasks}
                write_json(results_root / "groups" / f"{gname}.json", dict(group=gname, origins=paths))
        if_ready(results_root)


if __name__ == "__main__":
    main()
