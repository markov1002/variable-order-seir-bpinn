"""Full-window EqWeight MAP and two-tier conditional NUTS."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from uuid import uuid4

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

from .fix1.common import NAMES, ROOT, digest, load, write_json
from .fix1.conditioning import Conditional, DIMENSIONS
from .fix1.geometry import prepare
from .fix1.sampling import sample
from .fix1.train import assess, train
from .fix1.v5_reference import GNCoordinates
from .fix1.workflow import chain_file, identity, load_prepared, lock, set_threads, validate_chain
from .windows import MODEL, STAGE, Task, read, training_window

SAMPLING = read(ROOT/"config/vendor/sampling_plan.json")


class NumericalChainFailure(RuntimeError):
    pass


def window(name):
    cfg, dates, _, counts, _ = load(name)
    country = ("Italy", "Malaysia").index(cfg.country)
    task = Task(cfg.country, cfg.model, 1, cfg.T, STAGE["map_seed"]+100*country+1, 0)
    result = training_window(task, cfg.T, dates, counts)
    actual = result[0]
    for key in ("N", "T", "sigma", "gamma", "t0_days", "n_alpha_basis", "n_beta_basis", "p_lo",
                "p_hi", "e0_mode", "width_u", "depth_u", "n_obs", "data"):
        if getattr(cfg, key) != getattr(actual, key):
            raise ValueError(f"Unexpected full-window change: {key}")
    return result


def plans(smoke, tier):
    plan = dict(SAMPLING["sampler"])
    if tier == 1:
        plan.update(SAMPLING["escalations"][0])
    if smoke:
        plan.update(warmup=8, samples=8, max_tree_depth=3, save_every=4)
    return plan


def get_last(name, out, smoke):
    last = Conditional(name, window=window(name), checkpoint=out/"map/best_map.pt", smoke=smoke)
    if len(last.free) != DIMENSIONS[name]:
        raise ValueError("Unexpected sampling dimension")
    return last


def coordinates(last, out):
    with np.load(out/"fisher.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["free_indices"], last.free.numpy())
        np.testing.assert_array_equal(z["fixed_values"], last.map_full[last.fixed].numpy())
        return GNCoordinates(*(torch.from_numpy(z[k]) for k in ("B","L","reference")))


def verify_map(last, out):
    status, _ = assess(last.model, last.map_full.clone().requires_grad_())
    with torch.no_grad():
        a,b,u = last.predict(last.reference)
    cfg = last.model.cfg
    if not bool(torch.isfinite(torch.cat((a,b,u.flatten()))).all()):
        raise ValueError("Nonfinite MAP prediction")
    if float((u.sum(-1)-1).abs().max()) > 1e-12 or float(u.min()) < 0 or float(b.min()) <= 0:
        raise ValueError("Invalid MAP states or beta")
    if cfg.model == "M0" and not bool((a == 1).all()):
        raise ValueError("M0 alpha is not 1")
    if cfg.model != "M0" and not bool(((a >= cfg.alpha_lo) & (a < cfg.alpha_hi)).all()):
        raise ValueError("Alpha out of configured bounds")
    if not cfg.p_lo <= float(last.gate_exponent) <= cfg.p_hi:
        raise ValueError("Invalid fixed gate")
    summary = read(out/"map/metrics.json")
    if not all(summary["checks"][k] for k in ("state_nonnegative","alpha_in_bounds","beta_positive","eta_in_bounds")):
        raise ValueError("Invalid MAP diagnostics")
    write_json(out/"map/checks_eqweight.json", dict(objective=status, alpha=[float(a.min()),float(a.max())],
               beta=[float(b.min()),float(b.max())], gate=float(last.gate_exponent),
               mass=float((u.sum(-1)-1).abs().max()), state_min=float(u.min())))


def chain_worker(name, out, tier, index, smoke):
    set_threads()
    last = get_last(name, out, smoke)
    prep = load_prepared(last, out, smoke, SAMPLING["polish"])
    plan = plans(smoke, tier)
    contract = identity(prep, plan)
    done = chain_file(out/f"tier{tier}", index)
    failure = done.parent/"numerical_failure.json"
    if failure.exists():
        if read(failure)["contract"] != contract:
            raise ValueError("Stored numerical failure has a different target")
        return
    if not done.is_file():
        dest = done.parent/"attempts"/uuid4().hex
        dest.mkdir(parents=True)
        print(f"{name} tier={tier} chain={index} starting", flush=True)
        write_json(dest/"contract.json", dict(target=prep, plan=plan, contract=contract))
        info = dict(prep, feature_sha256=hashlib.sha256(
            last.map_full[last.hidden_indices].numpy().tobytes()).hexdigest())
        try:
            sample(index, plan["seeds"][index], last, coordinates(last,out), info, contract, dest, done, plan)
        except FloatingPointError as exc:
            write_json(failure,dict(contract=contract,chain=index,attempt=dest.name,reason=str(exc)))
            return
    validate_chain(done, index, plan, contract, last, smoke)


def chains(name, out, tier, smoke, serial):
    plan = plans(smoke, tier)
    base = out/f"tier{tier}"
    start = time.perf_counter()
    if serial:
        for i in range(plan["chains"]):
            chain_worker(name, out, tier, i, smoke)
    else:
        ctx = mp.get_context("spawn")
        workers = [ctx.Process(target=chain_worker, args=(name,out,tier,i,smoke)) for i in range(plan["chains"])]
        started = []
        try:
            for p in workers:
                p.start()
                started.append(p)
            for p in started:
                p.join()
            if any(p.exitcode for p in started):
                raise RuntimeError(f"{name} tier {tier}: incomplete chain execution {[(p.pid,p.exitcode) for p in started]}")
        finally:
            for p in started:
                if p.is_alive():
                    p.terminate()
                    p.join()
    numerical = [read(chain_file(base,i).parent/"numerical_failure.json") for i in range(plan["chains"])
                 if (chain_file(base,i).parent/"numerical_failure.json").is_file()]
    if numerical:
        raise NumericalChainFailure(numerical)
    archive = []
    for i in range(plan["chains"]):
        with np.load(chain_file(base,i), allow_pickle=False) as data:
            archive.append(dict(data))
    wall_file = base/"sampling_wall.json"
    if not wall_file.is_file():
        write_json(wall_file, dict(last_coordinator_elapsed=time.perf_counter()-start,
                                  sum_chain_wall=sum(float(c["wall_seconds"]) for c in archive)))
    return archive


def run_tiers(run_tier):
    for tier in range(2):
        accepted = run_tier(tier)
        if accepted:
            return tier, True
    return None, False


def run(name, base, smoke=False, serial=False):
    from .posterior import export_tier

    set_threads()
    out = base/name
    with lock(out/"run.lock"):
        marker = out/"completed.json"
        if marker.exists():
            print(name, read(marker), flush=True)
            return
        print(name, "MAP", flush=True)
        train(name,out/"map",smoke=smoke,window=window(name))
        last = get_last(name,out,smoke)
        verify_map(last,out)
        if not (out/"prepared.json").exists():
            print(name, "Fisher", flush=True)
            prepare(last,out,SAMPLING["polish"],smoke)
        prep = load_prepared(last,out,smoke,SAMPLING["polish"])
        if not read(out/"fisher_validation.json")["positive_definite"]:
            raise ValueError("Fisher matrix is not positive definite")
        local = out/"smoke.json"

        def execute(tier):
            diag = out/f"tier{tier}"/"diagnostics.json"
            if diag.exists():
                previous = read(diag)
                if previous["target_sha256"] != prep["geometry_sha256"]:
                    raise ValueError("Stored tier target differs")
                return previous["passed"]
            try:
                archive = chains(name,out,tier,smoke,serial)
                return export_tier(last, archive, plans(smoke,tier), out/f"tier{tier}", prep["geometry_sha256"])["passed"]
            except (NumericalChainFailure, FloatingPointError) as exc:
                write_json(diag,dict(model=name,passed=False,target_sha256=prep["geometry_sha256"],
                                     numerical_error=str(exc),plan=plans(smoke,tier)))
                return False

        if smoke:
            execute(0)
            write_json(local, dict(completed=True, diagnostic_acceptance_expected=False))
            return
        tier, passed = run_tiers(execute)
        write_json(marker, dict(name=name,status="PASS" if passed else "FAILED_DIAGNOSTICS",
                                accepted_tier=tier,target_sha256=prep["geometry_sha256"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("--smoke", type=Path)
    args = parser.parse_args()
    if args.smoke and (args.smoke.resolve() == ROOT/"results" or ROOT/"results" in args.smoke.resolve().parents):
        parser.error("Smoke output must be outside formal results")
    run(args.name,args.smoke.resolve() if args.smoke else ROOT/"results",
        smoke=args.smoke is not None,serial=args.smoke is not None)


if __name__ == "__main__":
    main()

