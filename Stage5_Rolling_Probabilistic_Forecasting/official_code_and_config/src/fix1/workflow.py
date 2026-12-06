"""Single-model entry point and durable, independently recoverable NUTS chains."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
from uuid import uuid4

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from .common import NAMES, ROOT, digest, write_json
from .conditioning import Conditional, PROTOCOL
from .geometry import prepare
from .sampling import peak_rss, sample
from .v5_reference import GNCoordinates


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings(smoke):
    data = read(ROOT / "config/vendor/sampling_plan.json")
    plan = data["sampler"]
    if smoke:
        plan = dict(plan, warmup=8, samples=8, max_tree_depth=4, save_every=4)
    if (plan["chains"] != len(set(plan["seeds"])) or plan["chains"] != 4 or
            plan["adapt_mass_matrix"] or not plan["adapt_step_size"] or plan["dtype"] != "float64" or plan["threads"] != 1):
        raise ValueError("Inconsistent V5 sampling protocol")
    return plan, data["polish"]


def set_threads():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if not stream.seek(0, 2):
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def load_prepared(last, out, smoke, polish):
    info = read(out/"prepared.json")
    if (info["smoke"] != smoke or info["checkpoint_sha256"] != last.source_sha or
            info["config_sha256"] != last.model.config_sha or info["polish_plan"] != polish or
            info.get("conditioning_protocol") != PROTOCOL or info.get("gate_index") != last.gate_index or
            info.get("gate_raw") != float(last.gate_raw) or info.get("gate_exponent") != float(last.gate_exponent) or
            info["geometry_sha256"] != digest(out/"fisher.npz")):
        raise ValueError(f"Incompatible prepared model: {out}")
    return info


def identity(info, plan):
    return hashlib.sha256(json.dumps(dict(preparation=info, plan=plan), sort_keys=True).encode()).hexdigest()


def chain_file(out, index):
    return out/"chains"/f"chain_{index:02d}"/"completed.npz"


def validate_chain(path, index, plan, contract_sha, last, smoke):
    with np.load(path, allow_pickle=False) as arch:
        n, w = plan["samples"], plan["warmup"]
        dimension = len(last.free)
        if (not arch["complete"].item() or arch["config_sha256"].item() != contract_sha or arch["smoke"].item() != smoke
                or arch["conditioning_protocol"].item() != PROTOCOL or arch["gate_raw"].item() != float(last.gate_raw)
                or arch["gate_exponent"].item() != float(last.gate_exponent)
                or arch["theta"].shape != (n, dimension) or arch["z"].shape != (n, dimension)
                or arch["chain"].item() != index or arch["seed"].item() != plan["seeds"][index]
                or not np.isfinite(arch["theta"]).all() or not np.isfinite(arch["z"]).all()
                or not np.array_equal(arch["stage"], np.r_[np.zeros(w), np.ones(n)])):
            raise ValueError(f"Incompatible or incomplete chain: {path}")


def chain_worker(name, out, index, smoke):
    set_threads()
    plan, polish = settings(smoke)
    last = Conditional(name)
    prep = load_prepared(last, out, smoke, polish)
    contract_sha = identity(prep, plan)
    done = chain_file(out, index)
    if done.exists():
        validate_chain(done, index, plan, contract_sha, last, smoke)
        return
    attempt = done.parent/"attempts"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10])
    attempt.mkdir(parents=True)
    with np.load(out/"fisher.npz", allow_pickle=False) as data:
        dim = len(last.free)
        if (any(data[key].shape != (dim, dim) for key in ("Q", "B", "H0", "L", "A"))
                or not np.array_equal(data["fixed_indices"], last.fixed.numpy())
                or not np.array_equal(data["free_indices"], last.free.numpy())
                or not np.array_equal(data["fixed_values"], last.map_full[last.fixed].numpy())
                or data["conditioning_protocol"].item() != PROTOCOL):
            raise ValueError("Fisher geometry does not match the Fix1 parameter space")
        coords = GNCoordinates(*(torch.from_numpy(data[key]) for key in ("B", "L", "reference")))
    feature_sha = hashlib.sha256(last.map_full[last.hidden_indices].numpy().tobytes()).hexdigest()
    provenance = dict(prep, feature_sha256=feature_sha)
    write_json(attempt/"sampling_config.json", dict(plan=plan, chain=index, seed=plan["seeds"][index],
                                                    exact_resume=False, contract_sha256=contract_sha, **provenance))
    sample(index, plan["seeds"][index], last, coords, provenance, contract_sha, attempt, done, plan)
    validate_chain(done, index, plan, contract_sha, last, smoke)


def run_model(name, base, smoke=False, only_chain=None, prepare_only=False):
    set_threads()
    started = time.perf_counter()
    out = base/name
    with lock(out/"model.lock"):
        plan, polish = settings(smoke)
        last = Conditional(name)
        if not (out/"prepared.json").is_file():
            prepare(last, out, polish, smoke)
        prep = load_prepared(last, out, smoke, polish)
        if prepare_only:
            return
        contract_sha = identity(prep, plan)
        indices = [only_chain] if only_chain is not None else range(plan["chains"])
        pending = []
        for index in indices:
            done = chain_file(out, index)
            if done.exists():
                validate_chain(done, index, plan, contract_sha, last, smoke)
            else:
                pending.append(index)
        workers = []
        ctx = multiprocessing.get_context("spawn")
        try:
            for index in pending:
                process = ctx.Process(target=chain_worker, args=(name, out, index, smoke), name=f"{name}-chain{index}")
                process.start()
                workers.append((index, process))
            for _, process in workers:
                process.join()
        finally:
            for _, process in workers:
                if process.is_alive():
                    process.terminate()
                    process.join()
        failed = {index: process.exitcode for index, process in workers if process.exitcode != 0}
        if failed:
            raise RuntimeError(f"Some NUTS chains failed ({failed}); completed chains are retained")
        if all(chain_file(out, k).exists() for k in range(plan["chains"])):
            for index in range(plan["chains"]):
                validate_chain(chain_file(out, index), index, plan, contract_sha, last, smoke)
            if pending or not (out/"finished.json").exists():
                write_json(out/"finished.json", dict(name=name, smoke=smoke, chains=plan["chains"],
                           contract_sha256=contract_sha, samples_per_chain=plan["samples"],
                           conditioning_protocol=PROTOCOL, gate_raw=float(last.gate_raw),
                           gate_exponent=float(last.gate_exponent),
                           latest_job_wall_seconds=time.perf_counter()-started, coordinator_peak_rss_bytes=peak_rss()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("--chain", type=int, choices=range(4))
    parser.add_argument("--smoke-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    formal = ROOT/"runs"
    base = args.smoke_dir.resolve() if args.smoke_dir else formal
    if args.smoke_dir is not None and (base == ROOT or ROOT in base.parents):
        parser.error("Smoke outputs must be outside the formal runtime tree")
    run_model(args.name, base, bool(args.smoke_dir), args.chain, args.prepare_only)


if __name__ == "__main__":
    main()
