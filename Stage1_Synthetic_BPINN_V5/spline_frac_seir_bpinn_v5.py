"""Cluster entry point for the two independent V5 conditional posteriors."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import time
from types import SimpleNamespace
import uuid

import v5_core as core
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
GROUPS = {"A": "A_seed0_formal", "B": "B_seed1_sensitivity"}
SEEDS = core.SEEDS
INTERFACE = {"warmup": 12, "samples": 8, "seeds": list(SEEDS)}
v4 = core.v4
read_json = core.read_json


@contextmanager
def lock_file(path):
    """Keep the lock file, with its advisory lock released by the OS on exit."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@dataclass(frozen=True)
class Experiment:
    code: str
    name: str
    stage: str
    path: Path
    config: dict
    signature: str
    warmup: int
    samples: int


def plan_for(code, interface=False):
    name = GROUPS[code]
    fp = ROOT / "configs" / f"{name}.json"
    config = read_json(fp)
    seed = 0 if code == "A" else 1
    expected = dict(core.PLAN, samples=2000 if code == "A" else 500, hidden_map_seed=seed)
    if config["experiment"] != name or config["sampling"] != expected:
        raise ValueError(f"Unexpected frozen plan for {name}")
    signature = v4.file_sha(fp)
    sample = INTERFACE if interface else expected
    if interface:
        signature = hashlib.sha256(f"{signature}:interface:{INTERFACE['warmup']}:{INTERFACE['samples']}".encode()).hexdigest()
    parent = ROOT / ("validation/interface" if interface else "results")
    return Experiment(code, name, "interface" if interface else "formal", parent / name, config, signature,
                      sample["warmup"], sample["samples"])


def load_group(experiment):
    config = experiment.config
    model, data, maps, scores = v4.load_inputs(SimpleNamespace(inputs=ROOT / "inputs"))
    seed = config["sampling"]["hidden_map_seed"]
    last = core.LastLayer(model, maps[seed])
    geometry = ROOT / config["geometry_path"]
    if (last.feature_sha != config["feature_sha256"] or v4.file_sha(geometry) != config["geometry_sha256"]
            or v4.file_sha(ROOT / "inputs" / f"map_seed{seed}.npz") != config["map_sha256"]
            or v4.file_sha(ROOT / "inputs" / "spline_frac_seir_bpinn_v4.py") != config["v4_core_sha256"]
            or v4.file_sha(ROOT / "v5_core.py") != config["v5_core_sha256"]
            or config["model"] != vars(model.cfg)["model_config"]):
        raise ValueError("Shared pilot geometry, MAP or code hash differs from frozen configuration")
    with np.load(geometry, allow_pickle=False) as source:
        for name, tensor in (("fixed_indices", last.fixed), ("free_indices", last.free), ("theta_map", last.reference),
                             ("fixed_hidden", last.map_full[last.fixed])):
            core.check_close(torch.from_numpy(source[name]), tensor, 0., 0.)
        np.testing.assert_allclose(source["t_col"], model.t_col.numpy(), rtol=0, atol=2e-14)
        np.testing.assert_allclose(source["t_eval"], model.t_eval, rtol=0, atol=2e-14)
        rep = v4.GNCoordinates(*(torch.from_numpy(source[key]) for key in ("B", "L", "theta_map")))
        stored = torch.from_numpy(source["A"])
        core.check_close(rep.A, stored, atol=2e-12, rtol=2e-12)
        rep.A = stored
        core.check_close(rep.to_sampler(rep.to_centered(torch.ones(161))), torch.ones(161), 2e-8, 2e-8)
    return last, data, rep


def check_chain(experiment, path, chain):
    with np.load(path, allow_pickle=False) as trace:
        if (not bool(trace["complete"]) or int(trace["chain"]) != chain or int(trace["seed"]) != SEEDS[chain]
                or trace["theta"].shape != (experiment.samples, 161)
                or trace["z"].shape != (experiment.samples,161)
                or not np.isfinite(trace["theta"]).all() or not np.isfinite(trace["z"]).all()
                or str(trace["config_sha256"]) != experiment.signature
                or str(trace["feature_sha256"]) != experiment.config["feature_sha256"]
                or str(trace["geometry_sha256"]) != experiment.config["geometry_sha256"]
                or not np.array_equal(trace["stage"], np.r_[np.zeros(experiment.warmup), np.ones(experiment.samples)])):
            raise ValueError(f"Invalid or nonmatching chain {chain} for {experiment.name} ({experiment.stage})")


def run_chain(experiment, chain):
    out = experiment.path / "chains"
    out.mkdir(parents=True, exist_ok=True)
    final = out / f"chain_{chain}.npz"
    runtime = out / f"chain_{chain}_runtime.json"
    with lock_file(out / f".chain_{chain}.lock"):
        if final.exists():
            check_chain(experiment, final, chain)
            if not runtime.exists():
                with np.load(final, allow_pickle=False) as draws:
                    seconds = float(draws["wall_seconds"])
                finish = final.stat().st_mtime
                v4.atomic_json(runtime, dict(started_unix=finish-seconds, finished_unix=finish,
                                             recovered_from_file_time=True, job_id=None, exact_resume=False))
            print(f"Reusing completed {experiment.name} chain {chain}.", flush=True)
            return
        last, _, rep = load_group(experiment)
        attempt = out / f"chain_{chain}_attempt_{uuid.uuid4().hex[:12]}"
        attempt.mkdir()
        start = time.time()
        job = os.environ.get("SLURM_JOB_ID")
        v4.atomic_json(attempt / "run.json", dict(experiment=experiment.name, stage=experiment.stage, chain=chain,
                       planned_warmup=experiment.warmup, planned_samples=experiment.samples, job_id=job,
                       started_unix=start, exact_resume=False))
        core._sample(chain, SEEDS[chain], last, rep, experiment.config, experiment.signature, attempt, final,
                     experiment.warmup, experiment.samples)
        check_chain(experiment, final, chain)
        v4.atomic_json(runtime, dict(started_unix=start, finished_unix=time.time(), job_id=job, exact_resume=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("chain","aggregate"))
    ap.add_argument("--group", choices=tuple(GROUPS))
    ap.add_argument("--chain", type=int, choices=range(4))
    ap.add_argument("--interface", action="store_true", help="Run only the isolated technical test profile")
    args = ap.parse_args()
    if args.command == "chain":
        if args.group is None or args.chain is None:
            ap.error("chain requires --group and --chain")
        run_chain(plan_for(args.group, args.interface), args.chain)
    else:
        if args.group is not None or args.chain is not None:
            ap.error("aggregate processes the two separate groups")
        from v5_aggregate import aggregate
        aggregate(args.interface)


if __name__ == "__main__":
    main()
