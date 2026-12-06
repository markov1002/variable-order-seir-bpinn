import builtins
import hashlib
import os
import platform
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import trainer
from .dynamics import rhs
from .io import DATA, DATASETS, EXPERIMENTS, MODELS, RESULTS, ROOT, atomic, digest, read_json, write_json
from .losses import observation_file
from .pinn_model import SEIRPINN
from .refinement import load, save_curves
from .synthetic_data import save_archive


OUT = RESULTS.parent / "cross_identification_formal_v3"
PILOT = RESULTS.parent / "cross_identification_refinement_v2" / "A_lbfgs_continuation"
BASE = ROOT / "configs" / "experiment.json"
PLAN = OUT / "formal_experiment_config.json"
OBS = OUT / "observation_manifest.json"
REPEATS = {f"repeat{i}": (2024 + i, i) for i in range(1, 4)}
CONTROL = ("control", "D0_M0_BDF")
TASKS = (CONTROL,) + tuple((rep, key) for rep in REPEATS for key in EXPERIMENTS)
MILESTONES = (2000, 4000, 6000, 8000, 10000)


class BackwardPINN(SEIRPINN):
    def physics(self, train=True):
        states = self.state(self.time)
        derivative = states.diff(dim=0) / self.config["physics_step"]
        residual = derivative - rhs(states[1:], self.beta()[1:], self.config["sigma"], self.config["gamma"], torch.stack)
        return states, residual


def folder(group, key):
    if group == "control":
        return OUT / "A_operator_control" / key
    return OUT / "B_formal_repeats" / group / key


def observation_path(group, data):
    if group == "control":
        return DATA / "training" / f"{data}.npz"
    return OUT / "B_formal_repeats" / group / "observations" / f"{data}.npz"


def audit(start=False):
    path = OUT / "historical_integrity_audit.json"
    roots = (DATA, ROOT / "configs", RESULTS, PILOT.parent, ROOT.parent / "spline_frac_seir_bpinn_hpc_v4")
    files = [item for directory in roots for item in directory.rglob("*") if item.is_file() and "__pycache__" not in item.parts]
    files += [item for dir_ in ("src", "scripts", "tests") for item in (ROOT / dir_).glob("*.py") if not item.stem.startswith(("formal_", "run_formal"))]
    files += [ROOT / name for name in ("README.md", "requirements.txt", ".gitignore")]
    files += [item for item in ROOT.parent.glob("*v4*.zip*") if item.is_file()]
    current = {item.relative_to(ROOT.parent).as_posix(): digest(item) for item in sorted(set(files))}
    if start and not path.exists():
        write_json(path, {"before": current, "file_count": len(current), "passed": None})
        return
    before = read_json(path)["before"]
    changed = sorted(key for key in set(before) | set(current) if before.get(key) != current.get(key))
    payload = {"before": before, "after": current, "file_count": len(before), "changed": changed, "passed": not changed}
    write_json(path, payload)
    if changed:
        raise RuntimeError(f"Historical files changed: {changed}")


def verify_preparation(base, files):
    groups = {}
    for group, (data_seed, train_seed) in REPEATS.items():
        config = dict(base, alpha_initial=0.75, data_seed=data_seed, training_seed=train_seed)
        models = [SEIRPINN(kind, config) for kind in MODELS]
        initial = [trainer.initial_fingerprint(model) for model in models]
        if len(set(initial)) != 1 or len({sum(p.numel() for p in model.parameters()) - count for model, count in zip(models, (0, 1, 8))}) != 1:
            raise ValueError(f"Common initialization or parameter counts differ for {group}")
        for model in models[1:]:
            torch.testing.assert_close(model.alpha(), torch.full_like(model.time, 0.75), atol=1e-14, rtol=0)
        eps = np.random.default_rng(data_seed).standard_normal((121, 2))
        for data in DATASETS:
            path = observation_path(group, data)
            with np.load(DATA / "evaluation" / f"{data}.npz", allow_pickle=False) as truth:
                true_ir = truth["daily_state"][:, 2:]
                scale = base["noise"] * np.maximum(abs(true_ir), base["observation_floor"])
                noisy_ir = np.maximum(0, true_ir + scale * eps)
                noisy_ir[0] = true_ir[0]
                if files is None:
                    save_archive(path, time=truth["daily_time"], observed_ir=noisy_ir)
            _, actual, _ = observation_file(path, config, torch.device("cpu"))
            np.testing.assert_array_equal(noisy_ir, actual.numpy())
        groups[group] = {"data_seed": data_seed, "train_seed": train_seed, "initial_sha256": initial[0],
                         "alpha_initial": 0.75, "standardized_noise_sha256": hashlib.sha256(eps.tobytes()).hexdigest(),
                         "parameter_counts": dict(zip(MODELS, [sum(p.numel() for p in m.parameters()) for m in models]))}
    if len({g["initial_sha256"] for g in groups.values()}) != len(REPEATS):
        raise ValueError("Independent training seeds gave identical initializations")
    bd, ad = BackwardPINN("M0", base), SEIRPINN("M0", base)
    fingerprint = trainer.initial_fingerprint(ad)
    if trainer.initial_fingerprint(bd) != fingerprint or read_json(ROOT / "results_official_formal_v3" / "observation_manifest.json")["groups"]["control"]["initial_sha256"] != fingerprint:
        raise ValueError("BDF initialization differs from historical AD")
    with torch.no_grad():
        x, residual = bd.physics()
        known = torch.from_numpy(np.diff(x.numpy(), axis=0) / base["physics_step"])
        expected = known - rhs(x[1:], bd.beta()[1:], base["sigma"], base["gamma"], torch.stack)
        torch.testing.assert_close(residual, expected, atol=0, rtol=0)
        torch.testing.assert_close(bd.alpha(), torch.ones_like(bd.time), atol=0, rtol=0)
    groups["control"] = {"data_seed": 2024, "train_seed": 0, "initial_sha256": fingerprint,
                         "operator_formula_equal": True, "parameter_counts": {"M0": sum(p.numel() for p in ad.parameters())}}
    return groups


def prepare(jobs):
    torch.set_num_threads(1)
    audit(start=True)
    base = read_json(BASE)
    plan = {"original_config": base, "original_config_sha256": digest(BASE),
            "original_training_source_sha256": trainer.source_fingerprint(), "adapter_sha256": digest(ROOT / "src" / "formal_training.py"),
            "repeats": {name: {"data_seed": d, "training_seed": t, "alpha_initial": 0.75} for name, (d, t) in REPEATS.items()},
            "control": {"data_seed": 2024, "training_seed": 0, "operator": "backward_difference", "alpha_fixed": 1},
            "lbfgs_first_max": 2000, "lbfgs_final_cumulative_max": 10000, "milestones": list(MILESTONES),
            "dtype": "float64", "device": "cpu", "threads_per_worker": 1, "ic_score_samples": 240, "ic_exclude_exact_initial_day": True,
            "plateau_relative_change": 1e-4, "drift_alpha_rms": 1e-3, "drift_beta_relative_rms": 0.01}
    if PLAN.exists() and read_json(PLAN) != plan:
        raise RuntimeError("Formal training configuration is already frozen")
    if not PLAN.exists():
        write_json(PLAN, plan)
    original_manifest = read_json(DATA / "frozen_manifest.json")
    for path, sha in original_manifest["files"].items():
        if digest(DATA / path) != sha:
            raise ValueError(f"Original frozen archive mismatch: {path}")
    manifest = read_json(OBS) if OBS.exists() else None
    if manifest:
        for path, sha in manifest["files"].items():
            if digest(ROOT / path) != sha:
                raise ValueError(f"Formal frozen observation archive mismatch: {path}")
    groups = verify_preparation(base, manifest)
    if not manifest:
        paths = (observation_path(group, data) for group in (*REPEATS, "control") for data in (DATASETS if group != "control" else ("D0",)))
        write_json(OBS, {"files": {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}, "groups": groups})
    elif groups != manifest["groups"]:
        raise ValueError("Frozen preparation diagnostics differ")
    runtime = OUT / "environment.json"
    if not runtime.exists():
        import scipy
        import matplotlib
        write_json(runtime, {"python": sys.version.split()[0], "executable": sys.executable, "torch": str(torch.__version__),
                   "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                   "platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                   "jobs_initial": jobs, "device": "CPU", "dtype": "float64", "threads_per_worker": 1})


def train(group, key):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan, manifest = read_json(PLAN), read_json(OBS)
    base = plan["original_config"]
    is_control = group == "control"
    data, model = key[:2], key[3:5]
    config = base if is_control else dict(base, **plan["repeats"][group])
    config = dict(config, log_every=1)
    destination = folder(group, key)
    source_obs = observation_path(group, data)
    obs_hash = manifest["files"][source_obs.relative_to(ROOT).as_posix()]
    config_hash = hashlib.sha256(f"{digest(PLAN)}:{group}:{key}".encode()).hexdigest()
    code = hashlib.sha256((trainer.source_fingerprint() + digest(ROOT / "src" / "formal_training.py")).encode()).hexdigest()
    if digest(BASE) != plan["original_config_sha256"] or trainer.source_fingerprint() != plan["original_training_source_sha256"] or digest(ROOT / "src" / "formal_training.py") != plan["adapter_sha256"]:
        raise ValueError("Base or adapter source differs from frozen configuration")
    model_factory = BackwardPINN if is_control else SEIRPINN
    original_save = trainer.save_checkpoint

    def read_obs(dataset, settings, expected_hash, device):
        if dataset != data or digest(source_obs) != expected_hash:
            raise ValueError("Wrong frozen observation input")
        return observation_file(source_obs, settings, device)

    def save(path, payload):
        if path.name != "resume.pt":
            original_save(path, payload)
            return
        # Retain dense accepted L-BFGS losses. Adam logging stays on the historical cadence.
        if payload["stage"] == "adam" or payload["lbfgs_iter"] == 0:
            payload["log"][:] = [row for row in payload["log"] if row["stage"] != "adam" or row["step"] % base["log_every"] == 0]
        original_save(path, payload)
        step = payload["lbfgs_iter"]
        if payload["stage"] == "lbfgs" and (step in MILESTONES or payload.get("stop")):
            target = destination / "milestones" / f"{step:05d}"
            net = model_factory(model, config)
            net.load_state_dict(payload["model"])
            residual = save_curves(target / "predictions.npz", net)
            original_save(target / "checkpoint.pt", {name: payload[name] for name in ("signature", "model", "pairs", "current", "best", "lbfgs_iter", "lbfgs_evals")})
            write_json(target / "diagnostics.json", {"iteration": step, "function_evaluations": payload["lbfgs_evals"],
                       "runtime_seconds": payload["runtime_seconds"], "raw_residual_rmse": residual,
                       "stop_reason": payload.get("stop"), **payload["current"]["stats"]})

    def sparse_print(*args, **kwargs):
        words = str(args[0]).split(maxsplit=3)
        if len(words) > 2 and words[1] in ("adam", "lbfgs") and words[2].endswith(":"):
            if int(words[2][:-1]) % 500:
                return
        builtins.print(*args, **kwargs)

    with patch.object(trainer, "observations", read_obs), patch.object(trainer, "SEIRPINN", model_factory), \
            patch.object(trainer, "source_fingerprint", lambda: code), patch.object(trainer, "save_checkpoint", save), \
            patch.object(trainer, "print", sparse_print, create=True):
        first = destination / "phase_02000"
        first.mkdir(parents=True, exist_ok=True)
        stage1 = trainer._train(f"{data}_{model}", first, config, config_hash, obs_hash, torch.device("cpu"))
        if stage1["initial_sha256"] != manifest["groups"][group]["initial_sha256"]:
            raise ValueError("Finished phase one initialization differs from preflight")
        if not (destination / "resume.pt").exists():
            terminal = load(first / "resume.pt")
            final = load(first / "final.pt")
            if not all(torch.equal(value, final["optimizer"]["terminal_model"][name]) for name, value in terminal["model"].items()):
                raise ValueError("Optimizer endpoint and persisted model are inconsistent")
            if not torch.equal(terminal["current"]["gradient"], final["optimizer"]["terminal_gradient"]):
                raise ValueError("Persisted optimizer gradient is inconsistent")
            if terminal["stop"] == "maximum_iterations":
                terminal["stop"] = None
            atomic(destination / "adam.pt", lambda path: shutil.copyfile(first / "adam.pt", path))
            original_save(destination / "resume.pt", terminal)
        second = dict(config, lbfgs=dict(config["lbfgs"], max_iter=plan["lbfgs_final_cumulative_max"]))
        result = trainer._train(f"{data}_{model}", destination, second, config_hash, obs_hash, torch.device("cpu"))
    write_json(destination / "provenance.json", {"group": group, "experiment": key, "configuration_sha256": digest(PLAN),
               "obs_sha256": obs_hash, "initial_sha256": result["initial_sha256"], "data_seed": config["data_seed"],
               "train_seed": config["training_seed"], "alpha_initial": None if is_control else config["alpha_initial"],
               "operator": "backward_difference" if is_control else "autodiff" if model == "M0" else "L1",
               "phase_2000_status": stage1["stop_reason"], "phase_2000_iterations": stage1["lbfgs_iterations"],
               "phase_2000_function_evals": stage1["lbfgs_evals"], "same_seed_architecture": True})
