"""Immutable data, experiment matrix and training-only window contracts."""
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import SimpleNamespace
import csv
import hashlib
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ["STAGE5_RESULTS_DIR"]).resolve() if os.environ.get("STAGE5_RESULTS_DIR") else ROOT / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


STAGE = read(ROOT / "config/stage5_config.json")
MODEL = read(ROOT / "config/model_config.json")


@dataclass(frozen=True)
class Task:
    country: str
    model: str
    origin: int
    cutoff: int
    seed: int
    rng_seed: int

    @property
    def name(self):
        return f"{self.country}_{self.model}"

    @property
    def label(self):
        return f"O{self.origin}"

    def path(self, out):
        return out / self.country / self.model / self.label


def tasks():
    for j, (country, table) in enumerate(STAGE["countries"].items()):
        for model in STAGE["models"]:
            for index, cutoff in enumerate(table["cutoffs"], 1):
                yield Task(country, model, index, cutoff, STAGE["map_seed"] + j * 100 + index,
                           STAGE["forecast_seed"] + j * 100 + index)


def config(name):
    return read(ROOT / "config/vendor" / f"{name}.json")


def official(country):
    base = config(f"{country}_M0")
    path = ROOT / base["data"]
    if sha(path) != base["data_sha256"]:
        raise ValueError(f"Official input hash mismatch {path}")
    with path.open(encoding="utf-8", newline="") as f:
        records = csv.DictReader(f)
        if records.fieldnames != ["date", "t_day", "I", "R"]:
            raise ValueError("Expected date, t_day, I, R")
        rows = list(records)
    dates = tuple(r["date"] for r in rows)
    counts = np.array([[int(r[k]) for k in ("I", "R")] for r in rows], dtype=np.int64)
    calendar = [date.fromisoformat(d) for d in dates]
    if (len(rows) != base["n_obs"] or base["T"] != len(rows) - 1 or dates[0] != base["start"]
            or dates[-1] != base["end"] or any(int(r["t_day"]) != i for i, r in enumerate(rows))
            or any((d - calendar[0]).days != i for i, d in enumerate(calendar))
            or np.any(counts < 0) or np.any(counts.sum(axis=1) >= base["N"])):
        raise ValueError(f"Invalid original data {country}")
    return dates, counts


def scale_basis(k, end, full, minimum):
    return max(minimum, round(1 + (k - 1) * end / full))


def training_window(task, end, dates, counts):
    # Copy the prefix before inspecting any data-dependent quantities (strict zero leakage).
    dates = list(dates[:end + 1])
    counts = np.copy(counts[:end + 1])
    ref = config(task.name)
    kb = scale_basis(ref["n_beta_basis"], end, ref["T"], MODEL["beta_min"])
    ka = (scale_basis(ref["n_alpha_basis"], end, ref["T"], MODEL["alpha_min"])
          if task.model == "M2" else int(task.model == "M1"))
    prefix = dict(dates=dates, counts=counts.tolist())
    data_sha = hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()
    values = dict(
        ref,
        protocol=MODEL["protocol"],
        T=end,
        n_obs=end + 1,
        end=dates[-1],
        n_beta_basis=kb,
        n_alpha_basis=ka,
        seed=task.seed + (10000 if end != task.cutoff else 0),
        data_sha256=data_sha,
        adam_schedule=MODEL["adam_schedule"],
        lbfgs_max=MODEL["lbfgs_max"],
        beta_ridge_sd=MODEL["beta_ridge_sd"],
        tau_bound_beta=MODEL["tau_bound_beta"],
        alpha_center=MODEL["alpha_center"],
        alpha_level_sd=MODEL["alpha_level_sd"],
        alpha_dev_sd=MODEL["alpha_dev_sd"],
        tau_bound_alpha=MODEL["tau_bound_alpha"],
    )
    config_sha = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    return SimpleNamespace(**values), dates, np.arange(end + 1, dtype=np.float64), counts, config_sha


if __name__ == "__main__":
    matrix = []
    for task in tasks():
        dates, counts = official(task.country)
        assert dates[task.cutoff] == STAGE["countries"][task.country]["dates"][task.origin - 1] and task.cutoff + 14 < len(dates)
        cfg, _, _, _, key = training_window(task, task.cutoff, dates, counts)
        matrix.append(dict(**vars(task), first_test=dates[task.cutoff + 1], last_test=dates[task.cutoff + 14],
                           K_beta=cfg.n_beta_basis, K_alpha=cfg.n_alpha_basis,
                           config_sha256=key))
    (ROOT / "config/experiment_matrix.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
