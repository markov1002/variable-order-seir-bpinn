"""Paths, frozen I/R data and atomic result writers."""
import csv
import hashlib
import json
import os
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = tuple(f"{country}_M{order}" for country in ("Italy", "Malaysia") for order in range(3))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}")
    try:
        write(temp)
        with temp.open("rb+") as stream:
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, values):
    atomic(path, lambda temp: temp.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def write_csv(path, rows):
    if not rows:
        raise ValueError("CSV requires a header")

    def write(temp):
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerows(rows)
    atomic(path, write)


def load(name):
    if name not in NAMES:
        raise ValueError(f"Unknown experiment: {name}")
    path = ROOT / "config/vendor" / f"{name}.json"
    cfg = SimpleNamespace(**json.loads(path.read_text(encoding="utf-8")))
    if cfg.name != name or cfg.model != name[-2:] or cfg.obs != "IR" or cfg.e0_mode != "learn":
        raise ValueError(f"Invalid model protocol: {name}")
    data = ROOT / cfg.data
    if digest(data) != cfg.data_sha256:
        raise ValueError(f"Data SHA mismatch: {data}")
    with data.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["date", "t_day", "I", "R"]:
            raise ValueError("Expected dated I/R counts only")
        rows = list(reader)
    dates = [date.fromisoformat(row["date"]) for row in rows]
    t = np.array([int(row["t_day"]) for row in rows], dtype=np.float64)
    counts = np.array([[int(row[key]) for key in ("I", "R")] for row in rows], dtype=np.int64)
    if (len(rows) != cfg.n_obs or [str(dates[0]), str(dates[-1])] != [cfg.start, cfg.end]
            or not np.array_equal(t, np.arange(cfg.n_obs))
            or not np.array_equal(t, [(day - dates[0]).days for day in dates])
            or cfg.T != t[-1] or cfg.t0_days != 1.0 or np.any(counts < 0)
            or np.any(counts.sum(1) >= cfg.N) or min(cfg.sigma, cfg.gamma) <= 0):
        raise ValueError(f"Invalid physical time or observations for {name}")
    if ((cfg.model == "M0" and cfg.n_alpha_basis != 0)
            or (cfg.model == "M1" and cfg.n_alpha_basis != 1)
            or (cfg.model == "M2" and cfg.n_alpha_basis < 4)):
        raise ValueError(f"Invalid alpha dimension for {name}")
    return cfg, [str(day) for day in dates], t, counts, digest(path)
