import csv
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "cross_identification_seed0"
DATASETS = ("D0", "D1", "D2")
MODELS = ("M0", "M1", "M2")
EXPERIMENTS = tuple(f"{data}_{model}" for data in DATASETS for model in MODELS)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic(path, lambda target: target.write_text(payload, encoding="utf-8"))


def write_csv(path, rows):
    def write(target):
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with target.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, keys)
            writer.writeheader()
            writer.writerows(rows)

    atomic(path, write)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
