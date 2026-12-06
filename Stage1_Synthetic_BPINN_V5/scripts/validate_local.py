"""Run only short isolated interface chains, then exercise the full reporting path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("chain","aggregate","all"), default="all")
    args = ap.parse_args()
    py = sys.executable
    entry = str(ROOT / "spline_frac_seir_bpinn_v5.py")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    if args.stage in ("chain","all"):
        logdir = ROOT / "validation" / "interface" / "logs"
        logdir.mkdir(parents=True, exist_ok=True)

        def invoke(task):
            code, chain = task
            with (logdir / f"{code}_{chain}.log").open("a", encoding="utf-8") as log:
                subprocess.run([py, "-B", "-u", entry, "chain", "--group", code, "--chain", str(chain), "--interface"],
                               cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
            print(f"Interface {code}, chain {chain} passed.", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(invoke, ((code, chain) for code in ("A","B") for chain in range(4))))
    if args.stage in ("aggregate","all"):
        subprocess.run([py, "-B", "-u", entry, "aggregate", "--interface"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
