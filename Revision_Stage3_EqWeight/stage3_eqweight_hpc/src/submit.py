"""Submit at most six queued jobs, with project and user-queue duplicate protection."""
import argparse
import getpass
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NAMES = tuple(f"{country}_M{i}" for country in ("Italy","Malaysia") for i in range(3))


def command(name):
    return ["sbatch","--parsable",f"--job-name=s3eq_{name}",
            f"--output=logs/{name}_%j.log","slurm/run.sbatch",name]


def submit(dry_run, run=subprocess.run):
    if dry_run:
        for name in NAMES:
            print(" ".join(shlex.quote(x) for x in command(name)))
        return
    from .fix1.workflow import lock
    (ROOT/"logs").mkdir(exist_ok=True)
    with lock(ROOT/"logs/submit.lock"):
        user=os.environ.get("USER") or getpass.getuser()
        queue=run(["squeue","--user",user,"--array","--noheader","--format=%j"],
                  check=True,capture_output=True,text=True,cwd=ROOT)
        active=queue.stdout.splitlines()
        for name in NAMES:
            if (ROOT/"results"/name/"completed.json").is_file() or f"s3eq_{name}" in active:
                print(f"{name}: already active or finalized")
                continue
            if len(active)>=6:
                print(f"{name}: six-job user quota currently full")
                continue
            receipt=run(command(name),check=True,capture_output=True,text=True,cwd=ROOT).stdout.strip()
            active.append(f"s3eq_{name}")
            with (ROOT/"logs/submissions.jsonl").open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(dict(model=name,job=receipt))+"\n")
            print(f"{name}: {receipt}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    submit(parser.parse_args().dry_run)

