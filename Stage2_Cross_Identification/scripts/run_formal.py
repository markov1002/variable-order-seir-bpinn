import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import sys
import time

from src.formal_training import OUT, TASKS, audit, folder, prepare, train
from src.io import ROOT, read_json, write_json


def launch(task):
    group, key = task
    destination = folder(group, key)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "worker.log").open("a", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, "-u", "-m", "scripts.run_formal", "--worker", group, key],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{group}/{key} exit {result.returncode}. See {destination / 'worker.log'}")
    return f"{group}/{key}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prepare", "train", "report", "all"), default="all")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.worker:
        group, key = args.worker
        if (group, key) not in TASKS:
            parser.error("Invalid task")
        with (folder(group, key) / ".worker.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                if lock.tell() == 0:
                    lock.write(b"0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(group, key)
        return
    if args.stage in ("prepare", "train", "all"):
        start = time.perf_counter()
        prepare(args.jobs)
        print("Frozen observations, initializations and BDF residual verified.", flush=True)
        if args.stage == "prepare":
            return
        order = sorted(TASKS, key=lambda task: (task[1].endswith("M1"), task[1].endswith("M0"), task))
        errors = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for future in as_completed([pool.submit(launch, task) for task in order]):
                try:
                    print(f"Complete {future.result()}", flush=True)
                except RuntimeError as error:
                    errors.append(str(error))
                    print(error, flush=True)
        timing = OUT / "batch_runtime.json"
        records = read_json(timing) if timing.exists() else []
        records.append({"jobs": args.jobs, "batch_wall_seconds_including_preflight": time.perf_counter() - start, "failed_workers": errors})
        write_json(timing, records)
        if errors:
            raise RuntimeError("One or more workers failed; rerun to resume existing checkpoints")
    if args.stage in ("report", "all"):
        from src.formal_analysis import summarize
        summarize()
        audit()


if __name__ == "__main__":
    main()
