"""Collect six accepted Stage 3 EqWeight tier-0 posteriors for Stage 4 and the prior analysis."""
import argparse
import json
from pathlib import Path
import tarfile

COUNTRIES=("Italy","Malaysia")
MODELS=("M0","M1","M2")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True,help="Results directory from the EqWeight src.run_full")
    p.add_argument("--output",type=Path,required=True,help="New .tar.gz file, stored separately from the code release")
    args=p.parse_args()
    members=[]
    for country in COUNTRIES:
        for model in MODELS:
            name=f"{country}_{model}"
            folder=args.results/name
            mark=json.loads((folder/"completed.json").read_text(encoding="utf-8"))
            if mark["status"]!="PASS" or mark["accepted_tier"]!=0:
                p.error(f"{name} does not have the accepted tier-0 layout used in the paper")
            matrix=folder/"tier0"/"joint_posterior.npz"
            if not matrix.is_file():
                p.error(f"{name}: joint_posterior.npz is missing")
            members.append(matrix)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(args.output,"x:gz") as archive:
        for path in members:
            archive.add(path,arcname=path.relative_to(args.results).as_posix(),recursive=False)
    print(f"Verified six tier-0 layouts and wrote {args.output.name}")

if __name__ == "__main__":
    main()
