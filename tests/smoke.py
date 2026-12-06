"""Check the released archive in a temporary copy without fitting or NUTS."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[1]
ST1="Stage1_Synthetic_BPINN_V5"
ST2="Stage2_Cross_Identification"
ST3="Revision_Stage3_EqWeight/stage3_eqweight_hpc"
ST4="Revision_Stage4_EqWeight"
ST5="Stage5_Rolling_Probabilistic_Forecasting/official_code_and_config"
M3="Supporting_Analysis/Appendix_A_M3"

def compile_tree(root):
    py=list(root.rglob("*.py"))
    cfg=list(root.rglob("*.json"))
    dependencies=set()
    for source in py:
        program=ast.parse(source.read_text(encoding="utf-8-sig"),filename=source.name)
        compile(program,source.name,"exec")
        for node in ast.walk(program):
            if isinstance(node,ast.Import):
                dependencies.update(name.name.split(".")[0] for name in node.names)
            if isinstance(node,ast.ImportFrom) and node.level==0:
                dependencies.add(node.module.split(".")[0])
    for source in cfg:
        json.loads(source.read_text(encoding="utf-8-sig"))
    return len(py),len(cfg),sorted(dependencies)

def run(root,raw,log_dir):
    py,conf,imports=compile_tree(root)
    print(f"Syntax OK for {py} Python files and {conf} JSON files",flush=True)
    print("Import roots:",", ".join(imports),flush=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",MPLBACKEND="Agg",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONUTF8="1")
    env.pop("PYTHONPATH",None)
    env.pop("STAGE5_RESULTS_DIR",None)
    env["MPLCONFIGDIR"]=str(root.parent/"matplotlib")
    commands=[
        ("frozen",[ "scripts/prepare_data.py"],""),
        ("deps",["-c","import numpy, scipy, torch, pyro, arviz, pandas, matplotlib, xarray, psutil; print('Scientific imports OK')"],""),
        ("stage1",["-c","from spline_frac_seir_bpinn_v5 import load_group, plan_for; [load_group(plan_for(x)) for x in ('A','B')]; print('Both frozen MAP/geometry groups loaded')"],ST1),
        ("stage2",["-m","scripts.run_formal","--stage","prepare","--jobs","1"],ST2),
        ("stage3",["-m","src.validate_local","--out",str(root.parent/"stage3_checks")],ST3),
        ("stage3-report",["-m","src.public_archive_report","--help"],ST3),
        ("stage4",["-c","import numpy as n; from run_stage4_eqweight_update import find_window_crossing as f; a=f(n.array([0.,1.,2.]),n.array([[1.5,0.5,0.8]]),0,2,'down'); n.testing.assert_allclose(a[0],[.5]); print('Crossing fixture OK')"],ST4),
        ("stage4-cli",["run_stage4_eqweight_update.py","--help"],ST4),
        ("stage5",["-m","src.verify_package"],ST5),
        ("stage5-cli",["-m","src.runner","--help"],ST5),
        ("stage5-baselines",["-m","src.baselines","--help"],ST5),
        ("stage5-aggregation",["-m","src.aggregate","--help"],ST5),
        ("prior",["run_prior_posterior_alpha.py","--help"],"Revision_Prior_Posterior_Alpha"),
        ("l1",["-c","from verify_l1 import setup; from pathlib import Path; c,a,b,s,k,_=setup(Path('..').resolve()); assert len(k)==4; print('Archived L1 references imported')"],"Revision_L1_Verification"),
        ("l1-grid",["Revision_L1_Verification/verify_forecast_grid.py","--root",".","--out","runs/l1-grid"],""),
        ("l1-extra",["Revision_L1_Verification/verify_supplemental.py","--root",".","--out","runs/l1-extra","--stage1-input","Stage1_Synthetic_BPINN_V5/inputs/data.npz"],""),
        ("stage2-baselines",["-c","from pathlib import Path; d=Path('Stage2_Cross_Identification/results_official_formal_v3'); assert all((d/f).is_file() for f in ('alpha_metrics.csv','beta_metrics.csv','model_selection_scores.csv')); print('Stage 2 comparator CSVs OK')"],""),
        ("dynamics",["run_diagnostics.py","--help"],"Revision_Dynamics_Diagnostics"),
        ("forecast-eval",["forecast_evaluation.py","--help"],"Revision_Forecast_Evaluation"),
        ("appendix-a",["run_m3.py","--preflight"],M3),
        ("appendix-a-eval",["evaluate_m3.py"],M3),
        ("grid",["train_revision.py","--help"],"Revision_Grid_Refinement"),
        ("noise",["train_revision.py","--help"],"Revision_Noise_Robustness"),
        ("i-only",["train_i_only.py","--help"],"Revision_Observation_Identifiability"),
    ]
    if raw:
        commands.append(("rebuild",["scripts/prepare_data.py","--raw-dir",str(raw.resolve()),
                                    "--output",str(root.parent/"rebuilt")],""))
        commands.append(("dynamics-run",["Revision_Dynamics_Diagnostics/run_diagnostics.py","--root",".",
                                         "--out","runs/dynamics","--historical",str(raw.resolve()),
                                         "--italy-raw",str((raw/"dpc-italy.csv").resolve())],""))

    def run_one(item):
        key,args,cwd=item
        proc=subprocess.run([sys.executable,"-B",*args],cwd=root/cwd,env=env,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                            encoding="utf-8",errors="replace",timeout=150)
        if log_dir:
            (log_dir/f'{key}.log').write_text(proc.stdout,encoding="utf-8")
        print(f"{key}: {'PASS' if proc.returncode==0 else 'FAIL'}",flush=True)
        if proc.returncode:
            print(proc.stdout[-4500:],flush=True)
        return dict(test=key,passed=proc.returncode==0)

    # M3 preflight writes its effective configuration; verify the shipped checkpoint
    # against the untouched archive first by running these jobs sequentially at the end.
    appendix=[item for item in commands if item[0].startswith("appendix-a")]
    with ThreadPoolExecutor(max_workers=3) as pool:
        status=list(pool.map(run_one,(item for item in commands if item not in appendix)))
    status.extend(run_one(item) for item in reversed(appendix))
    return status,py,conf

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir",type=Path)
    parser.add_argument("--log-dir",type=Path)
    args=parser.parse_args()
    if args.log_dir:
        args.log_dir.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="amm-reproduction-") as tmp:
        copy=Path(tmp)/"package"
        shutil.copytree(ROOT,copy,ignore=shutil.ignore_patterns("__pycache__","results"))
        results,py,conf=run(copy,args.raw_dir,args.log_dir)
    if args.log_dir:
        (args.log_dir/"results.json").write_text(json.dumps(dict(checks=results,python=py,json=conf),indent=2))
    return int(not all(item["passed"] for item in results))

if __name__=="__main__":
    raise SystemExit(main())
