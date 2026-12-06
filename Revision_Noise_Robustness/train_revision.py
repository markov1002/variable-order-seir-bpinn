"""Run only the 3 refined-grid and 9 three-percent D2 PINN fits."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def source_setup(project, root):
    sys.path.insert(0, str(project.resolve()))
    from src import formal_training as formal
    from src import trainer
    canonical = root/"Stage2_Cross_Identification/results_official_formal_v3"
    archived = load(canonical/formal.PLAN.name)
    archived["adapter_sha256"] = digest(project/"src/formal_training.py")
    assert load(formal.PLAN) == archived
    assert digest(formal.OBS) == digest(canonical/formal.OBS.name)
    plan = load(formal.PLAN)
    assert trainer.source_fingerprint()==plan["original_training_source_sha256"]
    assert digest(formal.BASE)==plan["original_config_sha256"]
    assert digest(project/"src/formal_training.py")==plan["adapter_sha256"]
    assert str(torch.__version__)==load(formal.OUT/"environment.json")["torch"]
    return formal, trainer, plan, load(formal.OBS)


def prepare(project, root, out, experiment):
    formal, trainer, plan, manifest = source_setup(project,root)
    torch.set_num_threads(1)
    shared = plan["original_config"]
    groups = list(plan["repeats"])
    if experiment=="grid":
        groups = groups[:1]
    selected_changes = {"physics_step":shared["physics_step"]/2} if experiment=="grid" else {"noise":.03}
    truth_file = root/"Stage2_Cross_Identification/data/evaluation/D2.npz"
    frozen = load(truth_file.parents[1]/"frozen_manifest.json")
    assert digest(truth_file)==frozen["files"]["evaluation/D2.npz"]
    truth = archive(truth_file)
    clean = truth["daily_state"][:,2:]
    sources=[formal.PLAN,formal.OBS,formal.BASE,truth_file,project/"src/formal_training.py",
             *[project/f"src/{x}.py" for x in trainer.TRAINING_FILES]]
    jobs=[]
    for rep in groups:
        seed = plan["repeats"][rep]
        obs = formal.observation_path(rep,"D2")
        sources.append(obs)
        assert digest(obs)==manifest["files"][obs.relative_to(project).as_posix()]
        prev = archive(obs)
        rng = np.random.default_rng(seed["data_seed"])
        eps = rng.standard_normal(clean.shape)
        eps_sha = hashlib.sha256(eps.tobytes()).hexdigest()
        assert eps_sha==manifest["groups"][rep]["standardized_noise_sha256"]
        def observation(noise):
            value=np.maximum(0,clean+noise*np.maximum(abs(clean),shared["observation_floor"])*eps)
            value[0]=clean[0]
            return value
        np.testing.assert_array_equal(prev["observed_ir"],observation(shared["noise"]))
        np.testing.assert_array_equal(prev["time"],truth["daily_time"])
        if experiment=="noise":
            local=out/"observations"/rep/"D2.npz"
            local.parent.mkdir(parents=True,exist_ok=True)
            if local.exists():
                np.testing.assert_array_equal(archive(local)["observed_ir"],observation(.03))
            else:
                np.savez_compressed(local,time=prev["time"],observed_ir=observation(.03))
        else:
            local=obs
        for model in ("M0","M1","M2"):
            key=f"D2_{model}"
            baseline=formal.folder(rep,key)
            sources.extend(baseline/k for k in ("diagnostics.json","provenance.json","predictions.npz","final.pt"))
            old=load(baseline/"diagnostics.json")
            base_config=dict(shared, **seed)
            config=dict(base_config, **selected_changes)
            assert old["observation_sha256"]==digest(obs)
            assert old["adam_steps"]==19000 and old["lbfgs_iterations"]<=plan["lbfgs_final_cumulative_max"]
            m0=formal.SEIRPINN(model,base_config)
            m1=formal.SEIRPINN(model,config)
            assert trainer.initial_fingerprint(m0)==old["initial_sha256"]
            # Grid-dependent beta() values are excluded from the cross-grid check.
            for k,v in m0.state_dict().items():
                torch.testing.assert_close(v,m1.state_dict()[k],atol=0,rtol=0)
            obs_idx, y, sc=formal.observation_file(local,config,"cpu")
            np.testing.assert_array_equal(m1.time[obs_idx].numpy(),truth["daily_time"])
            if experiment=="grid":
                _, y0, sc0=formal.observation_file(obs,base_config,"cpu")
                torch.testing.assert_close(y,y0,atol=0,rtol=0)
                torch.testing.assert_close(sc,sc0,atol=0,rtol=0)
            with torch.no_grad():
                objective=trainer.objective(m1,(obs_idx,y,sc))
                assert torch.isfinite(objective[0])
                residual = m1.physics()[1]
                torch.testing.assert_close(objective[2],(residual/(config["residual_reference"]*config["sigma_f"])).square().mean())
            jobs.append(dict(repeat=rep,model=model,baseline=str(baseline),data_seed=seed["data_seed"],
                             train_seed=seed["training_seed"],epsilon_sha256=eps_sha,
                             baseline_obs=str(obs),observation=str(local),observation_sha256=digest(local),
                             initial_sha256_new=trainer.initial_fingerprint(m1),
                             original_initial_sha256=old["initial_sha256"],config=config,
                             config_changes=selected_changes,parameter_count=sum(x.numel() for x in m1.parameters()),
                             budget=plan["lbfgs_final_cumulative_max"],n_physics=len(m1.time)-1))
    new_plan=dict(plan,original_config=dict(shared,**selected_changes))
    write(out/"revision_plan.json",new_plan)
    write(out/"task_manifest.json",jobs)
    write(out/"protected_sources.json",{str(p.resolve()):digest(p) for p in sources})
    for job in jobs:
        write(out/f"configs/{job['repeat']}_{job['model']}.json",job)
    print(experiment,len(jobs),"jobs verified",flush=True)


def train(project, root, out, repeat, model):
    formal, trainer, _, _ = source_setup(project,root)
    job = next(r for r in load(out/"task_manifest.json") if (r["repeat"],r["model"])==(repeat,model))
    obs = (out/"observations"/repeat/"D2.npz" if "noise" in job["config_changes"]
           else Path(job["observation"]))
    assert digest(obs)==job["observation_sha256"]
    folder=out/"runs"/repeat/f"D2_{model}"
    # Keep formal_v3's exact two-phase optimizer. Change only the observation
    # hash lookup to accept the new, independently verified archive path.
    old_lookup = 'obs_hash = manifest["files"][source_obs.relative_to(ROOT).as_posix()]'
    source=inspect.getsource(formal.train)
    assert source.count(old_lookup)==1
    # The formal fingerprint includes beta() on the native grid, so the
    # adapter uses the newly preflighted fingerprint for a refined mesh.
    scope=vars(formal).copy()
    scope.update(PLAN=out/"revision_plan.json", folder=lambda g,k:folder, observation_path=lambda g,d:obs)
    patched_manifest=load(formal.OBS)
    patched_manifest["groups"][repeat]["initial_sha256"]=job["initial_sha256_new"]
    old_read=scope["read_json"]
    scope["read_json"]=lambda p: patched_manifest if p==formal.OBS else old_read(p)
    # Keep the checkpoint's execution contract tied to the new plan and
    # inputs. Original formal adapter and optimizer files remain untouched.
    exec(compile(source.replace(old_lookup,'obs_hash = digest(source_obs)'),
                 "<formal_v3_revision_adapter>","exec"),scope)
    scope["train"](repeat,f"D2_{model}")
    print(repeat,model,"completed",flush=True)


def launch(project, root, workspace, jobs, kind=None):
    listing=[]
    if kind is not None:
        prepare(project,root,workspace,kind)
        listing.extend((workspace,t) for t in load(workspace/"task_manifest.json"))
        assert len(listing)==(3 if kind=="grid" else 9)
    else:
        locs=(workspace/"Revision_Grid_Refinement",workspace/"Revision_Noise_Robustness")
        for loc,k in zip(locs,("grid","noise")):
            prepare(project,root,loc,k)
            listing.extend((loc,t) for t in load(loc/"task_manifest.json"))
        assert len(listing)==12
    def invoke(pair):
        loc,t=pair
        log=loc/f"logs/{t['repeat']}_{t['model']}.log"
        log.parent.mkdir(parents=True,exist_ok=True)
        args=[sys.executable,"-B","-u",str(Path(__file__).resolve()),"train",
              "--project",str(project),"--root",str(root),"--out",str(loc),
              "--repeat",t["repeat"],"--model",t["model"]]
        with log.open("a",encoding="utf-8") as stream:
            code=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT).returncode
        return loc.name,t["repeat"],t["model"],code
    failures=[]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results=[pool.submit(invoke,p) for p in listing]
        for future in as_completed(results):
            res=future.result()
            print(*res,flush=True)
            if res[-1]: failures.append(res)
    if failures:
        raise RuntimeError(failures)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("launch","prepare","train"))
    for arg in ("project","root","out"): parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--kind",choices=("grid","noise"))
    parser.add_argument("--repeat",choices=("repeat1","repeat2","repeat3"))
    parser.add_argument("--model",choices=("M0","M1","M2"))
    parser.add_argument("--jobs",type=int,default=6)
    a=parser.parse_args()
    project,root,out=a.project.resolve(),a.root.resolve(),a.out.resolve()
    protected = {
        "Stage1_Synthetic_BPINN_V5", "Stage2_Cross_Identification",
        "Revision_Stage3_EqWeight", "Revision_Stage4_EqWeight",
        "Stage5_Rolling_Probabilistic_Forecasting", "Supporting_Analysis",
        "Revision_Dynamics_Diagnostics", "Revision_Forecast_Evaluation",
        "Revision_L1_Verification", "Revision_Observation_Identifiability",
        "Revision_Prior_Posterior_Alpha", "data", "docs", "scripts", "tests",
    }
    rev_roots = {root/"Revision_Grid_Refinement", root/"Revision_Noise_Robustness"}
    if out==project or project in out.parents or out==root or out in rev_roots or (
       root in out.parents and out.relative_to(root).parts[0] in protected):
        raise ValueError("Output must be a dedicated revision directory such as runs/grid or runs/noise")
    if a.command=="launch":
        launch(project,root,out,a.jobs,a.kind)
    elif a.command=="prepare":
        if a.kind is None:
            parser.error("prepare requires --kind grid or --kind noise")
        prepare(project,root,out,a.kind)
    else:
        train(project,root,out,a.repeat,a.model)


if __name__=="__main__":
    main()

