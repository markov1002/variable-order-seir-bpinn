"""Train exactly three observation-ablation models with the frozen formal_v3 engine."""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
sys.dont_write_bytecode=True

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def value(path):
    return json.loads(path.read_bytes())


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        if os.name=="nt":
            import msvcrt
            if not f.tell(): f.write(b"0"); f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def i_only_view(path, config, device):
    with np.load(path,allow_pickle=False) as data:
        if set(data)!= {"time","observed_ir"}:
            raise ValueError("Unexpected archived training fields")
        days=data["time"]
        obs=data["observed_ir"][:, :1].copy()
    if not np.array_equal(days,np.arange(config["end"]+1)) or not np.isfinite(obs).all() or (obs<0).any():
        raise ValueError("Invalid I-only training data")
    if obs.shape!=(len(days),1) or obs[0,0]!=config["initial"][2]:
        raise ValueError("Initial I differs from the shared hard constraint")
    y=torch.as_tensor(obs,dtype=torch.float64,device=device)
    indices=torch.as_tensor(np.rint(days/config["physics_step"]).astype(np.int64),device=device)
    return indices,y,config["noise"]*y.abs().clamp_min(config["observation_floor"])


def fit_function(base):
    # Reuse the exact formal objective body, with one local replacement.
    previous="fit = ((states[indices, 2:] - y) / scale).square().mean()"
    update="fit = 0.5 * ((states[indices, 2:3] - y) / scale).square().mean()"
    source=inspect.getsource(base)
    if source.count(previous)!=1:
        raise ValueError("Archived objective differs from the audited definition")
    scope=base.__globals__.copy()
    exec(compile(source.replace(previous,update),"<i_only_observation_term>","exec"),scope)
    return scope["objective"]


def run(project,official,out,repeat,audit_only):
    sys.path.insert(0,str(project.resolve()))
    from src import formal_training as formal
    from src import trainer
    from src.losses import observation_file

    torch.set_num_threads(1)
    plan=value(formal.PLAN)
    manifest=value(formal.OBS)
    canonical=official/"Stage2_Cross_Identification/results_official_formal_v3"
    archived = value(canonical/formal.PLAN.name)
    archived["adapter_sha256"] = sha(project/"src/formal_training.py")
    assert value(formal.PLAN) == archived
    assert sha(formal.OBS) == sha(canonical/formal.OBS.name)
    if trainer.source_fingerprint()!=plan["original_training_source_sha256"]:
        raise ValueError("Training source has changed")
    if str(torch.__version__)!=value(formal.OUT/"environment.json")["torch"]:
        raise ValueError("Torch differs from the formal environment")
    opt=fit_function(trainer.objective)
    source=sha(Path(__file__))
    source_paths=[formal.PLAN,formal.OBS,formal.BASE,project/"src/formal_training.py",
                  *[project/f"src/{x}.py" for x in trainer.TRAINING_FILES]]
    audit=[]
    for name in plan["repeats"]:
        obs=formal.observation_path(name,"D2")
        orig=formal.folder(name,"D2_M2")
        c=dict(plan["original_config"],**plan["repeats"][name])
        cfg_digest=sha(formal.PLAN)
        d=value(orig/"diagnostics.json")
        meta=value(orig/"provenance.json")
        assert cfg_digest==meta["configuration_sha256"]
        assert d["adam_steps"]==19000 and d["lbfgs_iterations"]==plan["lbfgs_final_cumulative_max"]
        assert d["observation_sha256"]==sha(obs)==manifest["files"][obs.relative_to(formal.ROOT).as_posix()]
        assert meta["data_seed"]==c["data_seed"] and meta["train_seed"]==c["training_seed"]
        model=formal.SEIRPINN("M2",c)
        assert trainer.initial_fingerprint(model)==d["initial_sha256"]==manifest["groups"][name]["initial_sha256"]
        a=observation_file(obs,c,"cpu")
        b=i_only_view(obs,c,"cpu")
        torch.testing.assert_close(a[1][:,:1],b[1],atol=0,rtol=0)
        torch.testing.assert_close(a[2][:,:1],b[2],atol=0,rtol=0)
        with torch.no_grad():
            losses=trainer.objective(model,a)
            masked=opt(model,b)
            changed=(a[0],torch.stack((a[1][:,0],a[1][:,1]+10),dim=1),a[2])
            states=model.state(model.time)
            r_term=.5*((states[a[0],3]-a[1][:,1])/a[2][:,1]).square().mean()
            torch.testing.assert_close(losses[0]-masked[0],r_term,atol=1e-8,rtol=2e-13)
            for i in range(2,6): torch.testing.assert_close(losses[i],masked[i],atol=0,rtol=0)
            torch.testing.assert_close(opt(model,(changed[0],changed[1][:,:1],b[2]))[0],masked[0],atol=0,rtol=0)
        paths=[obs,orig/"predictions.npz",orig/"diagnostics.json",orig/"provenance.json",orig/"final.pt"]
        source_paths.extend(paths)
        audit.append(dict(repeat=name,config=c,config_sha256=cfg_digest,initial_sha256=d["initial_sha256"],
                          I_sha256=hashlib.sha256(b[1].numpy().tobytes()).hexdigest(),IR_observation_file=str(obs),
                          IR_final_predictions=str(orig/"predictions.npz"),IR_diagnostics_file=str(orig/"diagnostics.json"),
                          objective_difference_at_initial=float(losses[0]-masked[0]),
                          common_I_weight=0.5,physical_scale=c["residual_reference"]*c["sigma_f"]))
    if audit_only:
        dump(out/"pairing_audit.json",audit)
        dump(out/"protected_sources.json",{str(p):sha(p) for p in source_paths})
        print("Verified all three paired inputs and full objective",flush=True)
        return
    if not (out/"pairing_audit.json").is_file():
        raise ValueError("Run the formal pairing audit first")
    destination=out/"runs"/repeat/"D2_M2"
    row=next(a for a in audit if a["repeat"]==repeat)
    dump(out/"configs"/f"{repeat}.json",dict(**row,final_lbfgs_budget=plan["lbfgs_final_cumulative_max"]))
    original_run=trainer._train
    def signed_run(key,dest,config,config_hash,obs_hash,device):
        tag=hashlib.sha256(f"{config_hash}:I_only:{source}".encode()).hexdigest()
        return original_run(key,dest,config,tag,obs_hash,device)
    with exclusive(destination/".ablation.lock"),patch.object(formal,"folder",lambda g,k:destination), \
         patch.object(formal,"observation_file",i_only_view),patch.object(trainer,"objective",opt), \
         patch.object(trainer,"_train",signed_run):
        formal.train(repeat,"D2_M2")
    print(f"Complete I-only {repeat}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("project","official","out"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--repeat",choices=("repeat1","repeat2","repeat3"))
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    if args.audit == bool(args.repeat):
        p.error("Use exactly one of --audit or --repeat")
    if args.out.resolve()==args.official.resolve() or args.out.resolve()==args.project.resolve() or \
       args.project.resolve() in args.out.resolve().parents:
        raise ValueError("Use a distinct revision directory")
    run(args.project.resolve(),args.official.resolve(),args.out.resolve(),args.repeat,args.audit)

