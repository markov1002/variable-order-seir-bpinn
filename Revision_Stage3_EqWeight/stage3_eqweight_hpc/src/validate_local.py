"""Low-cost functional checks. Run from the extracted package root."""
import argparse
import json
from pathlib import Path
import contextlib
import io
from types import SimpleNamespace

import numpy as np
import torch

from .fix1.common import NAMES, load, write_csv, write_json
from .fix1.model import RealModel
from .fix1.train import assess
from .run_full import window, plans, run_tiers, get_last, coordinates, chains, SAMPLING, run
from .fix1.workflow import load_prepared, set_threads
from .posterior import export_tier
from . import submit


def validate(out, smoke):
    set_threads()
    out.mkdir(parents=True,exist_ok=True)
    for p in Path("src").rglob("*.py"):
        compile(p.read_text(encoding="utf-8-sig"),str(p),"exec")
    configs = []
    for name in NAMES:
        source, dates, _, counts, _ = load(name)
        model = RealModel(*window(name))
        cfg=model.cfg
        theta=model.init().requires_grad_()
        objective,grad=assess(model,theta)
        expected=132+cfg.n_alpha_basis+cfg.n_beta_basis+3
        assert model.D-1121==expected
        torch.linalg.cholesky(model.Qb)
        parts=model.unpack(theta.detach())
        mean=model.state(parts,model.t_obs)[...,2:]
        eta=model.eta(parts)
        exact= torch.stack((model.obs_scale_ref_I*mean[:,0].clamp_min(1e-16),
                            mean[:,1].square()),dim=-1)
        torch.testing.assert_close(model.noise(parts,mean).square(),model.noise_floor.square()+eta.square()*exact)
        if model.Ka:
            weights=torch.ones(model.Ka)/model.Ka
            torch.testing.assert_close(weights@torch.linalg.solve(model.Qa,weights),
                                       torch.tensor(cfg.alpha_level_sd**2/model.Ka),atol=3e-11,rtol=3e-11)
        assert len(dates)==cfg.n_obs and counts.shape==(cfg.n_obs,2) and cfg.sigma==source.sigma and cfg.gamma==source.gamma
        configs.append(dict(name=name,observations=cfg.n_obs,start=dates[0],end=dates[-1],N=cfg.N,
                            sigma=cfg.sigma,gamma=cfg.gamma,alpha_basis=model.Ka,beta_basis=model.Kb,
                            map_seed=cfg.seed,free_dim=expected,initial_loss=objective["loss"],gradient_l2=float(grad.norm())))
    write_csv(out/"six_configurations.csv",[list(configs[0]),*[list(r.values()) for r in configs]])
    decisions=[]
    for statuses, expected in (([True],(0,True)),([False,True],(1,True)),([False,False],(None,False))):
        steps=[]
        def runner(tier):
            steps.append(tier)
            return statuses[tier]
        assert run_tiers(runner)==expected and len(steps)==len(statuses)
        decisions.append(dict(statuses=statuses,visited=steps,result=list(expected)))
    old=submit.ROOT
    submit.ROOT=out/"scheduler_fixture"
    submit.ROOT.mkdir(exist_ok=True)
    calls=[]
    def fake(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="s3eq_Italy_M0\nunrelated1\nunrelated2\nunrelated3\nunrelated4\n"
                               if command[0]=="squeue" else "41231\n")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            submit.submit(False,run=fake)
        assert [c[-1] for c in calls if c[0]=="sbatch"]==["Italy_M1"]
    finally:
        submit.ROOT=old
    result=dict(configs=configs,tier_transition=decisions,quota_fixture=calls,syntax=True)
    if smoke is not None:
        name="Malaysia_M2"
        run(name,smoke,smoke=True,serial=True)
        model=get_last(name,smoke/name,True)
        prepared=load_prepared(model,smoke/name,True,SAMPLING["polish"])
        rep=coordinates(model,smoke/name)
        z=torch.full((len(model.free),),.05)
        torch.testing.assert_close(rep.to_sampler(rep.to_centered(z)),z,atol=1e-9,rtol=0)
        diag0=json.loads((smoke/name/"tier0/diagnostics.json").read_text(encoding="utf-8"))
        assert not diag0["passed"]
        # Execute the actual second-tier Pyro path with a tiny iteration budget.
        exports=[]
        def short_tier(tier):
            if tier==0:
                exports.append(diag0)
                return diag0["passed"]
            data=chains(name,smoke/name,tier,True,True)
            diag=export_tier(model,data,plans(True,tier),smoke/name/"tier1",prepared["geometry_sha256"])
            exports.append(diag)
            return diag["passed"]
        assert run_tiers(short_tier)==(None,False)
        assert len(exports)==2 and all(d["target_sha256"]==prepared["geometry_sha256"] for d in exports)
        result.update(short_chain_diagnostics=exports,same_target_both_tiers=True,
                      fisher=json.loads((smoke/name/"fisher_validation.json").read_text(encoding="utf-8")))
    write_json(out/"local_validation.json",result)
    print("Local validation complete.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",type=Path)
    args=parser.parse_args()
    validate(args.out.resolve(),args.smoke.resolve() if args.smoke else None)

