"""Compare completed D2 revision fits with the immutable formal_v3 references."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.dont_write_bytecode=True
MODELS=("M0","M1","M2")
LABELS=("S","E","I","R")
COLORS=("#0072B2","#D55E00","#009E73")
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(path):
    with path.open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


def table(out,name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (out/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,keys)
        writer.writeheader()
        writer.writerows(rows)


def archive(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def grouped(rows,keys):
    output=defaultdict(list)
    for row in rows:
        output[tuple(row[k] for k in keys)].append(row)
    return output


def error(ref,fit):
    delta=fit-ref
    return dict(rmse=float(np.sqrt(np.mean(delta**2))),mae=float(np.mean(np.abs(delta))),
                rel_l2=float(np.linalg.norm(delta)/np.linalg.norm(ref)),
                bias=float(np.mean(delta)),
                pearson=float(np.corrcoef(ref,fit)[0,1]) if np.std(fit)>1.e-13 and np.std(ref)>1.e-13 else None)


def evaluate(out,root,project):
    sys.path.insert(0,str(project.resolve()))
    from src.pinn_model import SEIRPINN
    from src.formal_selection import score
    torch.set_num_threads(1)

    jobs=load(out/"task_manifest.json")
    kind="grid" if "physics_step" in jobs[0]["config_changes"] else "noise"
    names=("0.25 d","0.125 d") if kind=="grid" else ("1%","3%")
    plan=load(out/"revision_plan.json")
    original=load(root/"Stage2_Cross_Identification/results_official_formal_v3/formal_experiment_config.json")
    archived=root/"Stage2_Cross_Identification/results_official_formal_v3"
    truth=archive(root/"Stage2_Cross_Identification/data/evaluation/D2.npz")
    expected=load(out/"protected_sources.json")
    assert all(sha(Path(src))==h for src,h in expected.items())
    old_scores={(r["repeat"],r["model"]):r for r in read_table(archived/"model_selection_scores.csv")
                if r["data"]=="D2" and r["repeat"].startswith("repeat")}
    old_curves={(r["repeat"],r["model"],q):float(r["rmse"]) for q in ("alpha","beta")
                for r in read_table(archived/f"{q}_metrics.csv")
                if r["data"]=="D2" and r["repeat"].startswith("repeat")}
    metrics,phys,optim,ranks,tracks=[],[],[],[],[]
    for job in jobs:
        rep,model=job["repeat"],job["model"]
        cases=(Path(job["baseline"]),out/"runs"/rep/f"D2_{model}")
        configs=(dict(original["original_config"],**original["repeats"][rep]),job["config"])
        new_obs=(out/"observations"/rep/"D2.npz" if kind=="noise" else Path(job["observation"]))
        for index,(p,cfg,obs_file,label) in enumerate(zip(cases,configs,
               (job["baseline_obs"],new_obs),names)):
            pred=archive(p/"predictions.npz")
            diag=load(p/"diagnostics.json")
            assert diag["observation_sha256"]==sha(Path(obs_file))
            assert diag["adam_steps"]==19000 and diag["lbfgs_iterations"]<=plan["lbfgs_final_cumulative_max"]
            assert all(np.isfinite(pred[k]).all() for k in ("time","state","alpha","beta","residual"))
            assert diag["initial_sha256"]==job["initial_sha256_new" if index else "original_initial_sha256"]
            prefix=dict(condition=label,repeat=rep,model=model,data_seed=job["data_seed"],train_seed=job["train_seed"],
                        training_h=cfg["physics_step"],noise=cfg["noise"])
            obs=archive(Path(obs_file))
            ic=score(obs["time"],obs["observed_ir"],pred["time"],pred["state"],cfg,diag["final"]["obs"],
                     job["parameter_count"],job["parameter_count"]-1273)
            if index==0:
                for q in ("aic","bic"): np.testing.assert_allclose(ic[q],float(old_scores[rep,model][q]),rtol=2e-12)
            ranks.append(dict(**prefix,**ic))
            history=read_table(p/"training_log.csv")
            logged={int(r["step"]):float(r["total"]) for r in history if r["stage"]=="lbfgs"}
            stop=diag["lbfgs_iterations"]
            db=diag["final"]
            optim.append(dict(**prefix,adam_steps=diag["adam_steps"],lbfgs_iterations=stop,
                              selected_step=diag["selected_step"],selected_stage=diag["selected_stage"],
                              status=diag["status"],stop_reason=diag["stop_reason"],wall_seconds=diag["runtime_seconds"],
                              lbfgs_evals=diag["lbfgs_evals"],invalid_trials=diag["lbfgs_invalid_trials"],
                              wolfe_fallbacks=diag["lbfgs_wolfe_fallbacks"],gate=diag["gate"],
                              final_loss=db["total"],observation_loss=db["obs"],native_physics_loss=db["phys"],
                              regularization=db["reg"],selected_grad_inf=db["grad_inf"],
                              terminal_grad_inf=diag["terminal"]["grad_inf"],
                              terminal_last_1000_objective_drop=(logged[stop-1000]-logged[stop])/abs(logged[stop-1000])
                              if stop-1000 in logged else None))
            with torch.no_grad():
                # Both fitted state networks are evaluated on the same time grid,
                # including a single common L1 mesh for fractional residuals.
                common_h=.125 if kind=="grid" else .25
                network=SEIRPINN(model,dict(cfg,physics_step=common_h))
                saved=torch.load(p/"final.pt",map_location="cpu",weights_only=True)
                network.load_state_dict(saved["model"])
                state,res=network.physics()
                time=network.time.numpy()
                state,alpha,beta=state.numpy(),network.alpha().numpy(),network.beta().numpy()
            mass=float(np.abs(state.sum(axis=1)-1).max())
            assert mass<1e-12 and state.min()>=0
            for j,q in enumerate(LABELS):
                scale=cfg["residual_reference"]*cfg["sigma_f"]
                phys.append(dict(**prefix,state=q,common_h=common_h,eval_nodes=len(res),
                                 rmse=float(np.sqrt(np.mean(res[:,j].numpy()**2))),
                                 mean_abs=float(res[:,j].abs().mean()),max_abs=float(res[:,j].abs().max()),
                                 scaled_rmse=float(np.sqrt(np.mean(res[:,j].numpy()**2)))/scale,
                                 max_mass_error=mass,min_state=float(state[:,j].min())))
            # The published Stage 2 parameter/state metrics use h=.25, so retain
            # that common reporting grid even when residuals are tested at .125.
            stride=round(.25/common_h)
            t=time[::stride]
            source_idx=np.rint(t/float(truth["step"])).astype(int)
            np.testing.assert_allclose(truth["time"][source_idx],t,rtol=0,atol=1e-12)
            vals={"alpha":alpha[::stride],"beta":beta[::stride]}
            vals.update(zip(LABELS,state[::stride].T))
            actual={k:truth[k][source_idx] for k in ("alpha","beta")}
            actual.update(zip(LABELS,truth["state"][source_idx].T))
            for q in vals:
                record=error(actual[q],vals[q])
                if index==0 and q in ("alpha","beta"):
                    np.testing.assert_allclose(record["rmse"],old_curves[rep,model,q],rtol=3e-12)
                metrics.append(dict(**prefix,quantity=q,common_metric_h=.25,**record))
                tracks.extend(dict(**prefix,quantity=q,day=day,truth=y,estimate=x)
                              for day,x,y in zip(t,vals[q],actual[q]))
    ranking=[]
    for (condition,rep),group in grouped(ranks,("condition","repeat")).items():
        by_model={r["model"]:r for r in group}
        assert len(by_model)==3
        for metric in ("aic","bic"):
            order=sorted(by_model,key=lambda model:by_model[model][metric])
            values=[by_model[m][metric] for m in order]
            for rank,(m,v) in enumerate(zip(order,values),1):
                by_model[m][f"rank_{metric}"]=rank
                by_model[m][f"delta_{metric}"]=v-values[0]
            ranking.append(dict(condition=condition,repeat=rep,criterion=metric,
                                ranking=" < ".join(order),winner=order[0],margin_to_next=values[1]-values[0]))
    beta_rmse={(r["condition"],r["repeat"],r["model"]):r["rmse"] for r in metrics if r["quantity"]=="beta"}
    ratios=[]
    for (condition,rep),group in grouped(ranks,("condition","repeat")).items():
        best=beta_rmse[condition,rep,"M2"]
        ratios.append(dict(condition=condition,repeat=rep,M0_to_M2=beta_rmse[condition,rep,"M0"]/best,
                           M1_to_M2=beta_rmse[condition,rep,"M1"]/best))
    paired=[]
    for (rep,model,q),rows in grouped(metrics,("repeat","model","quantity")).items():
        old,new=(next(r for r in rows if r["condition"]==c) for c in names)
        paired.append(dict(repeat=rep,model=model,quantity=q,baseline_rmse=old["rmse"],new_rmse=new["rmse"],
                           change=new["rmse"]-old["rmse"],relative_change=new["rmse"]/old["rmse"]-1))
    summary=[]
    for (cond,m,q),rows in grouped(metrics,("condition","model","quantity")).items():
        rm=[r["rmse"] for r in rows]
        summary.append(dict(condition=cond,model=m,quantity=q,n=len(rm),mean_rmse=float(np.mean(rm)),
                            sd_rmse=float(np.std(rm,ddof=1)) if len(rm)>1 else None,
                            mean_mae=float(np.mean([r["mae"] for r in rows])),
                            mean_bias=float(np.mean([r["bias"] for r in rows]))))
    stats=[]
    for (model,q),rows in grouped(paired,("model","quantity")).items():
        changes=[r["change"] for r in rows]
        stats.append(dict(model=model,quantity=q,n=len(rows),mean_paired_rmse_change=float(np.mean(changes)),
                          sd_paired_rmse_change=float(np.std(changes,ddof=1)) if len(rows)>1 else None,
                          mean_relative_change=float(np.mean([r["relative_change"] for r in rows])),
                          count_lower_rmse=sum(r["change"]<0 for r in rows)))
    for name,rows in (("parameter_and_state_errors",metrics),("physical_residuals_common_grid",phys),("optimization",optim),
                      ("model_selection",ranks),("rankings",ranking),("beta_error_ratios",ratios),("paired_rmse",paired),
                      ("rmse_condition_summary",summary),("paired_rmse_summary",stats),("curve_data",tracks)):
        table(out,name,rows)
    plots(out,names,tracks,summary,ratios,ranks)
    (out/"verification.json").write_text(json.dumps(dict(checked_source_files=len(expected),unchanged=True,
         comparison=kind,official_reference_rmse_reproduced=True,official_information_criteria_reproduced=True,
         original_fits_loaded=len(jobs),new_fits_loaded=len(jobs)),indent=2)+"\n",encoding="utf-8")
    print(kind,len(jobs),"pairs complete",flush=True)


def plots(out,names,tracks,summary,ratios,ranks):
    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(out/f"{name}.{ext}",dpi=300,bbox_inches="tight")
        plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(9,5.7),constrained_layout=True,sharey="row")
    for j,q in enumerate(("alpha","beta")):
        for i,label in enumerate(names):
            ax=axs[j,i]
            data=[r for r in tracks if r["quantity"]==q and r["condition"]==label]
            groups=grouped(data,("model","repeat"))
            first=next(iter(groups.values()))
            t=[r["day"] for r in first]
            ax.plot(t,[r["truth"] for r in first],label="Truth",c="#222222",lw=1.15,zorder=6)
            for m,color in zip(MODELS,COLORS):
                a=np.array([[r["estimate"] for r in rows] for (k,_),rows in groups.items() if k==m])
                mean=a.mean(axis=0)
                ax.plot(t,mean,label=m,color=color)
                if len(a)>1:
                    spread=a.std(axis=0,ddof=1)
                    ax.fill_between(t,mean-spread,mean+spread,color=color,alpha=.13,linewidth=0)
            ax.set(title=f"({chr(97+j*2+i)}) {q}, {label}",ylabel=q,xlabel="Day")
            ax.grid(alpha=.17)
    axs[0,0].legend(frameon=False,ncol=2,fontsize=8)
    save(fig,"Fig1_D2_parameter_recovery")

    fig,axs=plt.subplots(2,2,figsize=(9,6),constrained_layout=True)
    for j,q in enumerate(LABELS):
        ax=axs.flat[j]
        for i,label in enumerate(names):
            group=[next(r for r in summary if r["condition"]==label and r["model"]==m and r["quantity"]==q)
                   for m in MODELS]
            ax.bar(np.arange(3)+.32*(i-.5),[r["mean_rmse"] for r in group],.30,
                   yerr=[r["sd_rmse"] for r in group] if group[0]["n"]>1 else None,
                   capsize=3,color=COLORS[i],label=label)
        ax.set(title=f"({chr(97+j)}) {q}",ylabel="State RMSE (fraction)",xticks=np.arange(3),xticklabels=MODELS)
        ax.grid(axis="y",alpha=.17)
    axs[0,0].legend(frameon=False)
    save(fig,"Fig2_D2_state_reconstruction_errors")

    fig,axs=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    for j,measure in enumerate(("M0_to_M2","M1_to_M2")):
        for c,rep in enumerate(sorted({r["repeat"] for r in ratios})):
            pair=[next(r[measure] for r in ratios if r["condition"]==cond and r["repeat"]==rep) for cond in names]
            axs[0].plot(np.arange(2)+(j-.5)*.16,pair,("o-" if j==0 else "s--"),color=COLORS[c],
                        alpha=.9,label=f"{rep.replace('repeat','Seed ')} {'M0/M2' if j==0 else 'M1/M2'}")
    axs[0].axhline(1,color="#777777",ls=":",lw=.8)
    axs[0].set(title="(a) Relative beta RMSE",xticks=np.arange(2),xticklabels=names,ylabel="RMSE ratio")
    axs[0].legend(fontsize=6,frameon=False)
    for n,metric in enumerate(("aic","bic"),1):
        pos=0
        ticks,labels=[],[]
        for cond,rows in grouped(ranks,("condition",)).items():
            for (rep,),group in grouped(rows,("repeat",)).items():
                a=[next(r[f"delta_{metric}"] for r in group if r["model"]==m) for m in MODELS]
                for i,m in enumerate(MODELS):
                    axs[n].bar(pos+(i-1)*.25,a[i],.23,color=COLORS[i],label=m if pos==0 else None)
                ticks.append(pos); labels.append(f"{cond[0]}\n{rep.replace('repeat','s')}")
                pos+=1
        axs[n].set(title=f"({chr(97+n)}) {metric.upper()}-type comparison",ylabel=f"Δ{metric.upper()}",
                   xticks=ticks,xticklabels=labels)
        axs[n].legend(frameon=False,fontsize=7)
    save(fig,"Fig3_D2_error_ratios_and_model_selection")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","project","out"): p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    evaluate(a.out.resolve(),a.root.resolve(),a.project.resolve())

