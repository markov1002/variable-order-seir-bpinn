"""Evaluate paired I-only / I+R checkpoints after all training has completed."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS=("I-only","I/R")
COLORS=("#D55E00","#0072B2")
PARAMS=("alpha","beta")
SEGMENTS=("all","early","middle","late")
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save_table(out,name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (out/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows(rows)


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def errors(y,x):
    delta=x-y
    denom=np.linalg.norm(y)
    return dict(rmse=rmse(delta),mae=float(np.abs(delta).mean()),
                relative_l2=float(np.linalg.norm(delta)/denom) if denom else None,
                pearson=float(np.corrcoef(x,y)[0,1]) if np.ptp(y)>0 and np.ptp(x)>0 else None,
                signed_mean_error=float(delta.mean()))


def archive(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def eval_all(out,official):
    s2=official/"Stage2_Cross_Identification"
    truth_file=s2/"data/evaluation/D2.npz"
    assert digest(truth_file)==load(s2/"data/frozen_manifest.json")["files"]["evaluation/D2.npz"]
    truth=archive(truth_file)
    formal=s2/"results_official_formal_v3"
    audit=load(out/"pairing_audit.json")
    sources=load(out/"protected_sources.json")
    unchanged={f:digest(Path(f)) for f in sources}
    if sources!=unchanged:
        raise ValueError("Protected inputs changed")
    old={(r["repeat"],p):float(r["rmse"]) for p in PARAMS for r in table(formal/f"{p}_metrics.csv")
         if r["experiment"]=="D2_M2"}
    parms,states,phys,diag,tracks=[],[],[],[],[]
    for e in audit:
        name=e["repeat"]
        config=e["config"]
        obs=archive(Path(e["IR_observation_file"]))
        trained=out/"runs"/name/"D2_M2"
        for group,p,d in (("I-only",trained/"predictions.npz",trained/"diagnostics.json"),
                          ("I/R",Path(e["IR_final_predictions"]),Path(e["IR_diagnostics_file"]))):
            pred=archive(p)
            status=load(d)
            assert status["initial_sha256"]==e["initial_sha256"]
            assert status["adam_steps"]==19000 and status["lbfgs_iterations"]<=10000
            assert all(np.isfinite(x).all() for x in pred.values())
            t=pred["time"]
            index=np.rint(t/float(truth["step"])).astype(int)
            sampled={k:truth[k][index] for k in ("alpha","beta","state")}
            np.testing.assert_allclose(truth["time"][index],t,atol=1e-12,rtol=0)
            obidx=np.searchsorted(t,obs["time"])
            np.testing.assert_array_equal(t[obidx],obs["time"])
            np.testing.assert_array_equal(pred["state"][0],config["initial"])
            key=dict(repeat=name,data_seed=config["data_seed"],train_seed=config["training_seed"],group=group)
            ranges=(np.ones(len(t),dtype=bool),t<40,(t>=40)&(t<80),t>=80)
            for param in PARAMS:
                for label,mask in zip(SEGMENTS,ranges):
                    scores=errors(sampled[param][mask],pred[param][mask])
                    if group=="I/R" and label=="all":
                        np.testing.assert_allclose(scores["rmse"],old[(name,param)],rtol=1e-12)
                    parms.append(dict(**key,parameter=param,segment=label,n=int(mask.sum()),**scores))
            for j,channel in enumerate("SEIR"):
                states.append(dict(**key,channel=channel,reference="truth_0.25_day",
                                   **errors(sampled["state"][:,j],pred["state"][:,j])))
                if j>=2:
                    states.append(dict(**key,channel=channel,reference="noisy_daily_observation_evaluation_only",
                                       **errors(obs["observed_ir"][1:,j-2],pred["state"][obidx[1:],j])))
                res=pred["residual"][:,j]
                phys.append(dict(**key,channel=channel,rmse=rmse(res),max_abs=float(np.abs(res).max()),
                                 scaled_rmse=rmse(res)/e["physical_scale"]))
            diag.append(dict(**key,**{k:status[k] for k in ("status","stop_reason","adam_steps","lbfgs_iterations",
                     "lbfgs_evals","lbfgs_invalid_trials","lbfgs_wolfe_fallbacks","selected_step","runtime_seconds","gate")},
                     **{"selected_"+k:v for k,v in status["final"].items()},
                     **{"terminal_"+k:v for k,v in status["terminal"].items()},
                     max_mass_error=float(np.abs(pred["state"].sum(axis=1)-1).max()),
                     min_state=float(pred["state"].min())))
            for i,time in enumerate(t):
                tracks.append(dict(**key,day=time,alpha=pred["alpha"][i],beta=pred["beta"][i],
                                  alpha_true=sampled["alpha"][i],beta_true=sampled["beta"][i],
                                  **dict(zip("SEIR",pred["state"][i])),
                                  **{f"{c}_true":v for c,v in zip("SEIR",sampled["state"][i])}))
    pairs=[]
    for a in parms:
        if a["group"]!="I-only": continue
        b=next(x for x in parms if all(a[k]==x[k] for k in ("repeat","parameter","segment")) and x["group"]=="I/R")
        pairs.append(dict(repeat=a["repeat"],data_seed=a["data_seed"],train_seed=a["train_seed"],parameter=a["parameter"],
                          segment=a["segment"],I_only_RMSE=a["rmse"],IR_RMSE=b["rmse"],
                          IR_minus_I_only=b["rmse"]-a["rmse"],IR_improvement=1-b["rmse"]/a["rmse"]))
    summaries=[]
    for param in PARAMS:
        for phase in SEGMENTS:
            r=[x for x in pairs if x["parameter"]==param and x["segment"]==phase]
            fields=("I_only_RMSE","IR_RMSE","IR_minus_I_only","IR_improvement")
            moments={f"{k}_{f}":float(func([x[k] for x in r])) for k in fields
                     for f,func in (("mean",np.mean),("sd",lambda q:np.std(q,ddof=1)))}
            summaries.append(dict(parameter=param,segment=phase,n=len(r),IR_wins=sum(x["IR_minus_I_only"]<0 for x in r),
                                  mean_based_improvement=1-moments["IR_RMSE_mean"]/moments["I_only_RMSE_mean"],**moments))
    for name,result in (("parameter_metrics",parms),("state_reconstruction_metrics",states),("physical_residual_metrics",phys),
                        ("optimization",diag),("paired_parameter_rmse",pairs),("paired_summary",summaries),("tracks",tracks)):
        save_table(out,name,result)
    plot(out,tracks,pairs,summaries)
    (out/"source_verification.json").write_text(json.dumps(dict(unchanged_files=len(sources),truth_sha256=digest(truth_file),
         formal_alpha_beta_RMSE_reproduced=True),indent=2)+"\n",encoding="utf-8")
    print("Completed paired evaluation",flush=True)


def plot(out,tracks,pairs,summary):
    def save(fig,name):
        for ext in ("png","pdf"): fig.savefig(out/f"{name}.{ext}",dpi=300,bbox_inches="tight")
        plt.close(fig)
    def curves(ax,key,subtitle):
        sample=[r for r in tracks if r["group"]=="I/R" and r["repeat"]=="repeat1"]
        t=np.array([r["day"] for r in sample])
        ax.plot(t,[r[key+"_true"] for r in sample],color="#111111",label="Truth",lw=1.1,zorder=5)
        for group,color in zip(GROUPS,COLORS):
            values=np.array([[r[key] for r in tracks if r["group"]==group and r["repeat"]==f"repeat{i}"]
                             for i in (1,2,3)])
            mid=values.mean(axis=0); sd=values.std(axis=0,ddof=1)
            ax.plot(t,mid,color=color,label=group)
            ax.fill_between(t,mid-sd,mid+sd,color=color,alpha=.18,linewidth=0)
        ax.set(title=subtitle,xlabel="Day",ylabel="Population fraction" if key in "SEIR" else key)
        ax.grid(alpha=.13)
    fig,axs=plt.subplots(1,2,figsize=(8,3.3),constrained_layout=True)
    for j,key in enumerate(PARAMS): curves(axs[j],key,f"({chr(97+j)}) {key}")
    axs[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Parameter recovery across three seeds (mean ± SD)")
    save(fig,"Fig1_parameter_recovery")
    fig,axs=plt.subplots(2,2,figsize=(8,5.3),constrained_layout=True)
    for j,key in enumerate("SEIR"): curves(axs.flat[j],key,f"({chr(97+j)}) {key}")
    axs[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle("State reconstruction across three seeds (mean ± SD)")
    save(fig,"Fig2_state_reconstruction")
    fig,axs=plt.subplots(2,2,figsize=(8,5.3),constrained_layout=True)
    for j,param in enumerate(PARAMS):
        ax=axs[0,j]
        r=[q for q in pairs if q["parameter"]==param and q["segment"]=="all"]
        for i,row in enumerate(r):
            ax.plot([0,1],[row["I_only_RMSE"],row["IR_RMSE"]],"o-",label=f"Seed {row['train_seed']}")
        ax.set(xticks=[0,1],xticklabels=GROUPS,title=f"({chr(97+j)}) Paired {param} RMSE",ylabel="RMSE")
        ax.legend(frameon=False,fontsize=7)
        ax=axs[1,j]
        rs=[q for q in summary if q["parameter"]==param and q["segment"]!="all"]
        for i,k in enumerate(("I_only","IR")):
            ax.bar(np.arange(3)+(i-.5)*.28,[r[k+"_RMSE_mean"] for r in rs],
                   yerr=[r[k+"_RMSE_sd"] for r in rs],width=.27,capsize=3,label=GROUPS[i],color=COLORS[i])
        ax.set(xticks=[0,1,2],xticklabels=("0–<40","40–<80","80–120"),xlabel="Days",
               ylabel="RMSE",title=f"({chr(99+j)}) {param} by period")
        ax.legend(frameon=False,fontsize=8)
    save(fig,"Fig3_paired_error")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--official",type=Path,required=True)
    a=p.parse_args()
    eval_all(a.out.resolve(),a.official.resolve())

