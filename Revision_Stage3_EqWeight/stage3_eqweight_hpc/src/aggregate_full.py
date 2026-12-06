"""Aggregate finalized models and compare accepted EqWeight fits within country."""
import argparse
import csv
import itertools

import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .fix1.common import ROOT, NAMES, write_csv, write_json
from .fix1.diagnostics import autocorrelation
from .windows import read


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def table(path, records):
    columns = list(dict.fromkeys(k for r in records for k in r))
    if columns:
        write_csv(path,[columns,*[[r.get(k,"") for k in columns] for r in records]])


def scores(name, archive, out):
    # The unit left out is a scored calendar day, with its I and R together.
    loglik = archive["log_likelihood_ir"].sum(-1)
    idata = az.from_dict(posterior={"free":archive["theta"]},log_likelihood={"day":loglik})
    loo = az.loo(idata,pointwise=True,scale="log")
    waic = az.waic(idata,pointwise=True,scale="log")
    table(out/f"{name}_pointwise_ic.csv",[dict(date=d,pareto_k=k,loo_i=l,waic_i=w)
          for d,k,l,w in zip(archive["scored_dates"],loo.pareto_k.values,loo.loo_i.values,waic.waic_i.values)])
    return dict(name=name,elpd_loo=float(loo.elpd_loo),se_loo=float(loo.se),p_loo=float(loo.p_loo),
                elpd_waic=float(waic.elpd_waic),se_waic=float(waic.se),p_waic=float(waic.p_waic),
                n_scored_days=len(archive["scored_dates"]),loo_warning=bool(loo.warning),waic_warning=bool(waic.warning),
                pareto_k_max=float(loo.pareto_k.max()),pareto_k_over_07=int((loo.pareto_k>.7).sum())), (
                    loo.loo_i.values,waic.waic_i.values)


def compare_figures(name, tier, old, out):
    previous = rows(old/name/"trajectory_pointwise_posterior.csv")
    current = rows(tier/"trajectories.csv")
    fig,axs = plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    for ax,obj in zip(axs[0],("alpha","beta")):
        t = [float(r["day"]) for r in current]
        tp = [float(r["day"]) for r in previous]
        for table_data,time,label,color in ((previous,tp,"Old Fix1","#666666"),(current,t,"EqWeight","#006699")):
            ax.plot(time,[float(row[obj+"_mean"]) for row in table_data],label=label,c=color)
            ax.fill_between(time,*[[float(row[obj+"_"+q]) for row in table_data] for q in ("q025","q975")],
                            color=color,alpha=.18)
        ax.set(xlabel="Day",ylabel=obj)
    for ax,c in zip(axs[1],"IR"):
        former=rows(old/name/f"{c}_daily_predictions.csv")
        latest=rows(tier/f"{c}_predictive.csv")
        if [r["date"] for r in former] != [r["date"] for r in latest]:
            raise ValueError(f"Incomparable date windows for {name}/{c}")
        days=np.arange(1,len(latest)+1)
        for t,cols,label,color in ((former,("predictive_mean","predictive_q025","predictive_q975"),"Old Fix1","#666666"),
                                   (latest,("predictive_mean","predictive_q025","predictive_q975"),"EqWeight","#006699")):
            ax.plot(days,[float(r[cols[0]]) for r in t],color=color,label=label)
            ax.fill_between(days,*[[float(row[k]) for row in t] for k in cols[1:]],color=color,alpha=.18)
        ax.scatter(days,[float(r["official"]) for r in latest],s=4,c="black",label="Observed")
        ax.set(xlabel="Day",ylabel=c+" (people)")
    for ax in axs.flat:
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(name)
    fig.savefig(out/f"{name}_comparison.pdf")
    plt.close(fig)


def aggregate(base, allow_partial=False):
    out=base/"summary"
    out.mkdir(parents=True,exist_ok=True)
    old=ROOT/"baseline/fix1"
    old_map={r["experiment"]:r for r in rows(ROOT/"baseline/old_map.csv")}
    old_obs={(r["experiment"],r["channel"]):r for r in rows(old/"six_model_observation_metrics.csv")}
    old_diag={r["experiment"]:r for r in rows(old/"six_model_sampling_diagnostics.csv")}
    gathered={name:read(base/name/"completed.json") for name in NAMES if (base/name/"completed.json").exists()}
    if not allow_partial and len(gathered)!=len(NAMES):
        raise RuntimeError(f"Still pending: {sorted(set(NAMES)-set(gathered))}")
    maps, timings, diagnostic, fit, ic, acf, paired, pointwise=[],[],[],[],[],[],[],{}
    for name, marker in gathered.items():
        sub=base/name
        map_file=next(p for p in (sub/"map").glob("*.json") if "scored_days" in read(p))
        map_report=read(map_file)
        for c,v in map_report["observation"].items():
            maps.append(dict(name=name,channel=c,old_rmse_people=old_map[name][f"{c}_rmse_people"],
                  old_mae_people=old_map[name][f"{c}_mae_people"],**v,**map_report["optimization"]))
        for tier_path in sorted(sub.glob("tier*")):
            d=read(tier_path/"diagnostics.json")
            if "numerical_error" in d:
                diagnostic.append(dict(name=name,tier=tier_path.name,status=marker["status"],
                                       tier_passed=False,numerical_error=d["numerical_error"]))
                continue
            wall=read(tier_path/"sampling_wall.json")
            timing=dict(name=name,tier=tier_path.name,accepted=marker["status"]=="PASS" and tier_path.name==f"tier{marker['accepted_tier']}",
                        prior_model_wall_seconds=old_diag[name]["model_wall_seconds"],
                        coordinator_seconds=wall["last_coordinator_elapsed"],sum_chain_wall=wall["sum_chain_wall"],
                        min_bulk_ess_per_longest_chain_second=(d["bulk_ess"]/max(c["total_seconds"] for c in d["chain_diagnostics"])
                                                               if d["bulk_ess"] is not None else None))
            timings.append(timing)
            for c in d["chain_diagnostics"]:
                diagnostic.append(dict(**timing,status=marker["status"],tier_passed=d["passed"],**c,
                      **{k:d[k] for k in ("rank_rhat","folded_rhat","bulk_ess","tail_ess","failed_quantities","fixed_quantities")},
                      old_divergences=old_diag[name]["model_divergences"],old_depth_hits=old_diag[name]["model_depth_hits"],
                      old_max_rank=old_diag[name]["worst_rank_rhat_rank_rhat"],
                      old_min_bulk=old_diag[name]["worst_bulk_ess_bulk_ess"]))
        if marker["status"]!="PASS":
            continue
        tier=sub/f"tier{marker['accepted_tier']}"
        for v in read(tier/"observation.json"):
            previous=old_obs[name,v["channel"]]
            fit.append(dict(name=name,**v,**{"old_"+k: previous[k] for k in
                       ("rmse_people","mae_people","picp","mpiw_people","standardized_acf1")}))
        for row in rows(tier/"residual_acf.csv"):
            old_res=rows(old/name/f"{row['channel']}_daily_predictions.csv")
            x=np.array([float(r["posterior_mean_standardized_residual"]) for r in old_res])
            acf.append(dict(name=name,**row,old_acf=autocorrelation(x,int(row["lag"]))))
        with np.load(tier/"joint_posterior.npz",allow_pickle=False) as z:
            model_ic,pointwise[name]=scores(name,z,out)
        ic.append(model_ic)
        compare_figures(name,tier,old,out)
    for country in ("Italy","Malaysia"):
        for a,b in itertools.combinations([n for n in pointwise if n.startswith(country+"_")],2):
            for label,x,y in zip(("LOO","WAIC"),pointwise[a],pointwise[b]):
                d=x-y
                paired.append(dict(model_a=a,model_b=b,metric=label,ELPD_a_minus_b=float(d.sum()),
                                   se=float(np.sqrt(len(d)*d.var(ddof=0))),n_days=len(d)))
    for filename, records in (("map_comparison",maps),("nuts_diagnostics",diagnostic),("sampling_efficiency",timings),
                              ("posterior_observation_comparison",fit),("within_eqweight_ic",ic),("paired_elpd",paired),
                              ("residual_acf_comparison",acf)):
        table(out/(filename+".csv"),records)
    write_json(out/"status.json",{name:gathered.get(name,{"status":"PENDING"}) for name in NAMES})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial",action="store_true")
    aggregate(ROOT/"results",parser.parse_args().allow_partial)

