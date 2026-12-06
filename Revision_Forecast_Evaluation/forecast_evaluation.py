"""Re-score archived Stage 5 EqWeight joint draws and frozen baselines."""
import argparse
import csv
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COUNTRIES=("Italy","Malaysia")
MODELS=("M0","M1","M2")
BASELINES=("Persistence","ETS","MLP")
ORIGINS=tuple(f"O{i}" for i in range(1,6))
METRICS=("RMSE","MAE","CRPS","WIS","PICP95","MPIW95")
COLORS=("#0072B2","#D55E00","#009E73","#777777")
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save_table(out,name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows(rows)


def score_module(path):
    spec=importlib.util.spec_from_file_location("stage5_metrics",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def grouped(rows, keys):
    result=defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def summarise(rows, axes):
    return [dict(zip(axes,k), n_origins=len(v), origins="|".join(sorted(r["origin"] for r in v)),
                 scored_days=sum(r["horizon"] for r in v), min_draws=min(r["draws"] for r in v),
                 max_draws=max(r["draws"] for r in v),
                 **{q:float(np.mean([r[q] for r in v])) for q in METRICS},
                 **({"negative_draw_fraction": float(np.mean([r["negative_draw_fraction"] for r in v]))}
                    if "negative_draw_fraction" in v[0] else {}))
            for k,v in grouped(rows,axes).items()]


def equal(value, former):
    np.testing.assert_allclose(value,float(former),rtol=2e-10,atol=2e-8)


def historical_increment_ensemble(prefix,h):
    increments=np.diff(prefix)
    center=float(increments[-7:].mean())
    n=len(increments)
    # Select up to 28 most recent complete hindcast trajectories known at the cutoff.
    valid=np.arange(max(7,n-h-27),n-h+1)
    residual=np.stack([increments[k:k+h]-increments[k-7:k].mean() for k in valid])
    return center,center+residual,len(valid)


def coverage_rows(key,y,draws,metric):
    med=np.median(draws,axis=0)
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    alphas=1-np.array(metric.LEVELS)
    ql,qh=np.quantile(draws,alphas/2,axis=0),np.quantile(draws,1-alphas/2,axis=0)
    scale=len(alphas)+.5
    for j,actual in enumerate(y):
        yield dict(**key,lead=j+1,actual=float(actual),mean=float(draws[:,j].mean()),median=float(med[j]),
                   lower=float(lo[j]),upper=float(hi[j]),below=int(actual<lo[j]),above=int(actual>hi[j]),
                   inside=int(lo[j]<=actual<=hi[j]),width=float(hi[j]-lo[j]),
                   median_bias=float(med[j]-actual),WIS_center=float(.5*abs(med[j]-actual)/scale),
                   WIS_width=float(((alphas/2)*(qh[:,j]-ql[:,j])).sum()/scale),
                   WIS_overprediction=float(np.maximum(ql[:,j]-actual,0).sum()/scale),
                   WIS_underprediction=float(np.maximum(actual-qh[:,j],0).sum()/scale))


def archive_scores(root,raw,summary):
    code=root/"Stage5_Rolling_Probabilistic_Forecasting/official_code_and_config"
    config=json.loads((code/"config/stage5_config.json").read_bytes())
    metric=score_module(code/"src/metrics.py")
    official_rows={(r["country"],r["origin"],r["model"],int(r["horizon"]),r["target"]):r
                   for r in table(summary/"rolling_forecast_metrics_by_cutoff.csv") if r["rule"]=="selected"}
    original,inc,coverage,availability,paths=[],[],[],[],{}
    for country in COUNTRIES:
        obs=table(code/f"data/{country.lower()}_IR_{98 if country=='Italy' else 176}days.csv")
        counts=np.array([[int(r["I"]),int(r["R"])] for r in obs])
        for origin,cutoff in zip(ORIGINS,config["countries"][country]["cutoffs"]):
            dates=[r["date"] for r in obs[cutoff+1:cutoff+15]]
            all_y=counts[cutoff+1:cutoff+15]; last_R=counts[cutoff,1]
            observed_inc=np.diff(np.r_[last_R,all_y[:,1]])
            for h in (7,14):
                center,ensemble,n=historical_increment_ensemble(counts[:cutoff+1,1],h)
                inc.append(dict(country=country,origin=origin,cutoff=cutoff,model="Recent7",
                                horizon=h,draws=n,baseline_point=center,target="dR",
                                negative_draw_fraction=float((ensemble<0).mean()),
                                **metric.score(np.full(h,center),observed_inc[:h],ensemble)))
            for model in MODELS:
                f=raw/country/model/origin/"forecast.npz"
                companion=summary.parent/"formal"/country/model/origin/"forecast.npz"
                expected=next(iter(official_rows[(country,origin,model,7,c)]["selected_rule"] for c in "IR"))
                if companion.exists(): f=companion
                paths[str(f.resolve())]=hashlib.sha256(f.read_bytes()).hexdigest()
                with np.load(f,allow_pickle=False) as a:
                    assert str(a["selected"])==expected
                    daily=a["predictive_selected"]
                    np.testing.assert_array_equal(daily,a[f"predictive_{expected}"])
                    np.testing.assert_array_equal(a["actual"],all_y)
                    np.testing.assert_array_equal(a["dates"],dates)
                    assert daily.shape==((12800 if (country,model,origin) in (("Malaysia","M1","O1"),("Malaysia","M2","O2")) else 8000),14,2)
                    # Latent states differ in both units and support. Only observation draws are scored.
                    latent=a["latent_selected"]
                    assert latent.shape==(len(daily),56,4)
                dR=np.diff(daily[:,:,1],axis=1,prepend=np.full((len(daily),1),last_R))
                for h in (7,14):
                    sample=dR[:,:h]
                    inc.append(dict(country=country,origin=origin,cutoff=cutoff,model=model,
                                    horizon=h,draws=len(sample),target="dR",
                                    negative_draw_fraction=float((sample<0).mean()),
                                    **metric.score(sample.mean(axis=0),observed_inc[:h],sample)))
                    for j,target in enumerate("IR"):
                        key=dict(country=country,origin=origin,cutoff=cutoff,model=model,horizon=h,
                                 target=target,draws=len(daily))
                        sample=daily[:,:h,j]; y=all_y[:h,j]
                        row=metric.score(sample.mean(axis=0),y,sample)
                        reference=official_rows[country,origin,model,h,target]
                        assert reference["diagnostic_status"]=="PASS"
                        for m in METRICS: equal(row[m],reference[m])
                        original.append(dict(**key,**row))
                        coverage+=list(coverage_rows(key,y,sample,metric))
            path=summary/"baselines"/country/origin/"baseline.npz"
            paths[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path,allow_pickle=False) as a:
                for model in BASELINES:
                    for h in (7,14):
                        residuals=int(a[f"{model}_{h}_origins"])
                        token=f"{model}_{h}_samples"
                        exists=token in a
                        assert exists==(residuals>=8)
                        for j,target in enumerate("IR"):
                            key=dict(country=country,origin=origin,cutoff=cutoff,model=model,horizon=h,
                                     target=target,draws=residuals if exists else 0)
                            availability.append(dict(**key,available=exists,residual_origins=residuals,
                                                     reason="" if exists else "Fewer than 8 eligible residual origins"))
                            if not exists: continue
                            y=all_y[:h,j]; sample=a[token][...,j]
                            row=metric.score(a[f"{model}_point"][:h,j],y,sample)
                            for m in METRICS: equal(row[m],official_rows[country,origin,model,h,target][m])
                            original.append(dict(**key,**row))
                            coverage+=list(coverage_rows(key,y,sample,metric))
    return original,inc,coverage,availability,paths


def paired_and_leave(original):
    paired,leave,overview=[],[],[]
    dynamical=[r for r in original if r["model"] in MODELS]
    group=("country","target","horizon")
    for (country,target,h),rows in grouped(dynamical,group).items():
        val={(r["model"],r["origin"]):r for r in rows}
        key=dict(country=country,target=target,horizon=h)
        for other in ("M0","M1"):
            a=np.array([val["M2",o]["WIS"] for o in ORIGINS])
            b=np.array([val[other,o]["WIS"] for o in ORIGINS])
            d=a-b
            for o,x,y,delta in zip(ORIGINS,a,b,d):
                paired.append(dict(**key,origin=o,comparison=other,WIS_M2=x,WIS_comparator=y,
                                   difference=delta,relative_improvement=1-x/y,win=x<y))
            overview.append(dict(**key,comparison=other,wins=int((d<0).sum()),win_fraction=float((d<0).mean()),
                                 ties=int((d==0).sum()),macro_M2=a.mean(),macro_comparator=b.mean(),
                                 macro_improvement=1-a.mean()/b.mean()))
        for dropped in ORIGINS:
            keep=[o for o in ORIGINS if o!=dropped]
            scores={m:{metric:float(np.mean([val[m,o][metric] for o in keep])) for metric in METRICS} for m in MODELS}
            for m in MODELS:
                leave.append(dict(**key,dropped=dropped,origins="|".join(keep),model=m,**scores[m],
                                  rank_WIS=1+sum(scores[k]["WIS"]<scores[m]["WIS"] for k in MODELS),
                                  M2_vs_M1_WIS_improvement=1-scores["M2"]["WIS"]/scores["M1"]["WIS"]))
    return paired,overview,leave


def fair(original):
    ans=[]
    for (c,t,h),rows in grouped(original,("country","target","horizon")).items():
        for label,models in (("six",(*MODELS,*BASELINES)),("five",(*MODELS,*BASELINES[:2]))):
            shared=set.intersection(*[{r["origin"] for r in rows if r["model"]==m} for m in models])
            pool=[r for r in rows if r["model"] in models and r["origin"] in shared]
            results=summarise(pool,("model",))
            for r in results:
                ans.append(dict(country=c,target=t,horizon=h,scope=label,**r,
                                rank_WIS=1+sum(x["WIS"]<r["WIS"] for x in results)))
    return ans


def summarise_coverage(daily,keys):
    return [dict(zip(keys,k),n=len(v), **{q:int(sum(r[q] for r in v)) for q in ("below","inside","above")},
                  **{q+"_fraction":float(np.mean([r[q] for r in v])) for q in ("below","inside","above")},
                  **{q:float(np.mean([r[q] for r in v])) for q in
                     ("width","median_bias","WIS_center","WIS_width","WIS_overprediction","WIS_underprediction")})
            for k,v in grouped(daily,keys).items()]


def plots(out,inc,paired,cov):
    def save(fig,name):
        for ext in ("png","pdf"): fig.savefig(out/f"{name}.{ext}",dpi=300,bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.1),constrained_layout=True)
    for ax,c in zip(axes,COUNTRIES):
        for i,m in enumerate((*MODELS,"Recent7")):
            x=[next(r["WIS"] for r in inc if r["country"]==c and r["model"]==m and r["horizon"]==h) for h in (7,14)]
            ax.bar(np.arange(2)+(i-1.5)*.19,x,width=.18,color=COLORS[i],label=m)
        ax.set(xticks=[0,1],xticklabels=["7 days","14 days"],title=c,ylabel="Daily-removal WIS (people)")
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    save(fig,"Fig1_incremental_removal")
    fig,axes=plt.subplots(2,4,figsize=(12,5),constrained_layout=True)
    for i,c in enumerate(COUNTRIES):
        for j,(target,h) in enumerate((t,h) for t in "IR" for h in (7,14)):
            ax=axes[i,j]
            for k,m in enumerate(("M1","M0")):
                rs=[r for r in paired if (r["country"],r["target"],r["horizon"],r["comparison"])==(c,target,h,m)]
                ax.plot(ORIGINS,[r["difference"] for r in rs],"o-",color=COLORS[k],label="M2 − "+m)
            ax.axhline(0,ls="--",color="#777777",lw=.8)
            ax.set(title=f"{c} {target} {h}d",ylabel="WIS difference" if j==0 else "")
    axes[0,0].legend(frameon=False,fontsize=7)
    save(fig,"Fig2_paired_WIS")
    fig,axes=plt.subplots(1,2,figsize=(10.2,5.5),constrained_layout=True)
    for ax,c in zip(axes,COUNTRIES):
        rs=[r for r in cov if r["country"]==c and r["model"] in MODELS]
        rs.sort(key=lambda r:(r["target"],r["horizon"],r["model"]))
        loc=np.arange(len(rs))
        left=np.zeros(len(rs))
        for label,col in (("below",COLORS[1]),("inside","#a0bab1"),("above",COLORS[0])):
            x=np.array([r[label+"_fraction"] for r in rs])
            ax.barh(loc,x,left=left,color=col,label=label.capitalize())
            left+=x
        ax.set(yticks=loc,yticklabels=[f'{r["target"]} {r["horizon"]}d {r["model"]}' for r in rs],
               xlim=(0,1),title=c,xlabel="Fraction of scored observations")
        ax.invert_yaxis()
    axes[0].legend(frameon=False,ncol=3,fontsize=8,loc="lower right")
    save(fig,"Fig3_coverage_decomposition")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","raw","summary","out"): p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    original,inc,daily,availability,paths=archive_scores(a.root,a.raw,a.summary)
    dims=("country","target","horizon","model")
    inc_macro=summarise(inc,dims)
    paired,comparison,leave=paired_and_leave(original)
    cov=summarise_coverage(daily,dims)
    for name,result in (("delta_R_by_cutoff",inc),("delta_R_macro",inc_macro),("WIS_paired_by_cutoff",paired),
                        ("WIS_paired_summary",comparison),("leave_one_cutoff_out",leave),
                        ("coverage_pointwise",daily),("coverage_summary",cov),
                        ("coverage_by_cutoff",summarise_coverage(daily,(*dims,"origin"))),
                        ("coverage_by_lead",summarise_coverage(daily,(*dims,"lead"))),
                        ("fair_model_comparison",fair(original)),("baseline_availability",availability),
                        ("historical_scores_reproduced",original)):
        save_table(a.out,name,result)
    plots(a.out,inc_macro,paired,cov)
    (a.out/"input_sha256.json").write_text(json.dumps(paths,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"Validated {len(original)} archived score rows",flush=True)


if __name__=="__main__":
    main()

