"""Read-only diagnostics using frozen SCI2 inputs and official uniform L1 kernels."""
import argparse
import csv
from datetime import date, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, digamma

sys.dont_write_bytecode = True
COLORS = ("#0072B2","#D55E00","#009E73","#6A4C93")
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"savefig.dpi":300})


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


def table(out, name, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with (out/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,cols)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def days_together(dates):
    dates = list(dates)
    assert [str(date.fromisoformat(dates[0])+timedelta(days=i)) for i in range(len(dates))]==list(dates)


def save(out,fig,name):
    fig.savefig(out/f"{name}.png",dpi=300,bbox_inches="tight")
    fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
    plt.close(fig)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def frozen_inputs(root, historical, italy_raw, out):
    stage3=root/"Revision_Stage3_EqWeight/stage3_eqweight_hpc"
    source=json.loads((stage3/"data/sources.json").read_bytes())
    official={}
    inputs=[]
    for country in ("Italy","Malaysia"):
        c=stage3/f"config/vendor/{country}_M0.json"
        p=stage3/str(json.loads(c.read_bytes())["data"])
        inputs.extend([c,p])
        assert sha(p)==source[country]["derived_sha256"]
        official[country]={r["date"]:(int(r["I"]),int(r["R"])) for r in records(p)}
        days_together(official[country])
    assert sha(italy_raw)==source["Italy"]["original_sha256"]
    italian={r["data"][:10]:r for r in records(italy_raw)}
    mal_meta=json.loads((root/"data/source_checksums.json").read_bytes())
    assert mal_meta["moh_git_ref"] in source["Malaysia"]["source"]
    cases=historical/"cases_malaysia.csv"
    deaths=historical/"deaths_malaysia.csv"
    # Match the pinned data hashes recorded in the local source manifest.
    for p in (cases,deaths):
        assert sha(p) in json.dumps(mal_meta)
    case={r["date"]:r for r in records(cases) if r["date"]<=max(official["Malaysia"])}
    death={r["date"]:int(r["deaths_new"]) for r in records(deaths) if r["date"]<=max(official["Malaysia"])}
    days_together(case)
    mal={}
    removed=0
    for day,row in case.items():
        removed += (0 if day<"2020-03-17" else death[day])+int(row["cases_recovered"])
        mal[day]=int(row["cases_active"]),removed
    for d,(i,r) in official["Malaysia"].items():
        assert (i,r)==mal[d], d
    for d,(i,r) in official["Italy"].items():
        row=italian[d]
        assert (i,r)==(int(row["totale_positivi"]),int(row["dimessi_guariti"])+int(row["deceduti"]))
    rows=[dict(date=d,I_active=i,R_cumulative=r,cases_new=int(case[d]["cases_new"]),
               cases_recovered=int(case[d]["cases_recovered"]),reported_deaths=death.get(d,0),
               before_stage3=d<"2020-09-01") for d,(i,r) in mal.items()]
    table(out,"Malaysia_linked_IR",rows)
    return official,italian,case,death,mal,[italy_raw,cases,deaths,root/"data/source_checksums.json",stage3/"data/sources.json",*inputs]


def removal(out, official, italian, cases, deaths):
    summary,windows,qa=[],[],[]
    fig,axs=plt.subplots(2,1,figsize=(8,5.5),constrained_layout=True,sharey=True)
    for j,country in enumerate(("Italy","Malaysia")):
        dates=list(official[country])
        i,r=np.array(list(official[country].values())).T
        times=[date.fromisoformat(d) for d in dates]
        ref=.04 if country=="Italy" else 1/12
        local=[]
        for k in range(1,len(dates)):
            day=dates[k]
            if country=="Italy":
                raw,prev=italian[day],italian[dates[k-1]]
                recover=int(raw["dimessi_guariti"])-int(prev["dimessi_guariti"])
                death=int(raw["deceduti"])-int(prev["deceduti"])
                new=int(raw["nuovi_positivi"])
                total=int(raw["totale_casi"])-int(prev["totale_casi"])
                note=" | ".join(raw[f] for f in ("note","note_test","note_casi") if raw.get(f))
            else:
                recover=int(cases[day]["cases_recovered"])
                death=deaths[day]
                new=int(cases[day]["cases_new"])
                total=int(i[k]+r[k]-i[k-1]-r[k-1])
                note=""
            local.append(dict(country=country,date=day,active=int(i[k]),delta_R=int(r[k]-r[k-1]),
                      delta_recovered=recover,delta_deaths=death,reported_new=new,
                      balance_gap=int(total-new),source_note=note))
        qa.extend(local)
        for k in range(len(dates)-7):
            int_i=float(np.trapz(i[k:k+8],dx=1))
            delta_r=int(r[k+7]-r[k])
            rate=delta_r/int_i if int_i>0 else np.nan
            windows.append(dict(country=country,start=dates[k],end=dates[k+7],integrated_I=int_i,
                mean_I=int_i/7,low_mean_I_under_500=int_i/7<500,delta_R=delta_r,
                negative_R_days=sum(x["delta_R"]<0 for x in local[k:k+7]),
                balance_flag_days=sum(x["balance_gap"]!=0 for x in local[k:k+7]),
                source_note_days=sum(bool(x["source_note"]) for x in local[k:k+7]),
                effective_gamma=rate,fixed_gamma=ref,bias=rate-ref,relative_bias=rate/ref-1))
        subset=[w for w in windows if w["country"]==country]
        v=np.array([w["effective_gamma"] for w in subset])
        x=v[np.isfinite(v)]
        low=np.array([w["low_mean_I_under_500"] for w in subset])
        q1,med,q3=np.quantile(x,[.25,.5,.75])
        summary.append(dict(country=country,n_windows=len(v),valid=len(x),fixed_gamma=ref,
              mean=float(x.mean()),median=float(med),sd=float(x.std(ddof=1)),q1=float(q1),q3=float(q3),
              min=float(x.min()),max=float(x.max()),min_end=subset[int(np.nanargmin(v))]["end"],
              max_end=subset[int(np.nanargmax(v))]["end"],weighted_gamma=float(sum(w["delta_R"] for w in subset)/sum(w["integrated_I"] for w in subset)),
              mean_bias=float(x.mean()-ref),median_bias=float(med-ref),
              relative_mean_bias=float(x.mean()/ref-1),relative_median_bias=float(med/ref-1),
              mean_abs_deviation=float(np.mean(np.abs(x-ref))),above_fixed=int((x>ref).sum()),
              low_windows=int(low.sum()),low_min=float(np.nanmin(v[low])) if low.any() else None,
              low_max=float(np.nanmax(v[low])) if low.any() else None,
              negative_remove_days=sum(z["delta_R"]<0 for z in local),
              negative_recovered_days=sum(z["delta_recovered"]<0 for z in local),
              negative_death_days=sum(z["delta_deaths"]<0 for z in local),
              balance_flag_days=sum(z["balance_gap"]!=0 for z in local),
              worst_balance_gap=max(abs(z["balance_gap"]) for z in local),
              source_note_days=sum(bool(z["source_note"]) for z in local),
              min_window_mean_I=float(min(w["mean_I"] for w in subset))))
        ax=axs[j]
        ax.plot(times[7:],v,color=COLORS[j],label="7-day empirical rate")
        ax.axhline(ref,ls="--",c="#333333",label="Fixed reference")
        ax.scatter(np.array(times[7:])[low],v[low],label="Mean active count < 500",
                   facecolors="white",edgecolors=COLORS[j],s=18,zorder=3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set(title=f"({chr(97+j)}) {country}",ylabel="Effective removal rate (day⁻¹)")
        ax.grid(alpha=.16)
        ax.legend(frameon=False,fontsize=8)
    axs[-1].set_xlabel("Window end date")
    table(out,"gamma_eff_windows",windows)
    table(out,"gamma_eff_summary",summary)
    table(out,"reporting_checks_daily",qa)
    save(out,fig,"Fig1_effective_removal_rate")
    return summary


def l1_increment_weights(solver,orders,count,h):
    a=np.atleast_1d(np.asarray(orders,dtype=float))
    return solver.l1_kernel(a,count)*np.exp(-a*np.log(h)-gammaln(2-a))[:,None]


def sensitivity(out,root,solver):
    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    s2=root/"Stage2_Cross_Identification"
    d2=s2/"data/evaluation/D2.npz"
    assert sha(d2)==json.loads((s2/"data/frozen_manifest.json").read_bytes())["files"]["evaluation/D2.npz"]
    cfg=json.loads((s2/"results_official_formal_v3/formal_experiment_config.json").read_bytes())["original_config"]
    caputo=module("formal_s2_l1",s2/"src/caputo.py")
    archive=np.load(d2,allow_pickle=False)
    t,u,atruth=archive["time"],archive["state"],archive["alpha"]
    h_origin=float(archive["step"])
    np.testing.assert_allclose(atruth,.8-.12*np.tanh((t-60)/20),atol=0,rtol=0)
    gamma=cfg["gamma"]
    a_grid=np.linspace(*cfg["alpha_bounds"],2001)
    probes=(15,60,105)
    steps=(1.,.5,.25,h_origin)
    summaries,curves=[],[]
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.3),constrained_layout=True)
    for it,day in enumerate(probes):
        idx=round(day/h_origin)
        a0=atruth[idx]
        target=gamma*u[idx,2]
        for h in steps:
            ratio=round(h/h_origin)
            sampled=u[:idx+1:ratio,3]
            inc=np.diff(sampled)[::-1].copy()
            n=len(inc)
            if not n or n*h!=day:
                raise ValueError("Misaligned probe")
            def evaluate(orders):
                return l1_increment_weights(solver,orders,n,h)@inc-target
            def slope(a):
                # Differentiate interval weights analytically, including Γ and h.
                b=solver.l1_kernel(np.array([a]),n)[0]
                j=np.arange(1,n,dtype=float)
                power=1-a
                log_ratio=np.log1p(1/j)
                derivative=np.r_[0.,-np.exp(power*np.log(j))*(np.log(j)*np.expm1(power*log_ratio)+
                                                              log_ratio*np.exp(power*log_ratio))]
                return float(np.exp(-a*np.log(h)-gammaln(2-a)) *
                             ((derivative+b*(digamma(2-a)-np.log(h)))@inc))
            q=np.concatenate([evaluate(p) for p in np.array_split(a_grid,32)])
            fn=lambda a: float(evaluate(a)[0])
            d=slope(a0)
            diff=(fn(a0+1e-5)-fn(a0-1e-5))/(2e-5)
            np.testing.assert_allclose(d,diff,atol=5e-10,rtol=2e-5)
            delta=np.diff(q)/np.diff(a_grid)
            turning=np.flatnonzero(delta[:-1]*delta[1:]<0)
            pivots=[float(a_grid[0]),*[brentq(slope,a_grid[k],a_grid[k+2]) for k in turning],float(a_grid[-1])]
            signs=[fn(a) for a in pivots]
            roots=sorted({round(float(brentq(fn,a,b,xtol=1e-13)),12)
                          for a,b,x,y in zip(pivots,pivots[1:],signs,signs[1:]) if x*y<0}
                         | {round(a,12) for a,x in zip(pivots,signs) if abs(x)<1e-14})
            q0=fn(a0)
            parity=None
            if h==.25:
                torch_op=caputo.CaputoL1(n,h)
                parity=max(abs(float(torch_op(torch.from_numpy(sampled[:,None].copy()),
                                torch.tensor(a,dtype=torch.float64))[-1,0])-target-fn(a))
                           for a in (float(a_grid[0]),a0,.95,float(a_grid[-1])))
                assert parity < 1e-13
            summaries.append(dict(day=day,step=h,alpha_true=a0,I=u[idx,2],gamma_I=target,q_true=q0,
                 q_true_over_gamma_I=q0/target,slope_true=d,fd_slope=diff,
                 slope_scaled_by_gamma_I=d/target,alpha_linear_shift=-q0/d,num_roots=len(roots),
                 roots="|".join(f"{a:.12f}" for a in roots),turning_points="|".join(f"{a:.12f}" for a in pivots[1:-1]),
                 low_slope_fraction_grid=float(np.mean(np.abs(delta)/target<.1)),
                 closest_root_shift=min((a-a0 for a in roots),key=abs) if roots else None,
                 parity_stage2_max=parity))
            curves.extend(dict(day=day,step=h,alpha=a,residual=y,normalized_residual=y/target) for a,y in zip(a_grid,q))
            if h in (.25,.01):
                axes[it].plot(a_grid,q/target,label=f"h = {h:g} d",color=COLORS[0 if h==.01 else 1],
                              ls="-" if h==.01 else "--")
        ax=axes[it]
        ax.axhline(0,c="#444444",lw=.8)
        ax.axvline(a0,color="#555555",ls=":",label="True order")
        ax.set(title=f"({chr(97+it)}) Day {day}",xlabel="Candidate order")
        ax.grid(alpha=.16)
    axes[0].set_ylabel("Removal residual / (gamma I)")
    axes[0].legend(frameon=False,fontsize=8)
    table(out,"D2_alpha_sensitivity_summary",summaries)
    table(out,"D2_alpha_scan",curves)
    save(out,fig,"Fig2_D2_removal_sensitivity")
    return summaries


def kernel(out,solver):
    rows=[]
    h=.25
    horizon=120
    orders=(.6,.85,.95,.99)
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.5),constrained_layout=True)
    lag=np.geomspace(.04,30,300)
    for k,a in enumerate(orders):
        w=l1_increment_weights(solver,a,round(horizon/h),h)[0]
        integrated=w*h
        by_day=integrated.reshape(-1,4).sum(axis=1)
        np.testing.assert_allclose(integrated.sum(),horizon**(1-a)*np.exp(-gammaln(2-a)),rtol=1e-13)
        continuous=lambda x: np.exp(-a*np.log(x)-gammaln(1-a))
        for j,x in enumerate(integrated):
            rows.append(dict(alpha=a,interval_days=h,lag_start=j*h,lag_end=(j+1)*h,
                kernel_at_left=continuous(j*h) if j else None,integral=x,increment_weight=w[j],
                relative_to_most_recent=x/integrated[0],normalized_share_120_days=x/integrated.sum()))
        for j,x in enumerate(by_day):
            rows.append(dict(alpha=a,interval_days=1.,lag_start=j,lag_end=j+1,
                kernel_at_left=continuous(j) if j else None,integral=x,
                increment_weight=l1_increment_weights(solver,a,horizon,1.)[0,j],
                relative_to_most_recent=x/by_day[0],normalized_share_120_days=x/by_day.sum()))
        axes[0].loglog(lag,continuous(lag),label=f"alpha = {a:g}",c=COLORS[k])
        axes[0].scatter([1,7,14],continuous(np.array([1,7,14])),color=COLORS[k],s=12)
        axes[1].semilogy(np.arange(0,31),by_day[:31]/by_day.sum(),color=COLORS[k],label=f"alpha = {a:g}")
        axes[1].scatter([1,7,14],by_day[[1,7,14]]/by_day.sum(),color=COLORS[k],s=12)
    axes[0].set(title="(a) Continuous Caputo kernel",xlabel="Lag (days)",ylabel="Kernel value")
    axes[1].set(title="(b) Normalized L1 interval mass",xlabel="Lower bound of lag interval (days)",
                ylabel="Fraction of kernel mass over 120 days")
    axes[0].legend(frameon=False,fontsize=8)
    for ax in axes:
        for x in (1,7,14):
            ax.axvline(x,color="#bbbbbb",ls=":",lw=.8)
        ax.grid(alpha=.14)
    table(out,"caputo_kernel_and_l1_weights",rows)
    key=[r for r in rows if r["interval_days"]==1 and r["lag_start"] in (0,1,7,14)]
    table(out,"caputo_key_lags",key)
    save(out,fig,"Fig3_Caputo_memory_weights")
    return key


def prehistory(out, solver, mal, map_file):
    alpha_map=records(map_file)
    map_t=np.array([float(r["t_day"]) for r in alpha_map])
    map_a=np.array([float(r["alpha"]) for r in alpha_map])
    assert map_t[0]==0 and map_t[-1]==175 and np.all(np.diff(map_t)>0)
    start="2020-09-01"
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(9,5.6),constrained_layout=True,sharex=True)
    for label,origin in (("July_August","2020-07-01"),("all_available",min(mal))):
        dates=[d for d in mal if d>=origin]
        k0=dates.index(start)
        X=np.array([mal[d] for d in dates])
        for model,profile in (("constant_0.8",None),("constant_0.95",None),("Stage3_V1_MAP_M2",map_a)):
            for k in range(k0+1,len(dates)):
                day=k-k0
                a=float(np.interp(day,map_t,map_a)) if profile is not None else float(model.removeprefix("constant_"))
                weights=l1_increment_weights(solver,a,k,1.)[0]
                increments=np.diff(X[:k+1],axis=0)[::-1]
                full=weights@increments
                within=weights[:day]@increments[:day]
                tail=weights[day:]@increments[day:]
                np.testing.assert_allclose(full,within+tail,atol=4e-12,rtol=3e-13)
                for j,c in enumerate("IR"):
                    flag=abs(full[j])<1
                    rows.append(dict(history=label,origin=origin,date=dates[k],day=day,model=model,alpha=a,channel=c,
                      full=full[j],truncated=within[j],tail=tail[j],abs_tail=abs(tail[j]),
                      near_zero_full=flag,near_zero_threshold=1.,
                      signed_relative_tail=tail[j]/full[j] if not flag else None,
                      abs_relative_tail=abs(tail[j]/full[j]) if not flag else None,
                      sign_changed_vs_truncated=bool(np.sign(full[j])!=np.sign(within[j]))))
    points=[r for r in rows if r["day"] in (1,7,14,30,60,90,175)]
    summaries=[]
    for hist in ("July_August","all_available"):
        for k,name in enumerate(("constant_0.8","constant_0.95","Stage3_V1_MAP_M2")):
            for j,c in enumerate("IR"):
                group=[r for r in rows if r["history"]==hist and r["model"]==name and r["channel"]==c]
                if hist=="July_August" or name=="Stage3_V1_MAP_M2":
                    days=[r["day"] for r in group]
                    style = "-" if hist=="July_August" else "--"
                    legend = (("alpha = 0.8","alpha = 0.95","M2 MAP (July onward)")[k]
                              if hist=="July_August" else "M2 MAP (January onward)")
                    axes[j,0].semilogy(days,[r["abs_tail"] if r["abs_tail"] else np.nan for r in group],
                                       label=legend,color=COLORS[k],ls=style)
                    axes[j,1].semilogy(days,[r["abs_relative_tail"] if r["abs_relative_tail"] else np.nan for r in group],
                                       color=COLORS[k],ls=style)
                for lower,upper in ((1,7),(8,30),(31,60),(61,175),(1,175)):
                    g=[r for r in group if lower<=r["day"]<=upper]
                    rel=[r["abs_relative_tail"] for r in g if r["abs_relative_tail"] is not None]
                    summaries.append(dict(history=hist,model=name,channel=c,start_day=lower,end_day=upper,
                        n=len(g),near_zero=sum(r["near_zero_full"] for r in g),sign_changes=sum(r["sign_changed_vs_truncated"] for r in g),
                        median_abs_tail=float(np.median([r["abs_tail"] for r in g])),
                        max_abs_tail=max(r["abs_tail"] for r in g),median_relative=float(np.median(rel)) if rel else None,
                        max_relative=max(rel) if rel else None))
    for j,c in enumerate("IR"):
        axes[j,0].set_ylabel(f"{c} absolute history term (people)")
        axes[j,1].set_ylabel(f"{c}  |history term| / |full derivative|")
    axes[0,0].legend(frameon=False,fontsize=8)
    axes[0,0].set_title("(a) Absolute contribution")
    axes[0,1].set_title("(b) Relative contribution")
    for ax in axes.flat:
        ax.grid(alpha=.17)
    for ax in axes[-1]:
        ax.set_xlabel("Days since 1 September 2020")
    table(out,"Malaysia_prehistory_daily",rows)
    table(out,"Malaysia_prehistory_key_days",points)
    table(out,"Malaysia_prehistory_summary",summaries)
    save(out,fig,"Fig4_Malaysia_prehistory")
    return summaries


def main():
    default_mal_map = Path(__file__).resolve().parent / "inputs/malaysia_m2_prewindow_map_trajectory.csv"
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","out","historical","italy-raw"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--malaysia-map",type=Path,default=default_mal_map,
                   help="Archived Malaysia M2 MAP order trajectory for pre-window truncation check")
    a=p.parse_args()
    root,out=a.root.resolve(),a.out.resolve()
    protected = {
        "Stage1_Synthetic_BPINN_V5", "Stage2_Cross_Identification",
        "Revision_Stage3_EqWeight", "Revision_Stage4_EqWeight",
        "Stage5_Rolling_Probabilistic_Forecasting", "Supporting_Analysis",
        "Revision_Forecast_Evaluation", "Revision_Grid_Refinement",
        "Revision_L1_Verification", "Revision_Noise_Robustness",
        "Revision_Observation_Identifiability", "Revision_Prior_Posterior_Alpha",
        "data", "docs", "scripts", "tests",
    }
    allowed=root/"Revision_Dynamics_Diagnostics"
    if out==root or out==allowed or out==(allowed/"inputs") or (
        root in out.parents and out.relative_to(root).parts[0] in protected
    ):
        raise ValueError("Use a dedicated output directory such as runs/dynamics or outside the package root")
    out.mkdir(parents=True,exist_ok=True)
    solver_path=root/"Stage5_Rolling_Probabilistic_Forecasting/official_code_and_config/src/solver.py"
    solver=module("official_eqweight_solver",solver_path)
    official,italian,cases,deaths,mal,paths=frozen_inputs(root,a.historical,a.italy_raw,out)
    rate=removal(out,official,italian,cases,deaths)
    q=sensitivity(out,root,solver)
    mem=kernel(out,solver)
    tail=prehistory(out,solver,mal,a.malaysia_map)
    paths += [solver_path,a.malaysia_map,root/"Stage2_Cross_Identification/src/caputo.py",
        root/"Stage2_Cross_Identification/data/evaluation/D2.npz",
        root/"Stage2_Cross_Identification/data/frozen_manifest.json",
        root/"Stage2_Cross_Identification/results_official_formal_v3/formal_experiment_config.json"]
    (out/"run_metadata.json").write_text(json.dumps(dict(files={str(p.resolve()):sha(p) for p in paths},
                   python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__,
                   scipy=__import__("scipy").__version__,torch=__import__("torch").__version__,
                   malaysia_overlap_rows=len(official["Malaysia"]),history_origin=min(mal)),
                   indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("completed diagnostics",out, len(rate),len(q),len(mem),len(tail),flush=True)


if __name__=="__main__":
    main()

