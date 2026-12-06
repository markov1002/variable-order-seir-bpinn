"""Summaries within condition, followed by comparisons between conditions."""
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from spline_frac_seir_bpinn_v5 import ROOT, lock_file, plan_for, read_json, v4
from v5_analysis import SEGMENTS, arrays, csv_write, rms, subgrid, summarize


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def descriptive_comparison(left, right, tag, out):
    a, b = (arrays(path / "posterior_summary.npz") for path in (left, right))
    da, db = [{(r["group"],float(r["time"])): float(r["mcse_mean"]) if r["mcse_mean"] else None
               for r in csv_rows(folder/"function_rhat_ess.csv") if r["group"] in ("alpha","beta")} for folder in (left,right)]
    t = a["time"]
    np.testing.assert_array_equal(t,b["time"])
    curves, sections = [], []
    for k in ("alpha","beta"):
        np.testing.assert_allclose(a[f"{k}_truth"],b[f"{k}_truth"],rtol=0,atol=1e-15)
        delta = b[f"{k}_mean"]-a[f"{k}_mean"]
        for j, day in enumerate(t):
            al, ah, bl, bh = [float(x[f"{k}_{q}"][j]) for x,q in ((a,"lo"),(a,"hi"),(b,"lo"),(b,"hi"))]
            wa, wb = ah-al,bh-bl
            intersection = max(0., min(ah,bh)-max(al,bl))
            union = max(ah,bh)-min(al,bl)
            p_sd = math.hypot(a[f"{k}_sd"][j],b[f"{k}_sd"][j])/math.sqrt(2)
            mca,mcb = da[k,day],db[k,day]
            mc_ind = math.hypot(mca,mcb) if mca is not None and mcb is not None else None
            mc_upper = (mca+mcb) if mca is not None and mcb is not None else None
            d = float(delta[j])
            curves.append(dict(parameter=k,time=day,left_mean=a[f"{k}_mean"][j],right_mean=b[f"{k}_mean"][j],
                              mean_diff=d,left_sd=a[f"{k}_sd"][j],right_sd=b[f"{k}_sd"][j],
                              abs_mean_diff_over_pooled_sd=abs(d)/p_sd if p_sd else None,
                              left_lo=al,left_hi=ah,right_lo=bl,right_hi=bh,left_width=wa,right_width=wb,
                              width_relative_diff=(wb-wa)/wa if wa else None,
                              overlap_iou=intersection/union if union else None,
                              overlap_smaller=intersection/min(wa,wb) if min(wa,wb)>0 else None,
                              left_mcse=mca,right_mcse=mcb,mcse_independent_reference=mc_ind,mcse_sum_reference=mc_upper,
                              abs_diff_over_independent_mcse=abs(d)/mc_ind if mc_ind else None,
                              abs_diff_over_mcse_sum=abs(d)/mc_upper if mc_upper else None))
        subset = [r for r in curves if r["parameter"]==k]
        for start,end in ((0,120),*SEGMENTS):
            rows = [r for r,eligible in zip(subset,subgrid(t,start,end)) if eligible]
            mean = lambda key: float(np.mean([r[key] for r in rows if r[key] is not None])) if any(r[key] is not None for r in rows) else None
            w_left,w_right = mean("left_width"),mean("right_width")
            mc = [r["abs_diff_over_mcse_sum"] for r in rows if r["abs_diff_over_mcse_sum"] is not None]
            sections.append(dict(parameter=k,start=start,end=end,n=len(rows),mean_curve_rmse=rms([r["mean_diff"] for r in rows]),
                                 mean_signed_diff=mean("mean_diff"),max_abs_diff=max(abs(r["mean_diff"]) for r in rows),
                                 mean_abs_diff_over_pooled_sd=mean("abs_mean_diff_over_pooled_sd"),
                                 mean_overlap_iou=mean("overlap_iou"),mean_overlap_fraction_smaller=mean("overlap_smaller"),
                                 left_mean_width=w_left,right_mean_width=w_right,
                                 width_relative_diff=(w_right-w_left)/w_left if w_left else None,
                                 mcse_reference_valid=len(mc),mean_abs_diff_over_mcse_sum=mean("abs_diff_over_mcse_sum"),
                                 fraction_abs_diff_gt_2_mcse_sum=float(np.mean(np.asarray(mc)>2)) if mc else None))
    csv_write(out/"figure_data"/f"{tag}_pointwise.csv",curves)
    csv_write(out/f"{tag}_segments.csv",sections)
    return a,b,curves,sections


def current_values(summary):
    formal = [r for r in summary["sampler"] if r["stage"]=="sampling"]
    result = {"dimensions":161, "chains":len(formal),"warmup_each":summary["warmup_each"],
              "samples_each":formal[0]["draws"],"formal_divergences":sum(x["divergences"] for x in formal),
              "formal_calls_mean":float(np.mean([x["mean_potential_calls"] for x in formal])),
              "budget_exhausted_fraction":float(np.mean([x["budget_exhausted_fraction"] for x in formal])),
              "step_min":min(x["final_step_size"] for x in formal),"step_max":max(x["final_step_size"] for x in formal),
              "formal_calls":summary["formal_calls"],"all_calls":summary["total_calls"],"wall":summary["wall_seconds"]}
    for k in ("alpha","beta"):
        d,m = summary["diagnostics"][k], summary["terms"][k]
        for key in ("rmse","coverage","width"):
            result[f"{k}_{key}"] = m[key]
        for key in ("rhat_worst","bulk_worst","tail_worst"):
            result[f"{k}_{key}"] = d[key]
        for name,divisor,scale in (("ess_per_second",result["wall"],1),("ess_per_1000_calls",result["all_calls"],1000),
                                  ("ess_per_1000_formal_calls",result["formal_calls"],1000)):
            result[f"{k}_{name}"] = d["bulk_worst"]*scale/divisor if d["bulk_worst"] is not None else None
        movement = summary.get("formal_successive_curve_rmse_median",{})
        result[f"{k}_successive_rmse_median"] = movement.get(k)
    return result


def sensitivity_values(summary):
    result=current_values(summary)
    for key in ("alpha","beta"):
        row=summary["terms"][key]
        result[f"{key}_early_rmse"] = math.sqrt((row["rmse_0_10"]**2+row["rmse_10_20"]**2)/2)
    result["early_alpha_beta_correlation"] = next((r["pearson_mean"] for r in summary["correlation"] if r["start"]==0 and r["end"]==20),
                                                   float(np.mean([r["pearson_mean"] for r in summary["correlation"] if r["start"] in (0,10)])))
    for state in "SEIR":
        for k in ("rmse","coverage","width"):
            result[f"{state}_{k}"]=summary["terms"][state][k]
    for state in "IR":
        for k in ("coverage","width"):
            result[f"{state}_predictive_{k}"]=summary["predictive"][state][k]
    result["all_free_rhat_max"]=summary["diagnostics"]["all_free"]["rhat_worst"]
    return result


def diagnostics_comparison(a,b,out):
    selected = {label:sensitivity_values(m) for label,m in
                (("A_seed0_formal",a),("B_seed1_sensitivity",b))}
    csv_write(out/"hidden_layer_sensitivity_summary.csv",
              [dict(metric=k,**{label: items.get(k) for label,items in selected.items()}) for k in next(iter(selected.values()))])
    stages, states = [],[]
    for label, summary in (("A_seed0_formal",a),("B_seed1_sensitivity",b)):
        for row in csv_rows(out.parent/label/"early_stage_metrics.csv"):
            stages.append(dict(group=label,**row))
        for state in "SEIR":
            states.append(dict(group=label,quantity=state,scope="latent_state",**summary["terms"][state]))
        for state in "IR":
            states.append(dict(group=label,quantity=state,scope="in_sample_predictive",**summary["predictive"][state]))
    csv_write(out/"parameter_segments_comparison.csv",[r for r in stages if r["parameter"] in ("alpha","beta")])
    csv_write(out/"state_predictive_comparison.csv",states)


def comparison_figures(left,right,pointwise,out,a_status,b_status,interface):
    import matplotlib.pyplot as plt
    from v5_figures import axis, save
    t=left["time"]
    caption = "Technical interface fixture" if interface else None
    a_label = f"Seed 0 · {a_status}"
    b_label = f"Seed 1 · {b_status}"
    for num,k in ((1,"alpha"),(2,"beta")):
        fig,ax=plt.subplots(figsize=(8.4,4.3),layout="constrained")
        for band, name, color in ((left,a_label,"#0072B2"),(right,b_label,"#D55E00")):
            ax.fill_between(t,band[f"{k}_lo"],band[f"{k}_hi"],color=color,alpha=.16)
            ax.plot(t,band[f"{k}_mean"],color=color,label=name,lw=1.45)
        ax.plot(t,left[f"{k}_truth"],ls="--",color="#222222",label="True",lw=1.1)
        if caption:
            ax.set_title(caption)
        ax.set_xlim(0,120)
        ax.legend(frameon=False)
        axis(ax,"Order α" if k=="alpha" else "Rate β","Time (days)")
        save(fig,out,num,f"seed0_seed1_{k}_intervals")
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,layout="constrained")
    if caption:
        fig.suptitle(caption)
    for j, k in enumerate(("alpha","beta")):
        rows=[r for r in pointwise if r["parameter"]==k]
        axes[j,0].plot(t,[r["mean_diff"] for r in rows],color="#222222",label="Seed 1 − Seed 0")
        axes[j,0].axhline(0,color="#aaaaaa",ls=":")
        axes[j,1].plot(t,[r["left_width"] for r in rows],color="#0072B2",label="Seed 0")
        axes[j,1].plot(t,[r["right_width"] for r in rows],color="#D55E00",label="Seed 1")
        axes[j,2].plot(t,[r["overlap_iou"] for r in rows],color="#008A69",label="Interval IoU")
        axes[j,2].set_ylim(0,1.02)
        for i,label in enumerate(("Mean difference","95% interval width","Interval overlap")):
            axis(axes[j,i],f"{'α' if j==0 else 'β'} {label}", "Time (days)" if j else None)
            axes[j,i].set_xlim(0,120)
    axes[0,1].legend(frameon=False)
    save(fig,out,3,"hidden_layer_difference")


def completion(experiments,out,summaries,interface):
    wanted = {}
    for plan in experiments:
        files = [plan.path / k for k in ("joint_posterior_samples.npz","posterior_summary.npz","posterior_summary.json",
                 "parameter_rhat_ess.csv","function_rhat_ess.csv","sampling_diagnostics.csv","predictive_samples.npz")]
        files.extend(plan.path/"chains"/f"chain_{i}.npz" for i in range(4))
        files.extend(sorted((plan.path/"figures").glob("*.pdf")))
        for f in files:
            wanted[f.relative_to(ROOT).as_posix()]=v4.file_sha(f)
    for k in ("hidden_layer_sensitivity_summary.csv","A_vs_B_segments.csv"):
        f=out/k
        wanted[f.relative_to(ROOT).as_posix()]=v4.file_sha(f)
    wanted.update({f.relative_to(ROOT).as_posix(): v4.file_sha(f) for f in sorted((out/"figures").glob("*.pdf"))})
    status = {"status":"completed", "stage":"interface" if interface else "formal",
              "groups":{p.name:dict(samples=4*p.samples, warmup_each=p.warmup, config_sha256=p.signature,
                        geometry_sha256=p.config["geometry_sha256"],feature_sha256=p.config["feature_sha256"]) for p in experiments},
              "sample_pooling":False,"files":wanted}
    v4.atomic_json(out.parent/"COMPLETE.json",status)


def report(summaries,sections,equal,base):
    from v5_summary_report import write_report
    write_report(summaries,sections,equal,base)


def aggregate(interface=False):
    experiments=[plan_for(code,interface) for code in ("A","B")]
    out=experiments[0].path.parent/"comparison"
    out.mkdir(parents=True,exist_ok=True)
    with lock_file(out/".aggregate.lock"):
        a,b=[summarize(group) for group in experiments]
        diagnostics_comparison(a,b,out)
        left,right,points,sections=descriptive_comparison(
            experiments[0].path,experiments[1].path,"A_vs_B",out)
        comparison_figures(left,right,points,out,a["interval_status"],b["interval_status"],interface)
        completion(experiments,out,(a,b),interface)
    print(f"Both conditions summarized separately. Results: {out}",flush=True)
