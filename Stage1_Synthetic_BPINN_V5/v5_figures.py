import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from v5_analysis import COMP, csv_write
from spline_frac_seir_bpinn_v5 import v4


CHAIN_COLORS = ("#0072B2", "#D55E00", "#008A69", "#7B4B94")
BAND_COLOR = "#0072B2"


def axis(ax, ylabel=None, xlabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2, linewidth=0.5)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def save(fig, out, number, name):
    path = out / "figures" / f"{number:02d}_{name}"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=310, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def param_band(ax, t, band, status, upper=120, true=True):
    mask = t <= upper
    at = t[mask]
    label = {"provisional": "Provisional 95% interval", "technical_test": "Interface fixture interval"}.get(status, "95% conditional interval")
    ax.fill_between(at, band["lo"][mask], band["hi"][mask], color=BAND_COLOR, alpha=0.18, label=label)
    ax.plot(at, band["mean"][mask], color=BAND_COLOR, linewidth=1.5, label="Posterior mean")
    if true:
        ax.plot(at, band["truth"][mask], color="#252525", linestyle="--", linewidth=1.3, label="True")
    ax.set_xlim(0, upper)
    ax.set_xticks(np.arange(0, upper+1, 5 if upper == 20 else 30))


def rows_from_bands(collection, time):
    for name, band in collection.items():
        for i,x in enumerate(time):
            yield {"quantity": name, "time": x, **{k: v[i] for k,v in band.items()}}


def plot_all(out, t, days, bands, predictive, draws, p, theta, traces, function_rows, corr_rows, summary):
    import os
    font_path = os.environ.get("BPINN_TNR_FONT")
    if font_path:
        font_manager.fontManager.addfont(font_path)
    figdata = out / "figure_data"
    n, warmup = summary["samples_each"], summary["warmup_each"]
    font = "Times New Roman" if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist) else "DejaVu Serif"
    plt.rcParams.update({"font.family": font, "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
                         "legend.fontsize": 9, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    provisional = summary["interval_status"]
    v4.atomic_json(out / "figure_metadata.json", dict(font=font, dpi=310, formats=["PNG","PDF"], interval_status=provisional,
                   full_laplace_curves_available=False))
    csv_write(figdata / "parameter_and_state_bands.csv", list(rows_from_bands(bands, t)))
    csv_write(figdata / "predictive_bands.csv", list(rows_from_bands(predictive, days)))
    csv_write(figdata / "function_diagnostics.csv", function_rows)
    csv_write(figdata / "sampling_trace.csv", traces)
    csv_write(figdata / "alpha_beta_correlation.csv", corr_rows)

    for num, name, upper in ((1,"alpha",120),(2,"beta",120),(3,"alpha",20),(4,"beta",20)):
        fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
        param_band(ax, t, bands[name], provisional, upper)
        axis(ax, "Fractional order α" if name == "alpha" else "Transmission rate β", "Time (days)")
        ax.legend(frameon=False, loc="best")
        save(fig,out, num, f"{name}_{'first20' if upper==20 else 'posterior'}")

    fig, axes = plt.subplots(2,2,figsize=(9.2,6.2), sharex=True, layout="constrained")
    for i,(ax,name) in enumerate(zip(axes.flat, COMP)):
        param_band(ax,t,bands[name],provisional)
        ax.set_title(name)
        ax.set_ylim(bottom=0, top=1.02 if name == "S" else None)
        axis(ax, "Population fraction" if i%2==0 else None, "Time (days)" if i>=2 else None)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    save(fig,out,5,"state_posterior")

    fig,axes = plt.subplots(1,2,figsize=(9.5,3.7),sharex=True, layout="constrained")
    label = {"provisional": "Provisional 95% predictive interval", "technical_test": "Interface fixture interval"}.get(provisional, "95% predictive interval")
    for ax,name in zip(axes,("I","R")):
        band = predictive[name]
        ax.fill_between(days,band["lo"],band["hi"],color=BAND_COLOR,alpha=0.23,label=label)
        ax.plot(days,band["mean"],color=BAND_COLOR,lw=1.45,label="Predictive mean")
        ax.scatter(days,band["truth"],s=12,facecolors="none",edgecolors="#555555",linewidth=0.6,label="Observed")
        ax.set_title(name)
        ax.set(xlim=(0,120), ylim=(0,None), xticks=np.arange(0,121,30))
        axis(ax,"Population fraction" if name=="I" else None,"Time (days)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=3,frameon=False)
    save(fig,out,6,"predictive_IR")

    fig, axes = plt.subplots(3,3,figsize=(11.2,7.3),sharex=True,layout="constrained")
    lookup = {x: int(np.argmin(abs(t-x))) for x in (5,60)}
    extraction = {"Output weight 1":theta[...,0], "Gate p":p, "Order coefficient 1":theta[...,133],
                  "α(5)":draws["alpha"][...,lookup[5]], "β(5)":draws["beta"][...,lookup[5]],
                  "α(60)":draws["alpha"][...,lookup[60]], "β(60)":draws["beta"][...,lookup[60]]}
    for key,name in (("log_total","Log posterior"),("z_radius","White-coordinate radius")):
        extraction[name] = np.array([[r[key] for r in traces if r["chain"]==i and r["phase"]=="sampling"] for i in range(4)])
    trace_data = []
    for index,(ax,(name,values)) in enumerate(zip(axes.flat,extraction.items())):
        for i,c in enumerate(CHAIN_COLORS):
            ax.plot(range(1,n+1),values[i],color=c,alpha=0.75,lw=0.7,label=f"Chain {i}")
            trace_data.extend({"quantity":name,"chain":i,"draw":j+1,"value":v} for j,v in enumerate(values[i]))
        ax.set_title(name)
        axis(ax,xlabel="Draw" if index>=6 else None)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,frameon=False)
    save(fig,out,7,"chain_traces")
    csv_write(figdata/"key_parameter_traces.csv",trace_data)

    fig,axes = plt.subplots(2,2,figsize=(9.5,6),sharex=True, layout="constrained")
    for i,name in enumerate(("alpha","beta")):
        rows = [r for r in function_rows if r["group"] == name]
        for key,label,color in (("rank_rhat","Rank R̂",BAND_COLOR),("folded_rhat","Folded R̂","#D55E00")):
            axes[i,0].plot(t,[np.nan if r[key] is None else r[key] for r in rows],label=label,color=color,lw=1.25)
        axes[i,0].axhline(1.01,color="#777777",ls=":",lw=1.0)
        for key,label,color in (("bulk_ess","Bulk ESS",BAND_COLOR),("tail_ess","Tail ESS","#D55E00")):
            axes[i,1].plot(t,[np.nan if r[key] is None else r[key] for r in rows],label=label,color=color,lw=1.25)
        axes[i,1].axhline(400,color="#777777",ls=":",lw=1.0)
        for j,ax in enumerate(axes[i]):
            ax.set_title(f"{'α' if i == 0 else 'β'} {'R̂' if j == 0 else 'ESS'}")
            ax.set_xlim(0,120)
            axis(ax,xlabel="Time (days)" if i==1 else None)
            if i==0:
                ax.legend(frameon=False,loc="best")
    save(fig,out,8,"function_rhat_ess")

    fig,axes = plt.subplots(3,2,figsize=(10.4,7.2),sharex=True,layout="constrained")
    metrics = [("step_used","Step size"),("potential_calls","Potential calls"),("acceptance_probability","Acceptance probability"),
               ("attempted_tree_depth","Attempted tree depth"),("energy","Hamiltonian energy"),("divergence","Divergence events")]
    for metric_index,(ax,(key,label)) in enumerate(zip(axes.flat,metrics)):
        for i,color in enumerate(CHAIN_COLORS):
            rows = [r for r in traces if r["chain"]==i]
            if key=="divergence":
                x = [r["iteration"] for r in rows if r[key]]
                ax.scatter(x,[i]*len(x),color=color,s=12)
            else:
                ax.plot([r["iteration"] for r in rows],[r[key] for r in rows],color=color,lw=0.65,alpha=0.75,label=f"Chain {i}")
        if key=="step_used":
            ax.set_yscale("log")
        if key=="potential_calls":
            ax.set_yscale("log")
            ax.axhline(511,color="#777777",ls=":",lw=0.8)
        if key=="divergence":
            ax.set_ylim(-0.5,3.5)
            ax.set_yticks(range(4),[f"Chain {i}" for i in range(4)])
        ax.axvline(warmup,color="#777777",ls="--",linewidth=0.8)
        axis(ax,label,"Iteration" if metric_index>=4 else None)
        ax.set_xlim(1,warmup+n)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,frameon=False)
    save(fig,out,9,"nuts_diagnostics")

    fig,ax = plt.subplots(figsize=(8.0,4.2),layout="constrained")
    for i,color in enumerate(CHAIN_COLORS):
        ax.plot(t,[r[f"chain_{i}"] for r in corr_rows],color=color,lw=0.75,alpha=0.48,label=f"Chain {i}")
    ax.plot(t,[r["pearson"] for r in corr_rows],color="#222222",lw=1.65,label="Pooled")
    ax.axhline(0,color="#888888",ls=":",lw=0.9)
    ax.set(xlim=(0,120),ylim=(-1,1),xticks=np.arange(0,121,30))
    axis(ax,"Posterior correlation α–β","Time (days)")
    ax.legend(frameon=False,ncols=3,loc="best")
    save(fig,out,10,"alpha_beta_correlation")

