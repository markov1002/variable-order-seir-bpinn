"""Eight forecast figures exported from scoring CSVs and original ensembles."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .metrics import PROBS
from .windows import official,tasks

COUNTRIES=("Italy","Malaysia")
MODELS=("M0","M1","M2")
METHODS=(*MODELS,"Persistence","ETS","MLP")
PALETTE=dict(zip(METHODS,("#325d79","#13867e","#b94b32","#666666","#8a63a7","#947332")))


def font_setup():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    family=next((x for x in ("Times New Roman","Liberation Serif","DejaVu Serif") if x in fonts),"serif")
    plt.rcParams.update({"font.family":family,"mathtext.fontset":"stix","svg.fonttype":"none",
                         "pdf.fonttype":42,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    return family


def save(fig,path):
    for suffix in ("png","pdf","svg"):
        fig.savefig(path.with_suffix("."+suffix),dpi=210)
    plt.close(fig)


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def fan(base,folder,country,number):
    fig,axes=plt.subplots(5,6,figsize=(17,11),layout="constrained")
    dates,data=official(country)
    for t in tasks():
        if t.country!=country:
            continue
        with np.load(t.path(base)/"forecast.npz") as z:
            n=t.origin-1
            idx=MODELS.index(t.model)*2
            selected=str(z["selected"])
            q=z[f"daily_quantiles_{selected}"]
            pred_days=z["days"]
            for j,channel in enumerate("IR"):
                ax=axes[n,idx+j]
                history=np.arange(max(0,t.cutoff-20),t.cutoff+1)
                ax.plot(history,data[history,j],c="#48545d",lw=1)
                for k,opacity in enumerate((.12,.15,.19,.25)):
                    ax.fill_between(pred_days,q[k,:,j],q[-k-1,:,j],color=PALETTE[t.model],alpha=opacity,lw=0)
                ax.plot(pred_days,q[len(PROBS)//2,:,j],color=PALETTE[t.model],lw=1.6)
                ax.scatter(pred_days,z["actual"][:,j],s=6,color="#1d2329",zorder=5)
                ax.axvline(t.cutoff,c="#929798",lw=.7)
                ax.axvline(t.cutoff+7,c="#929798",lw=.6,ls=":")
                ax.ticklabel_format(axis="y",style="sci",scilimits=(-3,4))
                ax.set_title(f"{t.model}  {channel}  {selected}",fontsize=9)
                if idx+j==0:
                    ax.set_ylabel(f"O{n+1}  {dates[t.cutoff]}\nPeople")
                if n==4:
                    ax.set_xlabel("Day")
    fig.suptitle(f"{country}  |  Predictive median and central 50%, 80%, 90%, 95% intervals\n"
                 "Observed history and test counts. Dotted line marks day 7.",fontsize=13)
    save(fig,folder/f"fig{number}_{country}_forecast_fans")


def by_origin(rows,folder,metric,number):
    fig,axs=plt.subplots(2,4,figsize=(13.2,6),layout="constrained")
    for i,country in enumerate(COUNTRIES):
        for j,(h,target) in enumerate((("7","I"),("7","R"),("14","I"),("14","R"))):
            ax=axs[i,j]
            for model in METHODS:
                data=[r for r in rows if (r["country"],r["horizon"],r["target"],r["model"],r["rule"])==
                                             (country,h,target,model,"selected")]
                data.sort(key=lambda r:r["origin"])
                ax.plot([x["origin"] for x in data],[float(x[metric]) if x[metric] else np.nan for x in data],
                        marker="o",ms=3,label=model,color=PALETTE[model],lw=1.25)
            ax.set_title(f"{country} · {h} d · {target}")
            ax.grid(axis="y",color=".89")
            if j==0:
                ax.set_ylabel(metric)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=6,frameon=False)
    save(fig,folder/f"fig{number}_{metric}_by_origin")


def grouped_macro(rows,folder,metrics,number,rule_labels=False):
    fig,axs=plt.subplots(len(metrics),4,figsize=(14,max(4,2.9*len(metrics))),squeeze=False,layout="constrained")
    for i,metric in enumerate(metrics):
        for j,(country,target) in enumerate(((c,k) for c in COUNTRIES for k in "IR")):
            ax=axs[i,j]
            if rule_labels:
                groups=[(m,r) for m in MODELS for r in ("R0","R1","selected")]
            else:
                groups=[(m,"selected") for m in METHODS if number==5 or m in MODELS]
            val={(r["model"],r["rule"],r["horizon"]):r for r in rows if r["country"]==country and r["target"]==target}
            for g,h in enumerate(("7","14")):
                series=[val.get((m,r,h),{}).get(metric) for m,r in groups]
                ax.bar(np.arange(len(groups))+(g-.5)*.34,
                    [float(x) if x not in (None,"") else np.nan for x in series],width=.34,label=h+" d",
                    color=("#386783","#b86442")[g])
            ax.set_xticks(range(len(groups)),[m+"\n"+r if rule_labels else m for m,r in groups],
                          rotation=55 if len(groups)>4 else 0)
            ax.set_title(f"{country} · {target}")
            ax.grid(axis="y",color=".9")
            if metric=="PICP95":
                ax.axhline(.95,ls="--",color=".35",lw=.8)
                ax.set_ylim(0,1.04)
            if j==0:
                ax.set_ylabel(metric)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=2,frameon=False)
    save(fig,folder/f"fig{number}_{'rule_sensitivity' if rule_labels else '_'.join(metrics)}")


def skills(rows,folder):
    fig,axs=plt.subplots(2,4,figsize=(13,6),layout="constrained")
    for i,m in enumerate(("WIS_skill","CRPS_skill")):
        for j,(country,target) in enumerate(((c,k) for c in COUNTRIES for k in "IR")):
            ax=axs[i,j]
            for model in ("M1","M2"):
                for horizon,style in (("7","-"),("14","--")):
                    data=[r for r in rows if (r["country"],r["target"],r["model"],r["horizon"],r["rule"])==
                                   (country,target,model,horizon,"selected")]
                    data.sort(key=lambda r:r["origin"])
                    ax.plot([r["origin"] for r in data],[float(r[m]) if r[m] else np.nan for r in data],
                            marker="o",ms=3,lw=1.2,color=PALETTE[model],ls=style,label=f"{model} · {horizon} d")
            ax.axhline(0,color=".55",lw=.65)
            ax.set_title(f"{country} · {target}")
            if j==0:
                ax.set_ylabel(m.replace("_"," "))
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=4,frameon=False)
    save(fig,folder/"fig6_M0_referenced_skill")


def figures(dest,base):
    folder=dest/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    family=font_setup()
    (folder/"font.txt").write_text(f"Text: {family}\nMath: STIX\n",encoding="ascii")
    raw=read_csv(dest/"rolling_forecast_metrics_by_cutoff.csv")
    mean=read_csv(dest/"rolling_forecast_metrics_macro.csv")
    for n,country in enumerate(COUNTRIES,1):
        fan(base,folder,country,n)
    by_origin(raw,folder,"WIS",3)
    by_origin(raw,folder,"CRPS",4)
    grouped_macro(mean,folder,("PICP95","MPIW95"),5)
    skills(read_csv(dest/"rolling_forecast_skill_scores.csv"),folder)
    grouped_macro(mean,folder,("WIS","CRPS"),7,True)
    grouped_macro(mean,folder,("WIS","CRPS"),8)
