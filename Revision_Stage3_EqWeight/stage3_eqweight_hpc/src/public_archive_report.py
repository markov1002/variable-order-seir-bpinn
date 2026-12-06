"""Paper summaries and panels using only finalized EqWeight artifacts."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


MODEL_COLORS = {"M0": "#4E79A7", "M1": "#F28E2B", "M2": "#008080"}

def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def autocorrelation(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= lag:
        return float("nan")
    c = x - x.mean()
    denom = float(np.dot(c, c))
    return float(np.dot(c[:-lag], c[lag:]) / denom) if denom > 0 else 0.0



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    src_results=args.results
    FIG_DIR=args.out/"figures"
    SUMMARY_DIR=args.out/"summary"
    for target in (FIG_DIR,SUMMARY_DIR):
        target.mkdir(parents=True,exist_ok=True)
    ic_rows, paired_rows, acf_rows = [], [], []
    pointwise_prop, pointwise_people = {}, {}
    for country in ("Italy","Malaysia"):
        for model in ("M0","M1","M2"):
            name=f"{country}_{model}"
            run=src_results/name
            marker=json.loads((run/"completed.json").read_text())
            if marker["status"]!="PASS" or marker["accepted_tier"]!=0:
                raise ValueError(f"Expected accepted EqWeight tier 0: {name}")
            with np.load(run/"tier0/joint_posterior.npz",allow_pickle=False) as z:
                theta=z["theta"]
                ll_prop=z["log_likelihood_ir"].sum(-1)
                N=float(z["population"])
                scored_dates=[str(d) for d in z["scored_dates"]]
            for r in read_csv(run/"tier0/residual_acf.csv"):
                acf_rows.append(dict(name=name,channel=r["channel"],lag=int(r["lag"]),acf=float(r["acf"])))
            ll_people = ll_prop - 2.0 * math.log(N)
            idata_prop = az.from_dict(posterior={"free": theta}, log_likelihood={"day": ll_prop})
            idata_peop = az.from_dict(posterior={"free": theta}, log_likelihood={"day": ll_people})
            loo_prop = az.loo(idata_prop, pointwise=True, scale="log")
            waic_prop = az.waic(idata_prop, pointwise=True, scale="log")
            loo_peop = az.loo(idata_peop, pointwise=True, scale="log")
            waic_peop = az.waic(idata_peop, pointwise=True, scale="log")

            pointwise_prop[name] = (loo_prop.loo_i.values, waic_prop.waic_i.values)
            pointwise_people[name] = (loo_peop.loo_i.values, waic_peop.waic_i.values)

            write_csv(SUMMARY_DIR / f"{name}_pointwise_ic.csv", [
                {
                    "date": dt,
                    "pareto_k": float(pk),
                    "loo_i_people": float(lp),
                    "waic_i_people": float(wp),
                    "loo_i_proportion": float(lpr),
                    "waic_i_proportion": float(wpr),
                }
                for dt, pk, lp, wp, lpr, wpr in zip(
                    scored_dates, loo_peop.pareto_k.values,
                    loo_peop.loo_i.values, waic_peop.waic_i.values,
                    loo_prop.loo_i.values, waic_prop.waic_i.values,
                )
            ])

            ic_rows.append({
                "name": name,
                "elpd_loo_people": float(loo_peop.elpd_loo),
                "se_loo": float(loo_peop.se),
                "p_loo": float(loo_peop.p_loo),
                "elpd_waic_people": float(waic_peop.elpd_waic),
                "se_waic": float(waic_peop.se),
                "p_waic": float(waic_peop.p_waic),
                "elpd_loo_proportion": float(loo_prop.elpd_loo),
                "elpd_waic_proportion": float(waic_prop.elpd_waic),
                "n_scored_days": len(scored_dates),
                "pareto_k_max": float(loo_peop.pareto_k.max()),
                "pareto_k_over_07": int((loo_peop.pareto_k > 0.7).sum()),
                "loo_warning": bool(loo_peop.warning),
                "waic_warning": bool(waic_peop.warning),
            })
    for country in ("Italy", "Malaysia"):
        ms = [f"{country}_M0", f"{country}_M1", f"{country}_M2"]
        for a, b in itertools.combinations(ms, 2):
            for metric, idx in (("LOO", 0), ("WAIC", 1)):
                d_vec = pointwise_people[b][idx] - pointwise_people[a][idx]
                paired_rows.append({
                    "country": country,
                    "model_higher": b,
                    "model_lower": a,
                    "metric": metric,
                    "ELPD_higher_minus_lower": float(d_vec.sum()),
                    "se": float(np.sqrt(len(d_vec) * d_vec.var(ddof=0))),
                    "z_ratio": float(d_vec.sum() / np.sqrt(len(d_vec) * d_vec.var(ddof=0))),
                    "n_days": len(d_vec),
                })


    write_csv(SUMMARY_DIR/"within_eqweight_ic.csv",ic_rows)
    write_csv(SUMMARY_DIR/"paired_elpd.csv",paired_rows)
    write_csv(SUMMARY_DIR/"residual_acf.csv",acf_rows)
    # Paper Figure replacements: Fig 7 (Italy I/R), Fig 8 (Malaysia I/R), Fig 9 (Two-country alpha/beta), Fig A1 (Residual ACF)
    for fig_idx, country in ((1, "Italy"), (2, "Malaysia")):
        fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.2), constrained_layout=True, sharex="col")
        for col_i, mtag in enumerate(("M0", "M1", "M2")):
            name = f"{country}_{mtag}"
            col = MODEL_COLORS[mtag]
            for row_i, ch in enumerate(("I", "R")):
                ax = axs[row_i, col_i]
                l_rows = read_csv(src_results / name / f"tier0/{ch}_predictive.csv")
                days = np.arange(1, len(l_rows) + 1)
                obs = [float(r["official"]) for r in l_rows]
                mid = [float(r["predictive_mean"]) for r in l_rows]
                lo = [float(r["predictive_q025"]) for r in l_rows]
                hi = [float(r["predictive_q975"]) for r in l_rows]
                ax.scatter(days, obs, s=7, color="#222222", alpha=0.75, label="Observed" if col_i == 0 and row_i == 0 else None)
                ax.plot(days, mid, color=col, lw=1.7, label=f"{mtag} posterior mean")
                ax.fill_between(days, lo, hi, color=col, alpha=0.22, label="95% predictive CrI")
                if row_i == 0:
                    ax.set_title(f"{country} — {mtag}")
                if col_i == 0:
                    ax.set_ylabel(f"{'Active I' if ch == 'I' else 'Cumulative R'} (people)")
                if row_i == 1:
                    ax.set_xlabel("Days since window start")
                ax.grid(alpha=0.2, lw=0.5)
                ax.legend(frameon=False, loc="upper left")
        fname = f"Fig{fig_idx}_{country}_posterior_predictive_IR"
        fig.savefig(FIG_DIR / f"{fname}.pdf")
        fig.savefig(FIG_DIR / f"{fname}.png", dpi=300)
        plt.close(fig)

    # Fig 3: Two-country alpha(t) and beta(t) posteriors (Paper Fig. 9 replacement)
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 6.6), constrained_layout=True)
    for r_i, country in enumerate(("Italy", "Malaysia")):
        ax_a, ax_b = axs[r_i, 0], axs[r_i, 1]
        for mtag in ("M0", "M1", "M2"):
            name = f"{country}_{mtag}"
            col = MODEL_COLORS[mtag]
            t_rows = read_csv(src_results / name / "tier0/trajectories.csv")
            tx = [float(r["day"]) for r in t_rows]
            if mtag == "M0":
                ax_a.plot(tx, [1.0] * len(tx), ls="--", lw=1.3, color=col, label="M0 (fixed 1)")
            else:
                ax_a.plot(tx, [float(r["alpha_mean"]) for r in t_rows], lw=1.8, color=col, label=f"{mtag}")
                ax_a.fill_between(tx, [float(r["alpha_q025"]) for r in t_rows], [float(r["alpha_q975"]) for r in t_rows], color=col, alpha=0.20)
            ax_b.plot(tx, [float(r["beta_mean"]) for r in t_rows], lw=1.7, color=col, label=f"{mtag}")
            ax_b.fill_between(tx, [float(r["beta_q025"]) for r in t_rows], [float(r["beta_q975"]) for r in t_rows], color=col, alpha=0.18)
        ax_a.set_ylabel(f"{country}: order α(t)")
        ax_b.set_ylabel(f"{country}: transmission rate β(t) (day⁻¹)")
        ax_a.set_ylim(0.75, 1.02)
        ax_a.grid(alpha=0.2, lw=0.5)
        ax_b.grid(alpha=0.2, lw=0.5)
        ax_a.legend(frameon=False, loc="lower right")
        ax_b.legend(frameon=False, loc="upper right")
    axs[1, 0].set_xlabel("Days since window start")
    axs[1, 1].set_xlabel("Days since window start")
    axs[0, 0].set_title("(a) Fractional order posterior")
    axs[0, 1].set_title("(b) Transmission rate posterior")
    fig.savefig(FIG_DIR / "Fig3_TwoCountry_alpha_beta_posteriors.pdf")
    fig.savefig(FIG_DIR / "Fig3_TwoCountry_alpha_beta_posteriors.png", dpi=300)
    plt.close(fig)

    # Fig 4: Residual ACF (Paper Fig. A1 replacement)
    fig, axs = plt.subplots(2, 2, figsize=(10.2, 5.8), constrained_layout=True, sharex=True)
    for r_i, country in enumerate(("Italy", "Malaysia")):
        for c_i, ch in enumerate(("I", "R")):
            ax = axs[r_i, c_i]
            for offset, mtag in zip((-0.24, 0.0, 0.24), ("M0", "M1", "M2")):
                sub_acf = [r for r in acf_rows if r["name"] == f"{country}_{mtag}" and r["channel"] == ch]
                lags = np.array([r["lag"] for r in sub_acf])
                vals = np.array([r["acf"] for r in sub_acf])
                ax.bar(lags + offset, vals, width=0.22, color=MODEL_COLORS[mtag], label=mtag)
            n_days = 97 if country == "Italy" else 175
            ci = 1.96 / math.sqrt(n_days)
            ax.axhline(0.0, color="black", lw=0.8)
            ax.axhline(ci, color="#888888", ls="--", lw=0.8)
            ax.axhline(-ci, color="#888888", ls="--", lw=0.8)
            ax.set_title(f"{country} — Standardized {ch} residual ACF")
            ax.set_ylabel("ACF")
            ax.set_ylim(-0.45, 0.85)
            ax.legend(frameon=False, ncol=3, loc="upper right")
    axs[1, 0].set_xlabel("Lag (days)")
    axs[1, 1].set_xlabel("Lag (days)")
    fig.savefig(FIG_DIR / "Fig4_Residual_ACF_comparison.pdf")
    fig.savefig(FIG_DIR / "Fig4_Residual_ACF_comparison.png", dpi=300)
    plt.close(fig)


if __name__=="__main__":
    main()
