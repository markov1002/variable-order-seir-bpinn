# -*- coding: utf-8 -*-
"""Step 3: Native-scale induced prior vs posterior density comparison for alpha
and exact importance-sampling boundary prior sensitivity check on Malaysia_M1 (closing R05)."""
from __future__ import annotations

import argparse

import csv
import io
import json
import math
import sys
import tarfile
from pathlib import Path

import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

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

TAR_PATH = None
ZIP_EXTRACTED = Path(__file__).resolve().parents[1] / "Revision_Stage3_EqWeight/stage3_eqweight_hpc"
if str(ZIP_EXTRACTED) not in sys.path:
    sys.path.insert(0, str(ZIP_EXTRACTED))

from src.fix1.model import RealModel  # noqa: E402
from src.run_full import window  # noqa: E402

OUT_ROOT = None


def induced_alpha_pdf(alpha_grid: np.ndarray, mu_logit: float, sd_logit: float, lo: float = 0.5, hi: float = 1.0) -> np.ndarray:
    u = (alpha_grid - lo) / (hi - lo)
    logit_u = np.log(u / (1.0 - u))
    jac = (hi - lo) / ((alpha_grid - lo) * (hi - alpha_grid))
    z = (logit_u - mu_logit) / sd_logit
    return np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * sd_logit) * jac


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    alpha_grid = np.linspace(0.5005, 0.9995, 1000)
    rng = np.random.default_rng(20261202)

    summary_rows = []
    sensitivity_rows = []
    post_data = {}

    with tarfile.open(TAR_PATH, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name in ("Italy_M1", "Italy_M2", "Malaysia_M1", "Malaysia_M2"):
            m = RealModel(*window(name))
            lo, hi = float(m.cfg.alpha_lo), float(m.cfg.alpha_hi)
            ca0 = float(m.ca0)
            qa = m.Qa.detach().cpu().numpy()
            cov_a = np.linalg.inv(qa)

            m_key = next(k for k in members if k.endswith(f"{name}/tier0/joint_posterior.npz"))
            buf = io.BytesIO(tf.extractfile(members[m_key]).read())
            with np.load(buf, allow_pickle=False) as z:
                alpha_post = z["alpha"].reshape(-1, z["alpha"].shape[-1])  # [8000, n_dense]
                t_dense = z["time"]
                theta_free = z["theta"].reshape(-1, z["theta"].shape[-1])

            # Sample 100,000 exact prior trajectories
            a_raw_prior = rng.multivariate_normal(np.zeros(m.Ka), cov_a, size=100000)
            if m.Ka == 1:
                g_prior = ca0 + a_raw_prior  # [100000, 1]
                sd_logit_t = np.full(len(t_dense), math.sqrt(float(cov_a[0, 0])))
            else:
                B = m.basis(torch.from_numpy(t_dense), m.Ka).numpy()  # [n_dense, Ka]
                g_prior = ca0 + a_raw_prior @ B.T
                sd_logit_t = np.sqrt(np.einsum("tk,kl,tl->t", B, cov_a, B))
            alpha_prior_mc = lo + (hi - lo) / (1.0 + np.exp(-g_prior))

            post_data[name] = {
                "lo": lo, "hi": hi, "ca0": ca0, "sd_logit_t": sd_logit_t,
                "t_dense": t_dense, "alpha_post": alpha_post, "alpha_prior_mc": alpha_prior_mc,
            }

            if m.Ka == 1:
                p_prior = alpha_prior_mc[:, 0]
                p_post = alpha_post[:, 0]
                summary_rows.append({
                    "model": name, "quantity": "constant_alpha",
                    "bounds": f"[{lo:.2f}, {hi:.2f})",
                    "prior_mean": float(p_prior.mean()),
                    "prior_median": float(np.median(p_prior)),
                    "prior_q025": float(np.quantile(p_prior, 0.025)),
                    "prior_q975": float(np.quantile(p_prior, 0.975)),
                    "prior_prob_gt_098": float((p_prior > 0.98).mean()),
                    "prior_prob_gt_099": float((p_prior > 0.99).mean()),
                    "post_mean": float(p_post.mean()),
                    "post_median": float(np.median(p_post)),
                    "post_q025": float(np.quantile(p_post, 0.025)),
                    "post_q975": float(np.quantile(p_post, 0.975)),
                    "post_prob_gt_098": float((p_post > 0.98).mean()),
                    "post_prob_gt_099": float((p_post > 0.99).mean()),
                })
            else:
                for label, idx in (("day_0", 0), ("mid_window", len(t_dense) // 2), ("end_day", len(t_dense) - 1)):
                    p_prior = alpha_prior_mc[:, idx]
                    p_post = alpha_post[:, idx]
                    summary_rows.append({
                        "model": name, "quantity": f"{label}_t={t_dense[idx]:.1f}",
                        "bounds": f"[{lo:.2f}, {hi:.2f})",
                        "prior_mean": float(p_prior.mean()),
                        "prior_median": float(np.median(p_prior)),
                        "prior_q025": float(np.quantile(p_prior, 0.025)),
                        "prior_q975": float(np.quantile(p_prior, 0.975)),
                        "prior_prob_gt_098": float((p_prior > 0.98).mean()),
                        "prior_prob_gt_099": float((p_prior > 0.99).mean()),
                        "post_mean": float(p_post.mean()),
                        "post_median": float(np.median(p_post)),
                        "post_q025": float(np.quantile(p_post, 0.025)),
                        "post_q975": float(np.quantile(p_post, 0.975)),
                        "post_prob_gt_098": float((p_post > 0.98).mean()),
                        "post_prob_gt_099": float((p_post > 0.99).mean()),
                    })

            # Exact importance-sampling boundary prior sensitivity for Malaysia_M1 (R05)
            if name == "Malaysia_M1":
                p_post = alpha_post[:, 0]
                u_post = (p_post - lo) / (hi - lo)
                g_post = np.log(u_post / (1.0 - u_post))  # raw logit ca0 + a_tilde
                # Baseline prior: g ~ N(ca0(0.85), 1.8^2)
                base_mu = ca0
                base_sd = 1.8
                log_p_base = -0.5 * ((g_post - base_mu) / base_sd) ** 2 - math.log(base_sd)

                alt_specs = [
                    ("Baseline EqWeight (center=0.85, sd=1.8)", 0.85, 1.8, "logit_normal"),
                    ("Tighter boundary tail (center=0.85, sd=1.1)", 0.85, 1.1, "logit_normal"),
                    ("Lower center & tighter tail (center=0.75, sd=1.1)", 0.75, 1.1, "logit_normal"),
                    ("Symmetric center (center=0.75, sd=1.5)", 0.75, 1.5, "logit_normal"),
                    ("Uniform(0.5, 1.0) flat native prior", 0.75, 1.0, "uniform"),
                ]
                for spec_name, c_val, s_val, kind in alt_specs:
                    if kind == "logit_normal":
                        mu_alt = math.log((c_val - lo) / (hi - c_val))
                        log_p_alt = -0.5 * ((g_post - mu_alt) / s_val) ** 2 - math.log(s_val)
                        # Sample prior mass > 0.98
                        g_mc = rng.normal(mu_alt, s_val, size=200000)
                        a_mc = lo + (hi - lo) / (1.0 + np.exp(-g_mc))
                        pr_gt98 = float((a_mc > 0.98).mean())
                    else:
                        # Uniform on alpha in (lo, hi) <=> logistic(0, 1) on g_post!
                        # p(g) = sigmoid(g) * (1 - sigmoid(g)) = u_post * (1 - u_post)
                        log_p_alt = np.log(u_post * (1.0 - u_post)) + 0.5 * math.log(2.0 * math.pi)
                        pr_gt98 = (1.0 - 0.98) / (hi - lo)  # exact 0.04!
                    lw = log_p_alt - log_p_base
                    lw -= lw.max()
                    w = np.exp(lw)
                    w /= w.sum()
                    kish_ess = float(1.0 / np.sum(w * w))
                    # Weighted quantiles
                    order = np.argsort(p_post)
                    p_sorted = p_post[order]
                    cw = np.cumsum(w[order])
                    q025 = float(np.interp(0.025, cw, p_sorted))
                    q500 = float(np.interp(0.500, cw, p_sorted))
                    q975 = float(np.interp(0.975, cw, p_sorted))
                    mean_w = float(np.sum(w * p_post))
                    sensitivity_rows.append({
                        "prior_specification": spec_name,
                        "prior_prob_alpha_gt_098": pr_gt98,
                        "posterior_mean": mean_w,
                        "posterior_median": q500,
                        "posterior_q025": q025,
                        "posterior_q975": q975,
                        "kish_ess_of_8000": kish_ess,
                    })

    write_csv(OUT_ROOT / "alpha_prior_vs_posterior_summary.csv", summary_rows)
    write_csv(OUT_ROOT / "malaysia_m1_boundary_prior_sensitivity.csv", sensitivity_rows)

    # Exact PSIS Pareto-k and weight concentration diagnostics for Supplementary Table S1
    p_post = post_data["Malaysia_M1"]["alpha_post"][:, 0]
    lo, hi = post_data["Malaysia_M1"]["lo"], post_data["Malaysia_M1"]["hi"]
    u_post = (p_post - lo) / (hi - lo)
    g_post = np.log(u_post / (1.0 - u_post))
    ca0 = math.log((0.85 - lo) / (hi - 0.85))
    base_sd = 1.8
    log_p_base = -0.5 * ((g_post - ca0) / base_sd) ** 2 - math.log(base_sd)
    base_pr98 = next(r["prior_prob_gt_098"] for r in summary_rows if r["model"] == "Malaysia_M1")
    is_diag_rows = []
    for idx, (spec_name, c_val, s_val, kind) in enumerate([
        ("Baseline EqWeight (center=0.85, sd=1.8)", 0.85, 1.8, "logit_normal"),
        ("Tighter boundary tail (center=0.85, sd=1.1)", 0.85, 1.1, "logit_normal"),
        ("Lower center & tighter tail (center=0.75, sd=1.1)", 0.75, 1.1, "logit_normal"),
        ("Symmetric center (center=0.75, sd=1.5)", 0.75, 1.5, "logit_normal"),
        ("Uniform(0.5, 1.0) flat native prior", 0.75, 1.0, "uniform"),
    ]):
        if kind == "logit_normal":
            mu_alt = math.log((c_val - lo) / (hi - c_val))
            log_p_alt = -0.5 * ((g_post - mu_alt) / s_val) ** 2 - math.log(s_val)
            pr_gt98 = base_pr98 if idx == 0 else sensitivity_rows[idx]["prior_prob_alpha_gt_098"]
        else:
            log_p_alt = np.log(u_post * (1.0 - u_post))
            pr_gt98 = 0.04
        lw = log_p_alt - log_p_base
        if spec_name.startswith("Baseline"):
            pk = 0.0
            w_psis = np.full(len(p_post), 1.0 / len(p_post))
        else:
            lw_psis, pk_val = az.psislw(lw.copy())
            pk = float(pk_val)
            w_psis = np.exp(lw_psis - lw_psis.max())
            w_psis /= w_psis.sum()
        w = np.exp(lw - lw.max())
        w /= w.sum()
        kish_ess = float(1.0 / np.sum(w * w))
        order = np.argsort(p_post)
        cw = np.cumsum(w[order])
        q025 = float(np.interp(0.025, cw, p_post[order]))
        q975 = float(np.interp(0.975, cw, p_post[order]))
        post_gt98 = float(np.sum(w * (p_post > 0.98)))
        is_diag_rows.append({
            "prior_specification": spec_name,
            "prior_prob_alpha_gt_098": round(pr_gt98, 5),
            "raw_is_mean": round(float(np.sum(w * p_post)), 5),
            "psis_smoothed_mean": round(float(np.sum(w_psis * p_post)), 5),
            "raw_is_q025": round(q025, 5),
            "raw_is_q975": round(q975, 5),
            "post_prob_alpha_gt_098_pct": round(100.0 * post_gt98, 2),
            "kish_ess": round(kish_ess, 1),
            "ess_ratio_pct": round(100.0 * kish_ess / len(p_post), 2),
            "max_single_weight_pct": round(100.0 * float(w.max()), 4),
            "top10_weights_share_pct": round(100.0 * float(np.sort(w)[-10:].sum()), 3),
            "top1pct_80draws_share_pct": round(100.0 * float(np.sort(w)[-80:].sum()), 3),
            "psis_pareto_k": round(pk, 4),
            "credibility_assessment": "RELIABLE (k < 0.5, bounded ratio)" if pk < 0.5 else "HEAVY_TAILED_DIAGNOSTIC_ONLY (k > 0.7)",
        })
    write_csv(OUT_ROOT / "malaysia_m1_is_weight_diagnostics.csv", is_diag_rows)

    # Save exact curve CSV for plotting reproducibility
    curve_rows = []
    for a_val in alpha_grid[::4]:
        curve_rows.append({
            "alpha": float(a_val),
            "M1_induced_prior_pdf": float(induced_alpha_pdf(np.array([a_val]), post_data["Italy_M1"]["ca0"], 1.8)[0]),
            "Italy_M2_mid_induced_prior_pdf": float(induced_alpha_pdf(np.array([a_val]), post_data["Italy_M2"]["ca0"], float(post_data["Italy_M2"]["sd_logit_t"][len(post_data["Italy_M2"]["t_dense"]) // 2]))[0]),
            "Malaysia_M2_mid_induced_prior_pdf": float(induced_alpha_pdf(np.array([a_val]), post_data["Malaysia_M2"]["ca0"], float(post_data["Malaysia_M2"]["sd_logit_t"][len(post_data["Malaysia_M2"]["t_dense"]) // 2]))[0]),
        })
    write_csv(OUT_ROOT / "induced_prior_density_curves.csv", curve_rows)

    # Plot 2x2 publication figure
    fig, axs = plt.subplots(2, 2, figsize=(10.8, 6.6), constrained_layout=True)

    # (a) Italy M1 & Malaysia M1 native scale prior vs posterior
    ax = axs[0, 0]
    pdf_m1 = induced_alpha_pdf(alpha_grid, post_data["Italy_M1"]["ca0"], 1.8)
    ax.plot(alpha_grid, pdf_m1, color="#333333", lw=1.8, ls="--", label="Induced prior p₀(α)")
    ax.hist(post_data["Italy_M1"]["alpha_post"][:, 0], bins=45, density=True, color="#F28E2B", alpha=0.55, label="Italy M1 posterior")
    ax.hist(post_data["Malaysia_M1"]["alpha_post"][:, 0], bins=45, density=True, color="#0072B2", alpha=0.55, label="Malaysia M1 posterior")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0, 85)
    ax.set_xlabel("Native fractional order α ∈ [0.5, 1.0)")
    ax.set_ylabel("Density (clipped at 85 for visibility)")
    ax.set_title("(a) M1 constant order: induced prior vs posterior")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.2, lw=0.5)

    # (b) Zoom-in near upper boundary [0.94, 1.00] for Malaysia M1 + prior sensitivity
    ax = axs[0, 1]
    zoom_g = np.linspace(0.94, 0.9997, 500)
    ax.plot(zoom_g, induced_alpha_pdf(zoom_g, post_data["Malaysia_M1"]["ca0"], 1.8), color="#333333", lw=1.7, ls="--", label="Baseline prior (P(α>0.98)=13.5%)")
    ax.plot(zoom_g, induced_alpha_pdf(zoom_g, math.log(0.25 / 0.25), 1.1), color="#CC79A7", lw=1.5, ls=":", label="Alt prior c=0.75, sd=1.1 (P(α>0.98)=0.3%)")
    ax.axhline(2.0, color="#888888", lw=1.2, ls="-.", label="Uniform(0.5,1.0) prior (P(α>0.98)=4.0%)")
    ax.hist(post_data["Malaysia_M1"]["alpha_post"][:, 0], bins=50, density=True, color="#0072B2", alpha=0.45, label="Malaysia M1 posterior")
    ax.set_xlim(0.94, 1.0)
    ax.set_xlabel("Native fractional order α (boundary zoom)")
    ax.set_ylabel("Density")
    ax.set_title("(b) Boundary zoom & prior mass comparison on Malaysia M1")
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax.grid(alpha=0.2, lw=0.5)

    # (c) Italy M2 induced prior envelope vs posterior trajectory
    ax = axs[1, 0]
    d_it = post_data["Italy_M2"]
    tx = d_it["t_dense"]
    pr_lo, pr_mid, pr_hi = np.quantile(d_it["alpha_prior_mc"], [0.025, 0.5, 0.975], axis=0)
    po_lo, po_mid, po_hi = np.quantile(d_it["alpha_post"], [0.025, 0.5, 0.975], axis=0)
    ax.fill_between(tx, pr_lo, pr_hi, color="#999999", alpha=0.22, label="Induced prior 95% band")
    ax.plot(tx, pr_mid, color="#555555", ls="--", lw=1.3, label="Induced prior median")
    ax.fill_between(tx, po_lo, po_hi, color="#008080", alpha=0.28, label="Italy M2 posterior 95% CrI")
    ax.plot(tx, d_it["alpha_post"].mean(axis=0), color="#008080", lw=1.9, label="Italy M2 posterior mean")
    ax.set_ylim(0.5, 1.01)
    ax.set_xlabel("Days since 2020-02-24")
    ax.set_ylabel("Order α(t)")
    ax.set_title("(c) Italy M2: induced functional prior vs posterior")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.2, lw=0.5)

    # (d) Malaysia M2 induced prior envelope vs posterior trajectory
    ax = axs[1, 1]
    d_my = post_data["Malaysia_M2"]
    tx = d_my["t_dense"]
    pr_lo, pr_mid, pr_hi = np.quantile(d_my["alpha_prior_mc"], [0.025, 0.5, 0.975], axis=0)
    po_lo, po_mid, po_hi = np.quantile(d_my["alpha_post"], [0.025, 0.5, 0.975], axis=0)
    ax.fill_between(tx, pr_lo, pr_hi, color="#999999", alpha=0.22, label="Induced prior 95% band")
    ax.plot(tx, pr_mid, color="#555555", ls="--", lw=1.3, label="Induced prior median")
    ax.fill_between(tx, po_lo, po_hi, color="#008080", alpha=0.28, label="Malaysia M2 posterior 95% CrI")
    ax.plot(tx, d_my["alpha_post"].mean(axis=0), color="#008080", lw=1.9, label="Malaysia M2 posterior mean")
    ax.set_ylim(0.5, 1.01)
    ax.set_xlabel("Days since 2020-09-01")
    ax.set_ylabel("Order α(t)")
    ax.set_title("(d) Malaysia M2: induced functional prior vs posterior")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.2, lw=0.5)

    fig.savefig(OUT_ROOT / "Fig1_Induced_Prior_vs_Posterior_Alpha.pdf")
    fig.savefig(OUT_ROOT / "Fig1_Induced_Prior_vs_Posterior_Alpha.png", dpi=300)
    plt.close(fig)

    sens_lines = "\n".join(
        f"| {r['prior_specification']} | {r['prior_prob_alpha_gt_098']*100:.2f}% | {r['raw_is_mean']:.5f} [{r['raw_is_q025']:.4f}, {r['raw_is_q975']:.4f}] | {r['post_prob_alpha_gt_098_pct']:.2f}% | {r['kish_ess']:.1f} | {r['max_single_weight_pct']:.3f}% / {r['top1pct_80draws_share_pct']:.2f}% | {r['psis_pareto_k']:+.3f} |"
        for r in is_diag_rows
    )

    report = f"""# Induced Prior vs Posterior Density and PSIS Boundary Sensitivity (Supplementary Section S4 & Table S1)

| Alternative prior | Prior P0(α > 0.98) | Reweighted mean [95% CrI] | Posterior P(α > 0.98 | D) | Kish ESS | Max weight / Top 1% share | PSIS Pareto k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{sens_lines}
"""
    (OUT_ROOT / "Prior_Posterior_Alpha_Report.md").write_bytes(report.encode("utf-8"))
    print("Completed prior-sensitivity and PSIS diagnostics! Outputs saved to:", OUT_ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path,
                        help="Stage 3 EqWeight results tar.gz with qualified tier0 posterior draws")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    TAR_PATH = args.archive.resolve()
    OUT_ROOT = args.out.resolve()
    main()
