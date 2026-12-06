import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.special import gamma, gammaln
import torch

# Read-only imports from SCI2_Final must not create __pycache__ files there.
sys.dont_write_bytecode = True
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
STEPS = (1, .5, .25, .125)
ORDERS = (.6, .8, .95, .999, "D2")
COMP = "SEIR"


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def package(name, path):
    module = ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(out, name, rows):
    out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def metrics(actual, expected):
    delta = np.asarray(actual) - expected
    norm = np.linalg.norm(expected)
    return dict(max_abs=float(np.abs(delta).max()), rmse=float(np.sqrt(np.mean(delta**2))),
                rel_l2=float(np.linalg.norm(delta)/norm) if norm else None)


def observed_orders(row, prior, floor=0.):
    for key in ("max_abs", "rmse", "rel_l2"):
        value = row[key]
        old = prior[key] if prior else None
        row["order_" + key] = (math.log2(old/value) if old is not None and value is not None
                               and min(old, value) > floor else None)


def grid(end, step):
    return np.linspace(0, end, round(end/step)+1)


def apply_reference(klass, times, states, order):
    # Only initialize the fields consumed by the unmodified reference L1 methods.
    instance = klass.__new__(klass)
    instance.t_col = torch.from_numpy(times)
    instance.tau = instance.t_col.diff()
    instance._prep_l1()
    return instance.caputo_l1(torch.from_numpy(states), torch.from_numpy(order)).numpy()


def apply_forecast_l1(solver, states, orders, step):
    # D_n = diagonal_weight * (u_n - base_n). Build base with EqWeight functions.
    lag = solver.l1_kernel(orders, len(orders))
    scale = np.exp(-orders*np.log(step)-gammaln(2-orders))
    return np.vstack([scale[n-1]*(states[n] - solver.history_base(
        states[None, :n], lag[n-1:n])[0]) for n in range(1, len(states))])


def setup(root):
    stage2 = root/"Stage2_Cross_Identification"
    stage5 = root/"Stage5_Rolling_Probabilistic_Forecasting"/"official_code_and_config"
    package("verified_stage2", stage2/"src")
    package("verified_stage5", stage5/"src")
    caputo = importlib.import_module("verified_stage2.caputo")
    syn = importlib.import_module("verified_stage2.synthetic_data")
    solver = importlib.import_module("verified_stage5.solver")
    refs = dict(V5=root/"Stage1_Synthetic_BPINN_V5/inputs/spline_frac_seir_bpinn_v4.py",
                Stage3_MAP=root/"Supporting_Analysis/L1_reference_operators/Stage3_MAP.py",
                Stage3_Fix1=root/"Supporting_Analysis/L1_reference_operators/Stage3_Fix1.py",
                Stage5_Fix1=stage5/"src/fix1/v5_reference.py")
    klasses = {key: import_file("ref_"+key, path).SplineFracSEIRBPINN for key, path in refs.items()}
    c = stage2/"results_official_formal_v3/formal_experiment_config.json"
    config = json.loads(c.read_text(encoding="utf-8"))["original_config"]
    sources = [c, stage2/"data/evaluation/D2.npz", Path(caputo.__file__),
               Path(syn.__file__), Path(solver.__file__), stage5/"src/forecast.py", *refs.values()]
    return config, caputo, syn, solver, klasses, sources


def manufactured(out, config, caputo, syn, solver, klasses):
    rows, limits, parity, curves = [], [], [], {}
    p = np.array([1., 2., .8])
    for h in STEPS:
        t = grid(config["end"], h)
        x = t[:, None]**p
        daily = np.arange(1, len(t))*h % 1 == 0
        l1 = caputo.CaputoL1(len(t)-1, h)

        def implementations(a, scalar=None):
            return {"Stage2": l1(torch.from_numpy(x), torch.tensor(scalar) if scalar is not None
                                else torch.from_numpy(a)).numpy(),
                    **{key: apply_reference(klass, t, x, a) for key, klass in klasses.items()},
                    "Stage5_solver": apply_forecast_l1(solver, x, a, h)}

        for case in ORDERS:
            a = syn.true_alpha("D2", t[1:]) if case == "D2" else np.full(len(t)-1, case)
            exact = gamma(p+1)/gamma(p+1-a[:, None])*t[1:, None]**(p-a[:, None])
            for kernel, numerical in implementations(a, case if case != "D2" else None).items():
                for k, exponent in enumerate(p):
                    domains = {"all_native": np.ones(len(t)-1, dtype=bool), "common_daily": daily}
                    if exponent == .8:
                        domains.update(first_node=np.arange(len(t)-1) == 0, first_day=t[1:] <= 1)
                    for domain, mask in domains.items():
                        row = dict(kernel=kernel, power=exponent, alpha=case, domain=domain, h=h,
                                   n=int(mask.sum()), **metrics(numerical[mask, k], exact[mask, k]))
                        prior = next((r for r in rows if all(r[q] == row[q] for q in
                                      ("kernel", "power", "alpha", "domain")) and r["h"] == 2*h), None)
                        observed_orders(row, prior, floor=1e-10 if exponent == 1 else 0.)
                        rows.append(row)
                if case == "D2" and h == .25 and kernel == "Stage2":
                    curves["manufactured"] = (t[1:], numerical, exact, a)

        for a in (.99, .999, .999999, 1.):
            bdf = np.diff(x[:, 1])/h
            for label, v in implementations(np.full(len(t)-1, a), a).items():
                limits.append(dict(kernel=label, h=h, alpha=a, bdf_rmse=float(np.sqrt(np.mean((bdf-2*t[1:])**2))),
                                   **{target+"_"+key: val for target, exact in
                                      (("vs_bdf", bdf), ("vs_integer_derivative", 2*t[1:]))
                                      for key, val in metrics(v[:, 1], exact).items()}))
        a = np.full(len(t)-1, .8)
        torch_x = torch.from_numpy(x)
        scalar = l1(torch_x, torch.tensor(.8)).numpy()
        vector = l1(torch_x, torch.from_numpy(a)).numpy()
        parity.append(dict(test="Stage2_scalar_fft_vs_row", h=h, max_abs=np.abs(scalar-vector).max()))

    # Exercise actual graded-mesh construction and nonuniform weights.
    t = klasses["V5"].__module__
    v5 = sys.modules[t]
    times = v5.make_mesh(config["end"], .5, 6., 33, 2.)
    a = syn.true_alpha("D2", times[1:])
    x = times[:, None]**p
    exact = gamma(p+1)/gamma(p+1-a[:, None])*times[1:, None]**(p-a[:, None])
    for key, klass in klasses.items():
        numeric = apply_reference(klass, times, x, a)
        parity.append(dict(test=key+"_graded_linear_vs_exact", h="graded", max_abs=np.abs(numeric[:,0]-exact[:,0]).max()))
        # The same physical path expressed in hours rescales the operator by 24**(-alpha).
        scaled = apply_reference(klass, 24*times, x, a)
        parity.append(dict(test=key+"_graded_hours_to_days", h="graded",
                           max_abs=np.abs(scaled*24**a[:, None]-numeric).max()))
    save_csv(out, "analytic_errors.csv", rows)
    save_csv(out, "integer_limit.csv", limits)
    save_csv(out, "operator_cross_checks.csv", parity)
    return rows, limits, parity, curves


def forward(out, root, config, syn, solver):
    steps = (*STEPS, .02, .01, .005, .0025)
    solved = {}
    for h in steps:
        solved[h] = syn.trajectory("D2", h, config)
        print("D2 solved", h, flush=True)
    t_ref, y_ref, _ = solved[.0025]
    days = np.arange(0, config["end"] + 1)
    exact_daily = y_ref[np.rint(days/.0025).astype(int)]
    d2_path = root/"Stage2_Cross_Identification/data/evaluation/D2.npz"
    with np.load(d2_path, allow_pickle=False) as archive:
        archived_step = float(archive["step"])
        archived = archive["daily_state"]
        noise = archive["noise_sd"]
        archived_t = archive["time"]
        archived_u = archive["state"]
        assert np.array_equal(archive["alpha"], syn.true_alpha("D2", archived_t))
        assert np.array_equal(archive["beta"], syn.true_beta(archived_t))
    rows = []
    for h in steps:
        t, u, info = solved[h]
        daily = u[np.rint(days/h).astype(int)]
        for n, comp in enumerate(COMP):
            row = dict(h=h, reference_h=.0025, compartment=comp,
                       **metrics(daily[:, n], exact_daily[:, n]),
                       min_compartment=float(u[:, n].min()),
                       **info)
            if comp in "IR":
                row["rmse_noise_units"] = float(np.sqrt(np.mean(((daily[1:,n]-exact_daily[1:,n])/noise[1:, n-2])**2)))
            earlier = next((q for q in rows if q["h"] == 2*h and q["compartment"] == comp), None)
            observed_orders(row, earlier)
            rows.append(row)
    # EqWeight can be given a row-specific order by passing one new step at a time.
    # This adapts its fixed-future-order interface for a synthetic prescribed alpha path.
    t = solved[.25][0]
    fixed_l1 = np.empty_like(solved[.25][1])
    fixed_l1[0] = config["initial"]
    sigma, gamma_rate = config["sigma"], config["gamma"]
    a = syn.true_alpha("D2", t)
    b = syn.true_beta(t)
    for n in range(1, len(t)):
        states, _, failed = solver.advance(fixed_l1[None, :n], a[n:n+1], b[None,n:n+1],
                                            sigma, gamma_rate, .25)
        if failed:
            raise RuntimeError(failed)
        fixed_l1[n] = states[0,0]
    euler = []
    for h in STEPS:
        t0, truth, _ = syn.trajectory("D0", h, config)
        initial = np.asarray(config["initial"])[None,None,:]
        beta = syn.true_beta(t0[1:])[None,:]
        u, _, failed = solver.advance(initial, np.ones(1), beta, sigma, gamma_rate, h, integer=True)
        frac, _, failed_frac = solver.advance(initial, np.ones(1), beta, sigma, gamma_rate, h)
        if failed or failed_frac:
            raise RuntimeError((failed, failed_frac))
        adj = np.concatenate((initial[0], u[0]))
        equation = (adj[1:]-adj[:-1])/h-solver.rhs(adj[1:], beta.ravel(), sigma, gamma_rate)
        euler.append(dict(h=h, **metrics(u[0], truth[1:]), max_equation_error=float(np.abs(equation).max()),
                          exact_one_l1_vs_implicit_euler=float(np.max(np.abs(frac-u)))))
    save_csv(out, "seir_grid_refinement.csv", rows)
    save_csv(out, "euler_limit.csv", euler)
    archive_error = metrics(solved[archived_step][1], archived_u)
    return rows, solved, fixed_l1, dict(archived_step=archived_step, repeat_archive=archive_error,
            eqweight_vs_stage2_at_h025=metrics(fixed_l1, solved[.25][1]), euler=euler)


def memory(out, config, syn, solver, solved):
    sigma, gamma_rate = config["sigma"], config["gamma"]
    h = .25
    t = solved[h][0]
    b = syn.true_beta(t)
    u0 = np.asarray(config["initial"])[None,None,:]
    rows, plot = [], {}
    for mode in ("constant_0.8", "D2_then_frozen"):
        for cutoff in (43, 63, 83):
            n = round(cutoff/h)
            a = np.array([.8]) if mode == "constant_0.8" else syn.true_alpha("D2", t[n:n+1])
            length = round(14/h)
            if mode == "constant_0.8":
                coarse, _, failed = solver.advance(u0, a, b[None,1:n+length+1], sigma, gamma_rate, h)
                if failed:
                    raise RuntimeError(failed)
                full = np.concatenate((u0, coarse), axis=1)
                prefix = full[:, :n+1]
                baseline = full[:, n+1:]
            else:
                # D2 prefix from the official generator. A uses the official EqWeight
                # row functions continuously on the growing array; B calls advance.
                prefix = solved[h][1][None,:n+1].copy()
                full = np.concatenate((prefix, np.zeros((1,length,4))), axis=1)
                lag = solver.l1_kernel(a, full.shape[1])
                w = np.exp(-a*np.log(h)-gammaln(2-a))
                for j in range(n+1, full.shape[1]):
                    state, _, _, valid = solver.implicit_step(solver.history_base(full[:,:j], lag),
                                                              w, b[j:j+1], sigma, gamma_rate)
                    if not valid.all():
                        raise RuntimeError("continuous D2 extension failed")
                    full[:, j] = state
                baseline = full[:,n+1:]
            comparisons = {"resume_full": prefix, "restart_last_state_only": prefix[:,-1:]}
            for label, history in comparisons.items():
                u, its, failed = solver.advance(history, a, b[None,n+1:n+length+1], sigma, gamma_rate, h)
                if failed:
                    raise RuntimeError(failed)
                for k, comp in enumerate(COMP):
                    rows.append(dict(mode=mode, cutoff_day=cutoff, alpha=float(a[0]), h=h,
                                comparison=label, compartment=comp, **metrics(u[0,:,k], baseline[0,:,k]),
                                solver_failures=len(failed), max_newton=int(its.max())))
                if mode == "D2_then_frozen" and cutoff == 63:
                    plot[label] = u[0]
                    plot["continuous"] = baseline[0]
                    plot["time"] = t[n+1:n+length+1]
    save_csv(out, "history_continuation.csv", rows)
    return rows, plot


def plots(out, analytic, curves, forward_rows, solved, memory_plot):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})
    palette = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#6A4C93"]

    def save(fig, name):
        fig.savefig(out/(name+".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out/(name+".pdf"), bbox_inches="tight")
        plt.close(fig)

    def labels(ax, x, y, title):
        ax.set(xlabel=x, ylabel=y, title=title)
        ax.grid(alpha=.2)

    fig, axes = plt.subplots(1, 2, figsize=(8,3.15), constrained_layout=True)
    for ax, p, title in zip(axes, (2.,.8), ("Smooth power, p = 2", "Weak initial singularity, p = 0.8")):
        domain = "all_native" if p == 2 else "common_daily"
        for i, a in enumerate(ORDERS):
            rows = [r for r in analytic if r["kernel"]=="Stage2" and r["alpha"]==a and
                    r["power"]==p and r["domain"]==domain]
            ax.loglog([r["h"] for r in rows], [r["rmse"] for r in rows], "o-",
                      color=palette[i], label=f"alpha = {a}" if a != "D2" else "D2 variable order")
        if p == .8:
            rows = [r for r in analytic if r["kernel"]=="Stage2" and r["alpha"]=="D2" and r["power"]==.8
                    and r["domain"]=="first_node"]
            ax.loglog([r["h"] for r in rows], [r["rmse"] for r in rows], "s--", color="#444444", label="D2 first node")
        labels(ax,"Step (day)","Derivative RMSE","(a) "+title if p == 2 else "(b) "+title)
        from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
        ax.xaxis.set_major_locator(FixedLocator(sorted(STEPS)))
        ax.xaxis.set_major_formatter(FixedFormatter(["0.125", "0.25", "0.5", "1"]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(frameon=False, fontsize=7)
    save(fig, "Fig1_L1_convergence")

    t, value, exact, order = curves["manufactured"]
    fig, axes = plt.subplots(2, 1, figsize=(6.6,4.6), sharex=True, constrained_layout=True)
    axes[0].plot(t, exact[:,1], color="#222222", label="Analytic")
    axes[0].plot(t[::12], value[::12,1], "o", mfc="white", color=palette[0], ms=3, label="Formal L1")
    axes[0].legend(frameon=False)
    labels(axes[0],"","Caputo derivative","(a) D2 order, p = 2, step = 0.25 day")
    axes[1].plot(t, value[:,1]-exact[:,1], color=palette[0])
    labels(axes[1],"Time (day)","L1 minus analytic","(b) Signed derivative error")
    save(fig,"Fig2_D2_Caputo_exact")

    fig, axes = plt.subplots(2, 2, figsize=(8,5.2), constrained_layout=True)
    for k, ax in enumerate(axes.flat):
        t, u, _ = solved[.0025]
        ax.plot(t, u[:,k], color="#222222", lw=1.2, label="Reference (0.0025 d)")
        for idx,h in enumerate((1,.25,.125)):
            t, u, _ = solved[h]
            ax.plot(t, u[:,k], ls=["--","-.",":"][idx], color=palette[idx], label=f"{h:g} d")
        labels(ax,"Time (day)","Population fraction",f"({chr(97+k)}) {COMP[k]}")
    axes[0,0].legend(frameon=False, fontsize=7)
    save(fig, "Fig3_D2_SEIR_refinement")

    t = memory_plot["time"]
    fig, axes = plt.subplots(2, 2, figsize=(8,5.2), constrained_layout=True)
    for k, ax in enumerate(axes.flat):
        ax.plot(t, memory_plot["continuous"][:,k], color="#222222", label="Continuous")
        ax.plot(t[::4], memory_plot["resume_full"][::4,k], "o", ms=3, mfc="white", color=palette[0], label="Resume with history")
        ax.plot(t, memory_plot["restart_last_state_only"][:,k], "--", color=palette[3], label="Restart at cutoff")
        labels(ax,"Time (day)","Population fraction",f"({chr(97+k)}) {COMP[k]}")
    axes[0,0].legend(frameon=False, fontsize=7)
    save(fig,"Fig4_Stage5_history_continuation")


def main():
    parser = argparse.ArgumentParser(description="Read-only numerical verification of SCI2")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    protected = {
        "Stage1_Synthetic_BPINN_V5", "Stage2_Cross_Identification",
        "Revision_Stage3_EqWeight", "Revision_Stage4_EqWeight",
        "Stage5_Rolling_Probabilistic_Forecasting", "Supporting_Analysis",
        "Revision_Dynamics_Diagnostics", "Revision_Forecast_Evaluation",
        "Revision_Grid_Refinement", "Revision_Noise_Robustness",
        "Revision_Observation_Identifiability", "Revision_Prior_Posterior_Alpha",
        "data", "docs", "scripts", "tests",
    }
    revision = root/"Revision_L1_Verification"
    if out == root or out == revision or (
        root in out.parents and out.relative_to(root).parts[0] in protected
    ):
        raise ValueError("Use a dedicated output directory such as runs/l1 or outside the package root")
    out.mkdir(parents=True, exist_ok=True)
    config, caputo, syn, solver, klasses, sources = setup(root)
    before = {str(p.relative_to(root)): sha(p) for p in sources}
    analytic, limits, parity, curves = manufactured(out, config, caputo, syn, solver, klasses)
    print("Analytic checks finished", flush=True)
    forward_rows, solved, _, info = forward(out, root, config, syn, solver)
    histories, memory_plot = memory(out, config, syn, solver, solved)
    plots(out, analytic, curves, forward_rows, solved, memory_plot)
    assert before == {str(p.relative_to(root)): sha(p) for p in sources}
    info.update(sources_sha256=before, python=sys.version, numpy=np.__version__, torch=torch.__version__,
                scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    (out/"run_metadata.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print("Done", out, flush=True)


if __name__ == "__main__":
    main()

