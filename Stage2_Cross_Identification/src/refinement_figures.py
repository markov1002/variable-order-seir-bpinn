import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .io import DATASETS, EXPERIMENTS, MODELS, write_csv, write_json
from .metrics import COMPARTMENTS
from .refinement import OUT
from .refinement_analysis import NESTED_KEYS, read_rows
from .visualization import base_axis, save


STYLES = {"True": ("#222222", ":"), "Original": ("#D55E00", "--"),
          "Refined": ("#0072B2", "-"), "A continuation": ("#0072B2", "-"),
          "Mapped M1": ("#777777", (0, (1, 2))), "Nested M2": ("#008A69", "-.")}
OPT_COLORS = ("#222222", "#D55E00", "#0072B2", "#008A69")
OPT_METHODS = ("Continuous", "Backward", "L1_0.99981", "L1_0.999999")
OPT_LABELS = ("Continuous", "Backward", "L1 α=0.99981", "L1 α=0.999999")
OPT_LINES = (":", "--", "-", "-.")
STEP_SIZES = (0.25, 0.125, 0.0625)
LABELS = {"alpha": "Order α", "beta": "Transmission rate β"}


def line(ax, t, x, version, style=None):
    color, ls = STYLES[style or version]
    ax.plot(t, x, color=color, linestyle=ls, linewidth=1.45, label=version,
            zorder=5 if version == "True" else 3)


def legend(fig, ax, columns):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=columns, frameon=False)


def window(ax, upper):
    ax.set_xlim(0, upper)
    ax.set_xticks(np.arange(0, upper + 1, 10 if upper == 30 else 30))


def plot(results, summaries, history):
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = "Times New Roman" if "Times New Roman" in installed else "DejaVu Serif"
    plt.rcParams.update({"font.family": font, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    write_json(OUT / "figure_metadata.json", {"font": font, "dpi": 310, "formats": ["png", "pdf"],
                                               "curve_data": "figure_data/", "operator_error_plot_floor": 1e-12})
    max_beta = 1.05 * max(curves["beta"].max() for record in results.values() for curves in record["cases"].values())
    matched = [results[f"{dataset}_M2"] for dataset in DATASETS]
    for number, p in ((1, "alpha"), (2, "beta")):
        fig, axes = plt.subplots(3, 3, figsize=(10.6, 8.0), sharex=True, sharey=True, layout="constrained")
        for i, key in enumerate(EXPERIMENTS):
            row, col = divmod(i, 3)
            ax = axes[row, col]
            record = results[key]
            ax.set_title(key.replace("_", " / "))
            for version, pred in record["cases"].items():
                line(ax, record["time"], pred[p], version)
            base_axis(ax, LABELS[p] if col == 0 else None, "Time (days)" if row == 2 else None)
            window(ax, 120)
            ax.set_ylim((0.49, 1.025) if p == "alpha" else (0, max_beta))
        legend(fig, axes[0, 0], 3)
        save(fig, folder / f"0{number}_{p}_before_after")

    for number, p in ((3, "alpha"), (4, "beta")):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.65), sharex=True, sharey=True, layout="constrained")
        for i, (ax, record, dataset) in enumerate(zip(axes, matched, DATASETS)):
            t = record["time"]
            early = t <= 30
            ax.set_title(f"{dataset} / M2")
            for version, pred in record["cases"].items():
                line(ax, t[early], pred[p][early], version)
            base_axis(ax, LABELS[p] if i == 0 else None, "Time (days)")
            window(ax, 30)
            ax.set_ylim((0.49, 1.025) if p == "alpha" else (0, max_beta))
        legend(fig, axes[0], 3)
        save(fig, folder / f"0{number}_M2_early_{p}")

    if all(key in results for key in NESTED_KEYS):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharex="col", layout="constrained")
        for row, key in enumerate(NESTED_KEYS):
            out = results[key]
            for col, (p, upper) in enumerate((("alpha", 120), ("beta", 120), ("alpha", 30), ("beta", 30))):
                ax = axes[row, col]
                ax.set_title(f"{key[:2]} / M2 · {upper} days")
                early = out["time"] <= upper
                for version in ("True", "Original", "A continuation", "Mapped M1", "Refined"):
                    label = "Nested M2" if version == "Refined" else version
                    line(ax, out["time"][early], out["cases"][version][p][early], label)
                base_axis(ax, LABELS[p], "Time (days)" if row == 1 else None)
                window(ax, upper)
                ax.set_ylim((0.49, 1.025) if p == "alpha" else (0, max_beta))
        legend(fig, axes[0, 0], 5)
        save(fig, folder / "05_nested_M2_early_parameters")

    fig, axes = plt.subplots(3, 3, figsize=(10.6, 8.2), sharex=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.07, hspace=0.06)
    hist = {key: [] for key in EXPERIMENTS}
    for row in history:
        if row["experiment"] in hist:
            hist[row["experiment"]].append((int(row["step"]), float(row["total"])))
    for i, (key, ax) in enumerate(zip(EXPERIMENTS, axes.ravel())):
        items = np.asarray(hist[key])
        ax.plot(items[:, 0], items[:, 1], color="#0072B2", linewidth=1.2)
        ax.axvline(2000, color="#777777", linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_xticks(range(0, 10001, 2000))
        ax.set_title(key.replace("_", " / "))
        base_axis(ax, "Total objective" if i % 3 == 0 else None, "L-BFGS iteration" if i >= 6 else None)
    save(fig, folder / "06_lbfgs_objective_history")

    rows = {row["experiment"]: row for row in summaries if row["comparison"] == "A_vs_original"}
    heatmap = []
    for number, param in ((7, "alpha"), (8, "beta")):
        grids = [np.array([[rows[f"{data}_{model}"][f"{param}_rmse_{version}"] for model in MODELS] for data in DATASETS])
                 for version in ("before", "after")]
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.9), sharey=True, layout="constrained")
        maximum = max(g.max() for g in grids)
        for version, ax, grid in zip(("Original", "Refined"), axes, grids):
            ax.set_title(version)
            img = ax.imshow(grid, cmap="Blues", vmin=0, vmax=maximum, aspect="equal")
            ax.set_xticks(range(3), MODELS)
            ax.set_yticks(range(3), DATASETS)
            ax.set_xlabel("Inversion model")
            for i, j in np.ndindex(grid.shape):
                value = grid[i, j]
                label = f"{value:.2g}" if value < 0.001 else f"{value:.4f}"
                ax.text(j, i, label, ha="center", va="center",
                        color="white" if img.norm(value) > 0.57 else "black")
                heatmap.append({"parameter": param, "version": version, "data": DATASETS[i], "model": MODELS[j], "rmse": value})
        axes[0].set_ylabel("Data mechanism")
        fig.colorbar(img, ax=axes, label=f"{'α' if param == 'alpha' else 'β'} RMSE")
        save(fig, folder / f"0{number}_{param}_rmse_heatmaps")
    write_csv(OUT / "figure_data" / "heatmap_values.csv", heatmap)

    data = read_rows(OUT / "figure_data" / "operator_derivative_curves.csv")
    groups = {}
    for row in data:
        key = float(row["step"]), row["method"], row["compartment"]
        groups.setdefault(key, []).append((float(row["time"]), float(row["absolute_error"])))
    fig, axes = plt.subplots(4, 3, figsize=(10.7, 9.5), sharex=True, sharey=True, layout="constrained")
    for i, name in enumerate(COMPARTMENTS):
        for j, step in enumerate(STEP_SIZES):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f"Step {step:g} days")
            for method, label, color, ls in zip(OPT_METHODS[1:], OPT_LABELS[1:], OPT_COLORS[1:], OPT_LINES[1:]):
                points = np.asarray(groups[step, method, name])
                ax.plot(points[:, 0], np.maximum(points[:, 1], 1e-12), color=color, linestyle=ls, label=label, linewidth=1.2)
            base_axis(ax, f"{name} absolute error" if j == 0 else None, "Time (days)" if i == 3 else None)
            window(ax, 120)
            ax.set_yscale("log")
    legend(fig, axes[0, 0], 3)
    save(fig, folder / "09_operator_derivative_error")

    rows = read_rows(OUT / "figure_data" / "operator_implied_beta.csv")
    groups = {}
    for row in rows:
        key = float(row["step"]), row["method"]
        groups.setdefault(key, []).append((float(row["time"]), float(row["implied_beta"]), float(row["error"])))
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex="row", sharey="row", layout="constrained")
    for col, step in enumerate(STEP_SIZES):
        for row, upper in ((0, 120), (1, 30)):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(f"Step {step:g} days")
            for method, label, color, ls in zip(OPT_METHODS, OPT_LABELS, OPT_COLORS, OPT_LINES):
                array = np.asarray(groups[step, method])
                time, implied, error = array[array[:, 0] <= upper].T
                ax.plot(time, implied if row == 0 else error, color=color, linestyle=ls, linewidth=1.4, label=label,
                        zorder=4 if method == "Continuous" else 3)
            if row == 0:
                ax.set_ylim(bottom=0)
            base_axis(ax, ("Implied β" if row == 0 else "Implied β error") if col == 0 else None, "Time (days)")
            window(ax, upper)
    legend(fig, axes[0, 0], 4)
    save(fig, folder / "10_operator_implied_beta")
