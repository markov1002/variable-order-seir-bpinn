import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .io import DATASETS, MODELS, write_json
from .metrics import COMPARTMENTS


COLORS = {"True": "#202020", "M0": "#0072B2", "M1": "#D55E00", "M2": "#008A69"}
STYLES = {"M0": "-", "M1": "--", "M2": "-."}
D_COLORS = dict(zip(DATASETS, ("#0072B2", "#D55E00", "#008A69")))


def base_axis(ax, ylabel=None, xlabel=None):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(alpha=0.22, linewidth=0.5)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def curve(ax, t, value, label, model=None):
    name = model or label
    ax.plot(t, value, label=label, color=COLORS[name], linestyle=STYLES.get(name, ":"),
            linewidth=1.55, zorder=4 if name == "True" else 3)


def show_time(ax, end):
    ax.set_xlim(0, end)
    ax.set_xticks(np.arange(0, end + 1, 30))


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=310, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_all(destination, t, truth, results, summaries):
    folder = destination / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    font = "Times New Roman" if "Times New Roman" in installed else "DejaVu Serif"
    plt.rcParams.update({"font.family": font, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    write_json(destination / "figure_metadata.json", {"font": font, "png_dpi": 310,
               "figure_formats": ["png", "pdf"], "source_values": "figure_data/*.csv",
               "observation_marker": "Open gray circles in Figure 6 are noisy daily observations."})
    end = t[-1]

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.1), layout="constrained")
    for dataset in DATASETS:
        axes[0, 0].plot(t, truth[dataset]["alpha"], label=dataset, color=D_COLORS[dataset])
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_ylim(0.5, 1.03)
    axes[0, 1].plot(t, truth["D0"]["beta"], color=COLORS["True"])
    axes[0, 1].set_ylim(bottom=0)
    for ax, label in zip(axes.ravel(), ("Order α", "Transmission rate β", *COMPARTMENTS)):
        base_axis(ax, label, "Time (days)" if ax in axes[1] else None)
        show_time(ax, end)
    for k, ax in enumerate(axes.ravel()[2:]):
        for dataset in DATASETS:
            ax.plot(t, truth[dataset]["state"][:, k], color=D_COLORS[dataset])
        ax.set_ylim(bottom=0, top=1.03 if k == 0 else None)
    save(fig, folder / "01_true_dynamics")

    upper = max(max(out["beta"].max() for out in results.values()), truth["D0"]["beta"].max()) * 1.05
    for number, parameter, label, limits in ((2, "alpha", "Order α", (0.49, 1.025)), (3, "beta", "Transmission rate β", (0, upper))):
        fig, axes = plt.subplots(3, 3, figsize=(10.6, 8.1), sharex=True, sharey=True, layout="constrained")
        for row, dataset in enumerate(DATASETS):
            for column, model in enumerate(MODELS):
                ax = axes[row, column]
                ax.set_title(f"{dataset} / {model}")
                curve(ax, t, truth[dataset][parameter], "True")
                curve(ax, t, results[f"{dataset}_{model}"][parameter], "Inferred", model)
                base_axis(ax, label if column == 0 else None, "Time (days)" if row == 2 else None)
                show_time(ax, end)
                ax.set_ylim(limits)
                ax.legend(frameon=False, loc="best")
        save(fig, folder / f"0{number}_{parameter}_grid")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.35), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.08)
    for column, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        ax.set_title(dataset)
        curve(ax, t, truth[dataset]["beta"], "True")
        for model in MODELS:
            curve(ax, t, results[f"{dataset}_{model}"]["beta"], model)
        base_axis(ax, "Transmission rate β" if column == 0 else None, "Time (days)")
        show_time(ax, end)
        ax.set_ylim(0, upper)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
    save(fig, folder / "04_beta_by_dataset")

    for number, columns in ((5, (0, 1)), (6, (2, 3))):
        fig, axes = plt.subplots(3, 2, figsize=(9.4, 8.0), sharex=True, sharey="col", layout="constrained")
        if number == 6:
            fig.supxlabel("Open circles indicate noisy daily observations", fontsize=10)
        for row, dataset in enumerate(DATASETS):
            for column, index in enumerate(columns):
                ax = axes[row, column]
                ax.set_title(f"{dataset} / {COMPARTMENTS[index]}")
                curve(ax, t, truth[dataset]["state"][:, index], "True")
                for model in MODELS:
                    curve(ax, t, results[f"{dataset}_{model}"]["state"][:, index], model)
                if number == 6:
                    ax.scatter(truth[dataset]["daily_time"], truth[dataset]["observed_ir"][:, index - 2],
                               s=11, facecolors="none", edgecolors="#777777", linewidth=0.55, zorder=2)
                base_axis(ax, "Population fraction", "Time (days)" if row == 2 else None)
                show_time(ax, end)
                ax.set_ylim(bottom=0, top=1.025 if index == 0 else None)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
        save(fig, folder / ("05_latent_states" if number == 5 else "06_observed_states"))

    for number, key in ((7, "alpha"), (8, "beta")):
        matrix = np.array([[summaries[f"{dataset}_{model}"][f"{key}_rmse"] for model in MODELS] for dataset in DATASETS])
        fig, ax = plt.subplots(figsize=(5.0, 3.8), layout="constrained")
        image = ax.imshow(matrix, vmin=0, cmap="Blues", aspect="equal")
        ax.set_xticks(range(3), MODELS)
        ax.set_yticks(range(3), DATASETS)
        ax.set_xlabel("Inversion model")
        ax.set_ylabel("Data mechanism")
        for row, col in np.ndindex(matrix.shape):
            ax.text(col, row, f"{matrix[row, col]:.4f}", ha="center", va="center",
                    color="white" if image.norm(matrix[row, col]) > 0.57 else "black")
        fig.colorbar(image, ax=ax, label=f"{'α' if key == 'alpha' else 'β'} RMSE")
        save(fig, folder / f"0{number}_{key}_rmse")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.75), sharey=True, layout="constrained")
    markers = dict(zip(DATASETS, ("o", "s", "^")))
    for ax, name in zip(axes, ("I", "R")):
        for key, stats in summaries.items():
            dataset, model = key.split("_")
            ax.scatter(stats[f"{name}_rmse"], stats["beta_rmse"], color=COLORS[model], marker=markers[dataset], s=42)
        base_axis(ax, "β RMSE" if name == "I" else None, f"{name} RMSE vs. noiseless state")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
    symbols = [plt.Line2D([], [], marker=markers[data], linestyle="none", color="#555555", label=data) for data in DATASETS]
    hues = [plt.Line2D([], [], marker="o", linestyle="none", color=COLORS[model], label=model) for model in MODELS]
    fig.legend(handles=symbols + hues, loc="outside upper center", ncols=6, frameon=False)
    save(fig, folder / "09_state_vs_beta_rmse")
