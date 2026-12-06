import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

from .formal_training import OUT, REPEATS
from .io import DATASETS, MODELS, write_csv, write_json
from .metrics import COMPARTMENTS
from .visualization import base_axis, save


COLORS = {"M0": "#0072B2", "M1": "#D55E00", "M2": "#008A69", "True": "#222222", "M0_BDF": "#8A5196"}
MODEL_LINES = {"M0": "-", "M1": "--", "M2": "-.", "True": ":", "M0_BDF": (0, (3, 1, 1, 1))}
SEED_COLORS = dict(zip(REPEATS, ("#0072B2", "#D55E00", "#008A69")))
SEED_LINES = dict(zip(REPEATS, ("-", "--", "-.")))
NAMES = dict(zip(REPEATS, ("Repeat 1", "Repeat 2", "Repeat 3")))
SYMBOLS = dict(zip(DATASETS, ("o", "s", "^")))
LABELS = {"alpha": "Order α", "beta": "Transmission rate β"}


def axis_time(ax, upper=120):
    ax.set_xlim(0, upper)
    ax.set_xticks(np.arange(0, upper + 1, 5 if upper == 20 else 30))


def legend(fig, ax, n):
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=n, frameon=False)


def primary_line(ax, t, values, key, label=None):
    ax.plot(t, values, color=COLORS[key], linestyle=MODEL_LINES[key], linewidth=1.4,
            label=label or key, zorder=5 if key == "True" else 3)


def seed_curves(ax, time, parameter, data, model, prediction, truth, upper):
    chosen = time <= upper
    primary_line(ax, time[chosen], truth["repeat1", data][parameter][chosen], "True")
    for group in REPEATS:
        values = prediction[group, data, model][parameter]
        ax.plot(time[chosen], values[chosen], color=SEED_COLORS[group], linestyle=SEED_LINES[group], linewidth=1.35, label=NAMES[group])
    axis_time(ax, upper)


def plot(time, prediction, truth, control, summary, means, decisions, confusion):
    out = OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    font = "Times New Roman" if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist) else "DejaVu Serif"
    plt.rcParams.update({"font.family": font, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    write_json(OUT / "figure_metadata.json", {"font": font, "png_dpi": 310, "formats": ["png", "pdf"],
               "state_band": "mean plus/minus sample standard deviation across three paired repetitions",
               "alpha_beta_curves": "all three repetitions shown", "source": "figure_data/"})
    mean = {(r["data"], r["model"], r["metric"]): r["mean"] for r in means}
    heatmap_rows = []
    for number, param in ((1, "alpha"), (2, "beta")):
        grid = np.array([[mean[d, m, f"{param}_rmse"] for m in MODELS] for d in DATASETS])
        fig, ax = plt.subplots(figsize=(5.0, 3.9), layout="constrained")
        image = ax.imshow(grid, vmin=0, cmap="Blues", aspect="equal")
        ax.set_xticks(range(3), MODELS)
        ax.set_yticks(range(3), DATASETS)
        ax.set_xlabel("Inversion model")
        ax.set_ylabel("Data mechanism")
        for i, j in np.ndindex(grid.shape):
            value = grid[i, j]
            ax.text(j, i, f"{value:.2g}" if value < 0.001 else f"{value:.4f}", va="center", ha="center",
                    color="white" if image.norm(value) > 0.58 else "black")
            heatmap_rows.append({"data": DATASETS[i], "model": MODELS[j], "parameter": param, "mean_rmse": value})
        fig.colorbar(image, ax=ax, label=f"Mean {'α' if param == 'alpha' else 'β'} RMSE")
        save(fig, out / f"0{number}_{param}_mean_rmse")
    write_csv(OUT / "figure_data" / "heatmap_means.csv", heatmap_rows)

    upper_beta = 1.05 * max(entry["beta"].max() for entry in (*prediction.values(), *control.values()))
    ylims = {"alpha": (0.49, 1.025), "beta": (0, upper_beta)}
    for number, param in ((3, "alpha"), (4, "beta")):
        fig, axes = plt.subplots(3, 3, sharex=True, sharey=True, figsize=(10.8, 8.1), layout="constrained")
        for i, data in enumerate(DATASETS):
            for j, model in enumerate(MODELS):
                ax = axes[i, j]
                ax.set_title(f"{data} / {model}")
                seed_curves(ax, time, param, data, model, prediction, truth, 120)
                ax.set_ylim(ylims[param])
                base_axis(ax, LABELS[param] if j == 0 else None, "Time (days)" if i == 2 else None)
        legend(fig, axes[0, 0], 4)
        save(fig, out / f"0{number}_{param}_three_repeats")

    fig, axes = plt.subplots(3, 4, sharex=True, sharey="col", figsize=(13, 7.8), layout="constrained")
    fig.supxlabel("Bands show ±1 sample SD across repeats. Open circles show noisy observations.", fontsize=10)
    state_bands = []
    state_ceiling = np.zeros(4)
    for i, data in enumerate(DATASETS):
        for j, name in enumerate(COMPARTMENTS):
            ax = axes[i, j]
            ax.set_title(f"{data} / {name}")
            primary_line(ax, time, truth["repeat1", data]["state"][:, j], "True")
            for model in MODELS:
                values = np.array([prediction[rep, data, model]["state"][:, j] for rep in REPEATS])
                avg, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                state_ceiling[j] = max(state_ceiling[j], float((avg + sd).max()), float(truth["repeat1", data]["state"][:, j].max()))
                primary_line(ax, time, avg, model)
                ax.fill_between(time, avg - sd, avg + sd, color=COLORS[model], lw=0, alpha=0.12, zorder=2)
                state_bands.extend({"data": data, "model": model, "compartment": name, "time": t, "mean": v, "sample_sd": s}
                                   for t, v, s in zip(time, avg, sd))
            if j >= 2:
                for rep in REPEATS:
                    y = truth[rep, data]
                    state_ceiling[j] = max(state_ceiling[j], float(y["observed_ir"][:, j-2].max()))
                    ax.scatter(y["daily_time"], y["observed_ir"][:, j-2], facecolors="none", edgecolors="#666666",
                               alpha=0.20, s=9, linewidth=0.55, zorder=1)
            axis_time(ax)
            base_axis(ax, "Population fraction" if j == 0 else None, "Time (days)" if i == 2 else None)
    for j, ax in enumerate(axes[0]):
        ax.set_ylim(0, 1.025 if j == 0 else 1.045 * state_ceiling[j])
    legend(fig, axes[0, 0], 4)
    save(fig, out / "05_state_comparison")
    write_csv(OUT / "figure_data" / "state_mean_and_sd.csv", state_bands)

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.4, 4), layout="constrained")
    scatter = []
    for row in summary:
        obs = np.hypot(row["I_obs_rmse"], row["R_obs_rmse"]) / np.sqrt(2)
        latent = np.hypot(row["S_rmse"], row["E_rmse"]) / np.sqrt(2)
        scatter.append({"repeat": row["repeat"], "data": row["data"], "model": row["model"], "beta_rmse": row["beta_rmse"],
                        "joint_daily_IR_fitting_rmse": obs, "joint_latent_SE_rmse": latent})
        for ax, value in zip(axes, (obs, latent)):
            ax.scatter(value, row["beta_rmse"], marker=SYMBOLS[row["data"]], color=COLORS[row["model"]],
                       s=42, alpha=0.75, edgecolors="white", linewidth=0.35)
    for j, (ax, label) in enumerate(zip(axes, ("Joint I/R observation RMSE", "Joint S/E latent-state RMSE"))):
        base_axis(ax, "β RMSE" if j == 0 else None, label)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        ax.set(xlim=(0, None), ylim=(0, None))
    shapes = [Line2D([], [], marker=SYMBOLS[data], linestyle="none", color="#555555", label=data) for data in DATASETS]
    hues = [Line2D([], [], marker="o", linestyle="none", color=COLORS[model], label=model) for model in MODELS]
    fig.legend(handles=shapes + hues, loc="outside upper center", ncols=6, frameon=False)
    save(fig, out / "06_state_vs_beta_rmse")
    write_csv(OUT / "figure_data" / "state_vs_beta.csv", scatter)

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.9), layout="constrained")
    pastel = ListedColormap(["#d5e8f3", "#f8e1d0", "#d3ede3"])
    for col, criterion in enumerate(("AIC", "BIC")):
        matrix = {(r["data"], r["chosen_model"]): r["count"] for r in confusion if r["criterion"] == criterion and r["scope"] == "formal"}
        table = np.array([[matrix[d, m] for m in MODELS] for d in DATASETS])
        ax = axes[0, col]
        ax.set_title(f"{criterion}-type confusion")
        ax.imshow(table, vmin=0, vmax=3, cmap="Blues", aspect="equal")
        ax.set_xticks(range(3), MODELS)
        ax.set_yticks(range(3), DATASETS)
        ax.set_xlabel("Selected model")
        if col == 0:
            ax.set_ylabel("Data mechanism")
        for i, j in np.ndindex(table.shape):
            ax.text(j, i, f"{table[i, j]}", va="center", ha="center", color="white" if table[i, j] >= 2 else "black")
        ax = axes[1, col]
        chosen = {(r["repeat"], r["data"]): r for r in decisions if r["criterion"] == criterion and r["repeat"] in REPEATS}
        classes = np.array([[MODELS.index(chosen[repeat, data]["chosen_model"]) for data in DATASETS] for repeat in REPEATS])
        ax.imshow(classes, vmin=0, vmax=2, cmap=pastel, aspect="auto")
        ax.set_title(f"{criterion}-type choices and score margins")
        ax.set_xticks(range(3), DATASETS)
        ax.set_yticks(range(3), tuple(NAMES.values()))
        for i, j in np.ndindex(classes.shape):
            r = chosen[tuple(REPEATS)[i], DATASETS[j]]
            ax.text(j, i, f"{r['chosen_model']}\nΔ {r['margin_to_second']:.2f}", ha="center", va="center", fontsize=9)
    save(fig, out / "07_information_criterion_selection")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharey=True, layout="constrained")
    for j, (ax, upper) in enumerate(zip(axes, (120, 20))):
        selected = time <= upper
        for model, label in (("True", "True"), ("M0", "M0 AD"), ("M0_BDF", "M0 BDF"), ("M1", "M1 L1"), ("M2", "M2 L1")):
            primary_line(ax, time[selected], control[model]["beta"][selected], model, label)
        ax.set_title("Full interval" if upper == 120 else "First 20 days")
        axis_time(ax, upper)
        ax.set_ylim(ylims["beta"])
        base_axis(ax, LABELS["beta"] if j == 0 else None, "Time (days)")
    legend(fig, axes[0], 5)
    save(fig, out / "08_D0_operator_control_beta")

    fig, axes = plt.subplots(2, 3, sharex=True, sharey="row", figsize=(10.8, 5.9), layout="constrained")
    for i, param in enumerate(("alpha", "beta")):
        for j, data in enumerate(DATASETS):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f"{data} / M2")
            seed_curves(ax, time, param, data, "M2", prediction, truth, 20)
            ax.set_ylim(ylims[param])
            base_axis(ax, LABELS[param] if j == 0 else None, "Time (days)" if i == 1 else None)
    legend(fig, axes[0, 0], 4)
    save(fig, out / "09_M2_early_alpha_beta")
