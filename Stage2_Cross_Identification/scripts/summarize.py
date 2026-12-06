import numpy as np

from src.io import DATA, DATASETS, EXPERIMENTS, MODELS, RESULTS, ROOT, atomic, digest, read_json, write_csv
from src.metrics import COMPARTMENTS, alpha_metrics, beta_metrics, rmse, state_diagnostics, state_metrics
from src.report import write_report
from src.visualization import plot_all


def archive(path):
    with np.load(path, allow_pickle=False) as contents:
        return dict(contents)


def load_dataset(dataset, t, manifest):
    paths = {scope: f"{scope}/{dataset}.npz" for scope in ("evaluation", "training")}
    for path in paths.values():
        if digest(DATA / path) != manifest["files"][path]:
            raise ValueError(f"Data checksum mismatch for {path}")
    raw = archive(DATA / paths["evaluation"])
    obs = archive(DATA / paths["training"])
    obs_idx = np.searchsorted(t, obs["time"])
    sample = np.rint(t / float(raw["step"])).astype(int)
    if not np.allclose(t, raw["time"][sample], rtol=0, atol=1e-12) or not np.array_equal(t[obs_idx], obs["time"]):
        raise ValueError("Evaluation grid is not nested in the frozen truth grid")
    return {name: raw[name][sample] for name in ("state", "alpha", "beta")} | {
        "daily_time": obs["time"], "observed_ir": obs["observed_ir"], "obs_idx": obs_idx,
    }


def verify_prediction(key, data, prediction, t, config, diagnostic):
    if not np.array_equal(prediction["time"], t) or not np.array_equal(prediction["residual_time"], t[1:]):
        raise ValueError(f"Mismatched grid for {key}")
    expected_shapes = {"state": (len(t), 4), "residual": (len(t) - 1, 4), "alpha": t.shape, "beta": t.shape}
    for name, shape in expected_shapes.items():
        if prediction[name].shape != shape or prediction[name].dtype != np.float64 or not np.isfinite(prediction[name]).all():
            raise ValueError(f"Invalid numeric array {key}/{name}")
    scale = config["noise"] * np.maximum(abs(data["observed_ir"]), config["observation_floor"])
    obs = float(np.mean(((prediction["state"][data["obs_idx"], 2:] - data["observed_ir"]) / scale)**2))
    phys = float(np.mean((prediction["residual"] / (config["residual_reference"] * config["sigma_f"]))**2))
    total = obs + config["physics_weight"] * phys + diagnostic["final"]["reg"]
    if not np.allclose([obs, phys, total], [diagnostic["final"][name] for name in ("obs", "phys", "total")], rtol=1e-10, atol=1e-12):
        raise ValueError(f"Prediction losses disagree with final checkpoint for {key}")
    if prediction["beta"].min() <= 0:
        raise ValueError(f"Nonpositive beta for {key}")
    if key.endswith("M0"):
        if not np.all(prediction["alpha"] == 1):
            raise ValueError(f"Non-unit integer order for {key}")
    else:
        low, high = config["alpha_bounds"]
        if prediction["alpha"].min() < low - 1e-14 or prediction["alpha"].max() > high + 1e-14:
            raise ValueError(f"Order outside parameter bounds for {key}")
        if key.endswith("M1") and np.ptp(prediction["alpha"]) != 0:
            raise ValueError(f"Nonconstant M1 order for {key}")


def write_fairness(manifest, diagnostics, mathematical, initialization, config, truth):
    common_fields = ("config_sha256", "initial_sha256", "source_sha256", "device", "dtype", "threads", "torch_version")
    reference = diagnostics[EXPERIMENTS[0]]
    same_runtime = all(all(record[name] == reference[name] for name in common_fields) for record in diagnostics.values())
    same_obs = all(record["observation_sha256"] == manifest["files"][f"training/{record['data']}.npz"] for record in diagnostics.values())
    same_beta = all(np.array_equal(truth["D0"]["beta"], truth[data]["beta"]) for data in DATASETS)
    budget_match = all(record["adam_steps"] == sum(steps for steps, _ in config["adam_schedule"])
                       and record["lbfgs_iterations"] <= config["lbfgs"]["max_iter"] for record in diagnostics.values())
    selection = all(record["final"]["total"] <= record["adam_best"]["total"] + 1e-12
                    and record["final"]["total"] <= record["terminal"]["total"] + 1e-12 for record in diagnostics.values())
    if not all((same_runtime, same_obs, same_beta, budget_match, mathematical["passed"], initialization["passed"], selection)):
        raise ValueError("Fairness audit failed")
    body = f"""# 实验公平性审计

九组配置、训练源码、设备、PyTorch 版本、float64、每进程线程数与共同初始化的指纹一致。公共初始化指纹为 `{reference['initial_sha256']}`。各数据行共享同一份 I、R 日观测文件，其 SHA-256 与冻结清单一致。九组 Adam 均执行 19,000 步，L-BFGS 迭代数服从统一的 2,000 步上限。

| 审计项目 | 核验结果 |
| --- | --- |
| 固定动力学参数、初值、真实 β | σ、γ、N、时间尺度与初值来自同一配置。在 481 点评价网格上逐元素核对了三类真实 β |
| 观测噪声 | 仅 I、R，121 个日期，1% 配对高斯噪声，种子 2024，初始条件精确提供 |
| 网络和 β | 同一 1–32–32–4 Xavier 网络、门控和 20 系数三次样条，种子 0，公共参数和初始 β 曲线逐元素相等 |
| 损失和优化 | 同一观测尺度、0.0005 物理残差尺度、λ=40、β 平滑项、Adam 日程、强 Wolfe L-BFGS 与记录频率 |
| 评价 | 统一 481 点参数和无噪状态网格，I、R 观测误差在日网格计算，统一残差与误差定义 |
| 初始检查点与信息隔离 | 模型从新初始化。训练入口校验冻结观测文件哈希及两字段模式。验证程序主动用真值文件调用训练加载器并确认拒绝 |
| 检查点选择 | Adam 最低有限目标进入 L-BFGS。最终以训练目标的最低有限值选择，重新从保存曲线计算观测项和物理项核对 |

模型差异为阶数参数的维度、时间导数及 M2 的阶数二阶差分。M1 利用常系数 L1 核的平移不变性，用零填充 FFT 计算线性卷积。M2 按当前评价行计算同一 L1 公式。两个分支均使用完整历史，常数退化验证的最大绝对差为 {mathematical['constant_reduction_max_abs']:.3e}。

生成方法按真实机制选用 DOP853 或隐式 L1。在相同的训练预算内，实际强 Wolfe 函数评价数、停止原因和耗时允许随目标而变化。进程同时运行，耗时为各组经过的墙钟时间。
"""
    atomic(RESULTS / "experiment_fairness_audit.md", lambda path: path.write_text(body, encoding="utf-8"))


def summarize():
    config = read_json(RESULTS / "experiment_config.json")
    config_hash = digest(ROOT / "configs" / "experiment.json")
    if config != read_json(ROOT / "configs" / "experiment.json"):
        raise ValueError("Archived configuration differs from the experiment configuration")
    manifest = read_json(DATA / "frozen_manifest.json")
    mathematical = read_json(RESULTS / "mathematical_validation.json")
    init = read_json(RESULTS / "initialization_consistency.json")
    environment = read_json(RESULTS / "environment.json")
    h, end = config["physics_step"], config["end"]
    t = np.linspace(0, end, round(end / h) + 1)
    if config_hash != manifest["config_sha256"]:
        raise ValueError("Frozen data configuration differs")
    truth = {dataset: load_dataset(dataset, t, manifest) for dataset in DATASETS}
    results, summaries, diagnostics = {}, {}, {}
    alpha_rows, beta_rows, state_rows, residual_rows, diagnostic_rows, shape_rows = [], [], [], [], [], []
    parameter_plot, state_plot, obs_plot, residual_plot = [], [], [], []
    for dataset in DATASETS:
        data = truth[dataset]
        for index, time in enumerate(t):
            parameter_plot.append({"data": dataset, "curve": "True", "time": time, "alpha": data["alpha"][index], "beta": data["beta"][index]})
            state_plot.append({"data": dataset, "curve": "True", "time": time, **dict(zip(COMPARTMENTS, data["state"][index]))})
        for time, value in zip(data["daily_time"], data["observed_ir"]):
            obs_plot.append({"data": dataset, "time": time, "I": value[0], "R": value[1]})

    for key in EXPERIMENTS:
        dataset, model = key.split("_")
        directory = RESULTS / key
        for artifact in ("diagnostics.json", "adam.pt", "final.pt", "training_log.csv", "predictions.npz"):
            if not (directory / artifact).is_file():
                raise FileNotFoundError(f"Incomplete experiment {key}, missing {artifact}")
        diagnostic = read_json(directory / "diagnostics.json")
        if diagnostic["experiment"] != key or diagnostic["config_sha256"] != config_hash:
            raise ValueError(f"Checkpoint provenance mismatch for {key}")
        if not diagnostic["status"].startswith("completed_"):
            raise ValueError(f"Experiment {key} is incomplete")
        pred = archive(directory / "predictions.npz")
        data = truth[dataset]
        verify_prediction(key, data, pred, t, config, diagnostic)
        results[key], diagnostics[key] = pred, diagnostic
        info = {"experiment": key, "data": dataset, "model": model}
        alpha = alpha_metrics(t, pred["alpha"], data["alpha"])
        alpha.update(distance_to_one_mean=float(np.mean(np.abs(1 - pred["alpha"]))),
                     distance_to_upper_bound_mean=float(np.mean(np.abs(config["alpha_bounds"][1] - pred["alpha"]))) if model != "M0" else None,
                     fraction_within_0p001_of_one=float(np.mean(np.abs(1 - pred["alpha"]) <= 0.001)))
        beta = beta_metrics(t, pred["beta"], data["beta"])
        states = state_metrics(pred["state"], data["state"], data["observed_ir"], data["obs_idx"], config["population"])
        raw_residuals = {name: rmse(series) for name, series in zip(COMPARTMENTS, pred["residual"].T)}
        checks, shapes = state_diagnostics(t, pred["state"], data["state"], config["initial"])
        if checks["minimum_state"] < 0 or checks["mass_max_abs"] > 1e-12 or checks["initial_max_abs"] != 0:
            raise ValueError(f"State constraints fail for {key}")
        alpha_rows.append({**info, **alpha})
        beta_rows.append({**info, **beta})
        state_rows.extend({**info, **row} for row in states)
        shape_rows.extend({**info, **row} for row in shapes)
        residual_rows.extend({**info, "compartment": name, "raw_residual_rmse": value} for name, value in raw_residuals.items())
        diagnostic_rows.append({name: val for name, val in diagnostic.items() if not isinstance(val, dict)} |
                               {f"{block}_{name}": val for block in ("adam_best", "final", "terminal") for name, val in diagnostic[block].items()} |
                               {"raw_residual_rmse": rmse(pred["residual"]), **checks})
        summary = {**info, **{f"alpha_{name}": value for name, value in alpha.items()},
                   **{f"beta_{name}": value for name, value in beta.items()}, **checks,
                   "raw_residual_rmse": rmse(pred["residual"]), **{f"{name}_residual_rmse": value for name, value in raw_residuals.items()}}
        for row in states:
            name = row["compartment"] + ("_obs" if row["scope"] == "noisy_observation" else "")
            summary.update({f"{name}_rmse": row["rmse"], f"{name}_rmse_people": row["rmse_people"]})
        summaries[key] = summary
        for index, time in enumerate(t):
            parameter_plot.append({"data": dataset, "curve": model, "time": time, "alpha": pred["alpha"][index], "beta": pred["beta"][index]})
            state_plot.append({"data": dataset, "curve": model, "time": time, **dict(zip(COMPARTMENTS, pred["state"][index]))})
        for time, row in zip(t[1:], pred["residual"]):
            residual_plot.append({"data": dataset, "model": model, "time": time, **dict(zip(COMPARTMENTS, row))})

    write_fairness(manifest, diagnostics, mathematical, init, config, truth)
    for name, rows in (("cross_identification_summary", list(summaries.values())), ("alpha_metrics", alpha_rows),
                       ("beta_metrics", beta_rows), ("state_metrics", state_rows), ("residual_metrics", residual_rows),
                       ("training_diagnostics", diagnostic_rows), ("state_shape_diagnostics", shape_rows),
                       ("figure_data/parameter_curves", parameter_plot), ("figure_data/state_curves", state_plot),
                       ("figure_data/daily_observations", obs_plot), ("figure_data/raw_residuals", residual_plot),
                       ("figure_data/error_figures", [{key: row[key] for key in ("experiment", "data", "model", "alpha_rmse", "beta_rmse", "I_rmse", "R_rmse")}
                                                     for row in summaries.values()])):
        write_csv(RESULTS / f"{name}.csv", rows)
    plot_all(RESULTS, t, truth, results, summaries)
    write_report(RESULTS, config, manifest, mathematical, environment, summaries, diagnostics, shape_rows)
    print(f"Nine experiments summarized under {RESULTS}", flush=True)


if __name__ == "__main__":
    summarize()
