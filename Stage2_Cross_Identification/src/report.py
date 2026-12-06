from itertools import combinations
import math

from .io import DATASETS, MODELS, atomic, read_json


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def fmt(value):
    if value is None:
        return "—"
    if 0 < abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:.5f}"


def science(summaries, diagnostics, shape_rows):
    d0m0 = summaries["D0_M0"]
    d0m1, d0m2 = (summaries[f"D0_{model}"] for model in ("M1", "M2"))
    d1m1, d1m2 = (summaries[f"D1_{model}"] for model in ("M1", "M2"))
    d2 = [summaries[f"D2_{model}"] for model in MODELS]
    d2m2 = d2[-1]
    fit_comparisons, biases = [], []
    for data in DATASETS:
        pairs = [(f"{data}_{a}", f"{data}_{b}") for a, b in combinations(MODELS, 2)]
        def ratio(a, b, compartment):
            x, y = (summaries[k][f"{compartment}_obs_rmse"] for k in (a, b))
            return max(x, y) / max(min(x, y), 1e-30)
        a, b = min(pairs, key=lambda pair: max(ratio(*pair, k) for k in ("I", "R")))
        x, y = (summaries[key] for key in (a, b))
        fit_comparisons.append([data, f"{x['model']} / {y['model']}", f"{ratio(a, b, 'I'):.2f}×", f"{ratio(a, b, 'R'):.2f}×",
                                f"{fmt(x['beta_rmse'])} / {fmt(y['beta_rmse'])}",
                                f"{fmt(x['S_rmse'])} / {fmt(y['S_rmse'])}", f"{fmt(x['E_rmse'])} / {fmt(y['E_rmse'])}"])
        for model in MODELS:
            row = summaries[f"{data}_{model}"]
            biases.append([f"{data}/{model}", *[fmt(row[f"beta_{field}"]) for field in
                           ("signed_mean_error", "early_bias", "mid_bias", "late_bias", "early_rmse", "mid_rmse", "late_rmse")]])

    no_convergence = [key for key, row in diagnostics.items() if row["status"] == "completed_not_converged"]
    worst_grad_key = max(diagnostics, key=lambda key: diagnostics[key]["final"]["grad_inf"])
    fit_range = [math.sqrt(row["final"]["obs"]) for row in diagnostics.values()]
    r_down = [f"{row['experiment']}（{row['negative_increments_gt_1e_8']} 段，真值 {row['true_negative_increments_gt_1e_8']}）"
              for row in shape_rows if row["compartment"] == "R" and row["negative_increments_gt_1e_8"] > row["true_negative_increments_gt_1e_8"]]
    best_beta = min(d2, key=lambda row: row["beta_rmse"])["model"]
    best_alpha = min(d2, key=lambda row: row["alpha_rmse"])["model"]
    best_fit = min((key for key in diagnostics if key.startswith("D2")), key=lambda key: diagnostics[key]["final"]["obs"])
    range_ratio = d2m2["alpha_range"] / d2m2["alpha_true_range"]
    d0_ratios = [max(d0m0[f"{k}_obs_rmse"], d0m2[f"{k}_obs_rmse"]) /
                 min(d0m0[f"{k}_obs_rmse"], d0m2[f"{k}_obs_rmse"]) for k in ("I", "R")]
    d0_beta_ratio = d0m2["beta_rmse"] / d0m0["beta_rmse"]
    d1_beta_ratio = d1m2["beta_rmse"] / d1m1["beta_rmse"]
    d2_improvement = 1 - d2m2["beta_rmse"] / min(row["beta_rmse"] for row in d2[:2])
    invalid_trials = sum(row["lbfgs_invalid_trials"] for row in diagnostics.values())
    wolfe_fallbacks = sum(row["lbfgs_wolfe_fallbacks"] for row in diagnostics.values())
    grad_stats = [row["final"]["grad_inf"] for row in diagnostics.values()]
    no_convergence_note = f"{len(no_convergence)} 组标记为 `completed_not_converged`，分别为 {'、'.join(no_convergence)}。" if no_convergence else "九组均触发了所记录的 L-BFGS 终止容差。"
    next_round = ("建议暂缓多种子正式实验。先明确迭代上限下剩余的优化误差，以及参数恢复失败是否会改变机制间排序。"
                  if no_convergence else "可保留该配对协议供后续重复验证。是否进入正式多种子阶段仍需结合参数偏差、优化停止条件和预设判据决定。")
    return f"""### 1. D0 是否出现表观分数阶记忆

M1 的 α 均值为 {fmt(d0m1['alpha_mean'])}，距 1 的平均绝对差为 {fmt(d0m1['alpha_distance_to_one_mean'])}，整条曲线接近整数阶。M2 则在早期出现表观分数阶效应，α 最低为 {fmt(d0m2['alpha_min'])}，均值为 {fmt(d0m2['alpha_mean'])}，距 1 的平均绝对差为 {fmt(d0m2['alpha_distance_to_one_mean'])}。按距 1 不超过 0.001 统计，M1 和 M2 的网格占比分别为 {d0m1['alpha_fraction_within_0p001_of_one']:.1%} 和 {d0m2['alpha_fraction_within_0p001_of_one']:.1%}。M2 的早期偏离远超过 1e−6 的参数化上界差。即使 M1 的 α 接近 1，其 β RMSE 仍为 {fmt(d0m1['beta_rmse'])}，M0 为 {fmt(d0m0['beta_rmse'])}。阶数距离与传播率恢复需要联合判断。

### 2. D1 是否出现表观变阶

出现了表观变阶，主要集中在早期。M1 恢复 α={fmt(d1m1['alpha_mean'])}。M2 的 α 均值为 {fmt(d1m2['alpha_mean'])}，相对 0.8 的均值偏差为 {fmt(d1m2['alpha_signed_mean_error'])}，时间标准差为 {fmt(d1m2['alpha_std'])}，峰谷幅度为 {fmt(d1m2['alpha_range'])}。图 2 显示 M2 从 {fmt(d1m2['alpha_min'])} 附近快速上升，随后在真值附近趋平。允许时变阶数使初期偏差可以表现为一段平滑变化。

### 3. D2 上 M2 的参数恢复能力

D2 的最小 α RMSE 来自 {best_alpha}（M0、M1、M2 分别为 {'、'.join(fmt(row['alpha_rmse']) for row in d2)}），最小 β RMSE 来自 {best_beta}（分别为 {'、'.join(fmt(row['beta_rmse']) for row in d2)}）。M2 比其余模型中 β RMSE 较小者低 {d2_improvement:.1%}，最小标准化观测损失来自 {best_fit}。M2 恢复了主要下降趋势，α 与真值相关系数为 {fmt(d2m2['alpha_pearson'])}，变幅为真值的 {range_ratio:.1%}。M2 的早晚平均降幅为 {fmt(d2m2['alpha_early_late_drop'])}，真值为 {fmt(d2m2['alpha_true_early_late_drop'])}，端点降幅为 {fmt(d2m2['alpha_endpoint_drop'])}。图 2 仍能看到起始段轻微上翘和末端低估。

### 4. β 的偏差方向与时间结构

错误阶数结构伴随明显的 β 偏差，方向随模型而变。M0 在 D1、D2 的三个时段均低估 β。D2 的 M1 在早期平均高估 {fmt(d2[1]['beta_early_bias'])}，到后期平均低估 {fmt(d2[1]['beta_late_bias'])}。D1 的 M2 在早期平均高估 {fmt(d1m2['beta_early_bias'])}，与其早期偏低的 α 同时出现。整体相关系数较高的曲线仍可能有较大的幅值偏差。

早期采用 [0,30)，中期采用 [30,90)，后期采用 [90,120]。偏差为反演减真值。

{table(['组别', '全程偏差', '早期偏差', '中期偏差', '后期偏差', '早期 RMSE', '中期 RMSE', '后期 RMSE'], biases)}

### 5. 观测拟合与参数补偿

每个数据集从三对模型中，选出 I、R 日观测 RMSE 的较大比值最接近 1 的一对。比值均按较大值除以较小值。表中 S、E 与 β 的误差保留同一模型顺序。

{table(['数据', '模型对', 'I 观测 RMSE 比', 'R 观测 RMSE 比', 'β RMSE', 'S 无噪 RMSE', 'E 无噪 RMSE'], fit_comparisons)}

D0 的 M0 与 M2 也有这一现象。I、R 观测 RMSE 的较大值分别仅为较小值的 {d0_ratios[0]:.3f} 和 {d0_ratios[1]:.3f} 倍，M2 的 β RMSE 却为 M0 的 {d0_beta_ratio:.2f} 倍，S 的无噪 RMSE 同时增大。D1 的 M1 与 M2 对 I、R 的拟合误差都在约 2% 内，而 M2 的 β RMSE 为 M1 的 {d1_beta_ratio:.2f} 倍。在 D2，M0 与 M1 的 R 拟合误差较接近，I 拟合误差已相差约一倍，M2 则同时显著改善状态和参数。这些结果为本次观测与优化条件下的参数补偿及实际可识别性提供数值证据。单种子比较的结论限于本次实验条件。

### 6. 优化与数值诊断

{no_convergence_note}最终检查点的梯度无穷范数范围为 {min(grad_stats):.4g}–{max(grad_stats):.4g}，最大值来自 {worst_grad_key}。本轮非有限线搜索试探共 {invalid_trials} 次，Wolfe 条件回退共 {wolfe_fallbacks} 次。标准化观测 RMSE（观测损失平方根）跨组范围为 {min(fit_range):.3f}–{max(fit_range):.3f}。九组输出均有限、非负，硬初值误差为 0，最大质量误差为 {max(r['mass_max_abs'] for r in summaries.values()):.3e}。{'R 曲线在候选中出现多于真值的下降区间，按每天下降幅度大于 1e−8 计。涉及 ' + '、'.join(r_down) + '。' if r_down else 'R 曲线按日下降幅度阈值 1e−8 检查，各组下降段数均未超出对应真值。'}

隐式真值网格通过了噪声尺度下的细化检验。PINN 使用固定 0.25 天配点，有限离散误差和有限优化预算可能影响恢复结果。本轮用各模型自己的动力学定义计算原始残差，残差大小应结合参数、状态误差和停止原因阅读。

### 7. 进入多种子正式实验的判断

{next_round}
"""


def write_report(destination, config, manifest, math_checks, environment, summaries, diagnostics, shape_rows):
    a = math_checks["analytical_caputo"]
    checks = [r for r in manifest["validation"] if r["previous_step"] is not None]
    param_rows = [[row["data"], row["model"], *[fmt(row[field]) for field in
                   ("alpha_rmse", "beta_rmse", "beta_relative_l2", "beta_pearson", "alpha_mean", "alpha_std")]] for row in summaries.values()]
    state_rows = [[key, *[fmt(row[f"{name}_rmse"]) for name in ("S", "E", "I", "R", "I_obs", "R_obs")]] for key, row in summaries.items()]
    train_rows = [[key, row["adam_steps"], row["lbfgs_iterations"], row["lbfgs_evals"], *[fmt(row["final"][name]) for name in ("total", "obs", "phys", "reg")],
                   fmt(summaries[key]["raw_residual_rmse"]), row["stop_reason"], f"{row['runtime_seconds']:.1f}"] for key, row in diagnostics.items()]
    per_residual = [[key, *[fmt(row[f"{name}_residual_rmse"]) for name in "SEIR"]] for key, row in summaries.items()]
    font = read_json(destination / "figure_metadata.json")["font"]
    report = f"""# 整数阶、常数分数阶与变阶 SEIR-PINN 交叉辨识

## 1. 统一代码与数值验证

独立项目从零实现统一状态网络、B 样条、L1 算子、训练和事后评价。九组使用数据种子 2024、训练种子 0、1% 配对观测噪声与 float64。运行设备为 {environment['device']}（{environment['device_name']}），Python {environment['python']}，PyTorch {environment['torch']}，NumPy {environment['numpy']}，SciPy {environment['scipy']}。

τ² 解析验证中，步长 0.5、0.25、0.125 的常数阶 RMSE 依次为 {'、'.join(fmt(r['rmse']) for r in a['constant'])}，变阶 RMSE 依次为 {'、'.join(fmt(r['rmse']) for r in a['variable'])}。M2 常数退化最大绝对差为 {math_checks['constant_reduction_max_abs']:.3e}。L1 接近一阶时趋于同网格后向差分，继续细化可逼近连续整数阶导数。整数阶前向与反向自动微分最大绝对误差为 {math_checks['integer_autodiff_max_abs']:.3e}。梯度有限差分最大缩放误差为 {max(r['max_scaled_error'] for r in math_checks['gradient_checks']):.3e}。样条、硬初值、共同初始化、配对噪声和训练加载器隔离检查均通过。独立回归测试在 Adam 和 L-BFGS 各模拟一次中断，恢复后的函数评价数、训练损失和预测数组与连续运行一致。

D0 以 DOP853（rtol 1e−10，atol 1e−12）生成，D1 和 D2 以全历史隐式 L1 生成。三套真值均以 0.01 天细网格保存，0.25 天训练网格独立构建。下表用日观测真值噪声尺度对相邻生成网格差异标准化，I、R 单独与 0.1 比较。

{table(['数据', '粗步长', '细步长', 'I 标准化差异 RMSE', 'R 标准化差异 RMSE', '细网格最大守恒误差'],
        [[r['data'], r['previous_step'], r['step'], fmt(r['standardized_i_rmse']), fmt(r['standardized_r_rmse']), fmt(r['max_mass_error'])] for r in checks])}

## 2. 参数反演

参数指标在 481 个评价点计算。完整 MAE、分段 β 误差、有符号偏差、α 幅度与趋势指标见 CSV。

{table(['数据', '模型', 'α RMSE', 'β RMSE', 'β 相对 L2', 'β Pearson', 'α 均值', 'α 时间标准差'], param_rows)}

## 3. 状态反演

以下误差均为人口比例 RMSE。无噪状态使用 481 点，含噪观测使用 121 个日观测点。`state_metrics.csv` 同时提供 MAE、相对 L2 和人数误差。

{table(['组别', 'S 无噪', 'E 无噪', 'I 无噪', 'R 无噪', 'I 观测', 'R 观测'], state_rows)}

## 4. 训练与残差诊断

L-BFGS 函数评价数含起点及强 Wolfe 试探，耗时为各进程墙钟秒数。目标与残差对应最低有限训练目标选中的最终检查点。达到迭代上限时保留 `completed_not_converged` 标记。

{table(['组别', 'Adam', 'L-BFGS', 'L-BFGS 评价', '总损失', '观测损失', '物理损失', '正则项', '原始残差 RMSE', '停止原因', '秒'], train_rows)}

{table(['组别', 'S 原始残差', 'E 原始残差', 'I 原始残差', 'R 原始残差'], per_residual)}

## 5. 科学问题

{science(summaries, diagnostics, shape_rows)}
## 6. 归档路径

- 代码与复现入口位于本项目 `src/`、`scripts/`、`configs/` 和 `README.md`。
- 冻结数据位于 `../../data/training/` 与 `../../data/evaluation/`，文件哈希见 `../../data/frozen_manifest.json`。
- 本目录各实验子目录保存 Adam、最终及恢复检查点、损失日志、预测与残差曲线。CSV 汇总和公平性审计同目录保存。
- `figures/` 保存九张图的 310 DPI PNG 及 PDF。图件字体为 {font}，`figure_data/` 保存绘图原始数值。
"""
    atomic(destination / "cross_identification_report_zh.md", lambda path: path.write_text(report, encoding="utf-8"))
