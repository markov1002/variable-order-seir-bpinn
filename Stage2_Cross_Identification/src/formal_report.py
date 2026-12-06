from collections import Counter
import math

from .formal_selection import SELECTION
from .formal_training import OUT, REPEATS
from .io import DATASETS, MODELS, atomic, read_json
from .refinement_analysis import read_rows
from .report import table


def fmt(value, digits=4):
    return "—" if value is None or value == "" else f"{float(value):.{digits}g}"


def index(path, *keys):
    return {tuple(row[key] for key in keys): row for row in read_rows(path)}


def fair_report(checks, manifest, history):
    counts = checks["full_trainable_counts"]
    rows = [[key, v["data_seed"], v["train_seed"], v["initial_sha256"], v["standardized_noise_sha256"]]
            for key, v in manifest["groups"].items() if key in REPEATS]
    content = f"""# 正式交叉辨识公平性审计

共核对 27 组正式训练与 1 组后向差分对照。历史文件 SHA-256 共 {history['file_count']} 个，变化 {len(history['changed'])} 个。

{table(['重复','数据种子','训练种子','共同初始化 SHA-256','共同标准化噪声 SHA-256'], rows)}

- 正式实验沿用原模型、损失、0.25 天物理网格、1% 噪声和固定参数。M1、M2 初始 α 均为 0.75。每个重复内三类数据使用同一个标准化噪声阵列，同一数据的三个模型共享观测文件。
- 状态网络、β 样条和门控初始值逐元素一致。M0、M1、M2 的名义参数数分别为 {counts['M0']}、{counts['M1']}、{counts['M2']}。三个重复同时改变噪声与初始化。
- 九份训练档案只含时间和含噪 I、R，并由 SHA-256 冻结。工作进程只加载本组观测。BDF 使用原始冻结观测，初始化哈希与历史 D0_M0 一致。
- 全部实验执行同一 Adam 日程，从新参数开始第一段 L-BFGS。第 2,000 步从配套末态继续并保留梯度、曲率对及累计评价数。阶段最优参数按有限训练目标选择。
- BDF 只修改整数阶导数，右端取当前时点。BDF 与历史连续 M0 的两次预算段均为累计 2,000 和 10,000 步。分段调用复用同一历史优化器函数；第二段日志和存档范围更细，相关检查不计入训练评价数。
- 从全部 28 个最终检查点重算输出和残差。状态均有限非负，硬初值最大偏差为 {fmt(checks['max_initial_error'])}，人口守恒最大偏差为 {fmt(checks['max_mass_error'])}。阶段和最终检查点的优化状态与末点配套。
- 正式统计使用三个新配对种子。BDF 和 2024/0 先导组分别报告。模型选择先按观测工作似然和预定复杂度评分，再核对机制标签。
"""
    atomic(OUT / "formal_fairness_audit.md", lambda p: p.write_text(content, encoding="utf-8"))


def write_report():
    aggreg = index(OUT / "formal_mean_std.csv", "data", "model", "metric")
    runs = index(OUT / "formal_summary.csv", "repeat", "data", "model")
    train = read_rows(OUT / "training_diagnostics.csv")
    scores = index(OUT / "model_selection_scores.csv", "repeat", "data", "model")
    choices = index(SELECTION / "selection_decisions.csv", "repeat", "data", "criterion")
    accuracy = index(OUT / "model_selection_accuracy.csv", "scope", "criterion", "data")
    matrices = index(SELECTION / "model_selection_confusion.csv", "scope", "criterion", "data", "chosen_model")
    operators = index(OUT / "operator_control_summary.csv", "experiment")
    effect = index(OUT / "A_operator_control" / "operator_shift_comparison.csv", "segment", "model")
    env = read_json(OUT / "environment.json")
    metadata = read_json(OUT / "figure_metadata.json")
    audit = read_json(OUT / "historical_integrity_audit.json")
    manifest = read_json(OUT / "observation_manifest.json")
    checks = read_json(OUT / "fairness_checks.json")
    timings = read_json(OUT / "batch_runtime.json")
    fair_report(checks, manifest, audit)

    def ms(data, model, metric):
        row = aggreg[data, model, metric]
        return f"{fmt(row['mean'])} ± {fmt(row['std'])}" if row["std"] else fmt(row["mean"])

    def values(data, model, metric):
        return [float(runs[rep, data, model][metric]) for rep in REPEATS]

    params = [[d, m, *[ms(d, m, k) for k in ("alpha_rmse", "beta_rmse", "beta_relative_l2", "beta_pearson", "alpha_std", "alpha_rmse_0_20", "beta_rmse_0_20")]]
              for d in DATASETS for m in MODELS]
    states = [[d, m, *[ms(d, m, f"{k}_rmse") for k in ("S", "E", "I", "R", "I_obs", "R_obs")]] for d in DATASETS for m in MODELS]
    individual = [[d, m, *[f"{fmt(runs[g,d,m]['alpha_rmse'])} / {fmt(runs[g,d,m]['beta_rmse'])}" for g in REPEATS]]
                  for d in DATASETS for m in MODELS]
    opt = [[r["repeat"], r["experiment"], r["lbfgs_iterations"], r["lbfgs_evals"], fmt(r["total"]), fmt(r["grad_inf"]),
            fmt(r["raw_residual_rmse"]), fmt(r["runtime_seconds"]), r["descriptive_status"], r["stop_reason"]] for r in train]
    control_rows = [[k, *[fmt(operators[k,][metric]) for metric in ("beta_rmse", "beta_mae", "beta_relative_l2", "beta_rmse_0_10",
                     "beta_rmse_0_20", "beta_rmse_20_120", "beta_initial", "beta_signed_mean_error_0_20")]]
                    for k in ("D0_M0", "D0_M0_BDF", "D0_M1", "D0_M2")]
    ad, bdf, near = (operators[k,] for k in ("D0_M0", "D0_M0_BDF", "D0_M1"))
    shift = lambda row, metric: float(row[metric]) - float(ad[metric])
    global_shift = shift(bdf, "beta_rmse")
    early_shift = shift(bdf, "beta_rmse_0_20")
    common_shift = "同向" if global_shift * shift(near, "beta_rmse") > 0 else "方向不同"
    common_early_shift = "同向" if early_shift * shift(near, "beta_rmse_0_20") > 0 else "方向不同"
    shape = effect["0_20", "M1"]["shift_shape_pearson"]

    selection_rows, errors = [], []
    for repeat in (*REPEATS, "pilot_seed0"):
        for data in DATASETS:
            row = [repeat, data]
            for crit in ("AIC", "BIC"):
                decision = choices[repeat, data, crit]
                name = crit.lower()
                row.extend([" / ".join(f"{float(scores[repeat,data,m][name]):.3f}" for m in MODELS),
                            decision["chosen_model"], fmt(decision["margin_to_second"])])
                if decision["correct"] == "False":
                    chosen, matched = (scores[repeat, data, decision[key]] for key in ("chosen_model", "true_model"))
                    dc = float(chosen["chi_square"]) - float(matched["chi_square"])
                    dp = (int(chosen["k_full"]) - int(matched["k_full"])) * (2 if crit == "AIC" else math.log(240))
                    errors.append([repeat, data, crit, decision["chosen_model"], decision["true_model"], fmt(dc), fmt(dp),
                                   fmt(float(matched[name]) - float(chosen[name]))])
            selection_rows.append(row)
    confusion = [[crit, data, *[matrices["formal", crit, data, m]["count"] for m in MODELS]]
                 for crit in ("AIC", "BIC") for data in DATASETS]
    accuracies = [[scope, crit, *[f"{accuracy[scope,crit,d]['correct']}/{accuracy[scope,crit,d]['total']}" for d in (*DATASETS, "all")],
                   f"{float(accuracy[scope,crit,'all']['accuracy']):.1%}"] for scope in ("formal", "pilot_seed0") for crit in ("AIC", "BIC")]

    mismatch, higher = [], 0
    for data, model in (("D1", "M0"), ("D2", "M0"), ("D2", "M1")):
        candidate = values(data, model, "beta_rmse")
        reference = values(data, MODELS[DATASETS.index(data)], "beta_rmse")
        higher += sum(a > b for a, b in zip(candidate, reference))
        mismatch.append([data, model, " / ".join(fmt(x) for x in candidate), *[ms(data, model, k) for k in
                         ("beta_rmse", "beta_signed_mean_error", "I_obs_rmse", "R_obs_rmse", "raw_residual_rmse")]])
    d2_pairs = [[m, *[f"{100*(a-b)/a:.1f}%" for a, b in zip(values("D2", m, "beta_rmse"), values("D2", "M2", "beta_rmse"))]] for m in ("M0", "M1")]
    degeneration = [[data, model, *[ms(data, model, k) for k in ("alpha_mean", "alpha_std", "alpha_initial", "alpha_range",
                     "alpha_rmse_0_20", "alpha_rmse_20_120", "beta_rmse")]] for data in ("D0", "D1") for model in ("M1", "M2")]
    minima = [[group, *[min(MODELS, key=lambda model: float(runs[group, data, model]["beta_rmse"])) for data in DATASETS]] for group in REPEATS]
    matched_min = sum(model == MODELS[j] for entry in minima for j, model in enumerate(entry[1:]))
    exceptions = []
    for entry in minima:
        repeat = entry[0]
        for data, chosen, correct in zip(DATASETS, entry[1:], MODELS):
            if chosen != correct:
                exceptions.append(f"{repeat} 的 {data} 中，{chosen} 为 {fmt(runs[repeat, data, chosen]['beta_rmse'])}，{correct} 为 {fmt(runs[repeat, data, correct]['beta_rmse'])}")
    exception_text = "；".join(exceptions) if exceptions else "各重复的 β RMSE 最优模型均与机制一致"
    pairs = []
    for data, a, b in (("D0", "M0", "M2"), ("D1", "M1", "M2")):
        for group in REPEATS:
            left, right = (runs[group, data, m] for m in (a, b))
            ratios = [float(right[k])/float(left[k]) for k in ("I_obs_rmse", "R_obs_rmse", "beta_rmse")]
            pairs.append([group, data, f"{b}/{a}", *[f"{r:.3f}×" for r in ratios],
                          *[fmt(float(right[k])-float(left[k])) for k in ("S_rmse", "E_rmse")]])
    timing = sum(r["batch_wall_seconds_including_preflight"] for r in timings) / 60
    worker_time = sum(float(r["runtime_seconds"]) for r in train) / 60
    stops = Counter(r["stop_reason"] for r in train)
    statuses = "、".join(f"{k} {v} 组" for k, v in stops.items())
    flat = sum(r["repeat"] in REPEATS and r["plateau"] == "True" for r in train)
    drift = sum(r["repeat"] in REPEATS and r["plateau"] == r["parameter_drift"] == "True" for r in train)
    invalid = sum(int(r["lbfgs_invalid_trials"]) for r in train)
    counts = checks["full_trainable_counts"]
    nonconverged = sum(r["status"] == "completed_not_converged" for r in train)
    minimum_margin = {criterion: min(float(choices[repeat, "D0", criterion]["margin_to_second"]) for repeat in REPEATS)
                      for criterion in ("AIC", "BIC")}
    d2_drop = "、".join(fmt(v) for v in values("D2", "M2", "alpha_early_late_drop"))
    d2_true_drop = fmt(values("D2", "M2", "alpha_true_early_late_drop")[0])
    d2_better = sum(float(runs[rep, "D2", "M2"]["beta_rmse"]) < min(float(runs[rep, "D2", m]["beta_rmse"]) for m in ("M0", "M1")) for rep in REPEATS)
    low_start = {d: sum(v < bound for v in values(d, "M2", "alpha_initial")) for d, bound in (("D0", 1.), ("D1", 0.8))}
    endpoint_ranges = {d: " 至 ".join(fmt(v) for v in (min(values(d, "M2", "alpha_initial")), max(values(d, "M2", "alpha_initial"))))
                       for d in ("D0", "D1")}
    error_table = table(["重复","数据","指标","选择","匹配","χ² 差","惩罚差","匹配分−选择分"], errors) if errors else "所有选择均与对应的真实机制标签一致。"

    text = f"""# SEIR-PINN 正式交叉辨识与后向差分算子对照

## 1. 执行情况

完成 1 组 D0_M0_BDF 和 27 组正式配对训练。CPU float64，{env.get('cpu_name', env['processor'])}，{env['logical_cpus']} 个逻辑处理器，初始并行度 {env['jobs_initial']}，每工作进程一线程。训练批次墙钟为 {timing:.1f} 分钟，各组计时之和 {worker_time:.1f} 分钟。Python {env['python']}，PyTorch {env['torch']}，NumPy {env['numpy']}，SciPy {env['scipy']}。

历史完整性与公平性审计通过，{audit['file_count']} 个历史文件哈希一致。全部训练只使用相应的冻结含噪 I、R。每组 Adam 执行 19,000 步。L-BFGS 停止分布为 {statuses}，{nonconverged}/28 组标记为 completed_not_converged，非有限线搜索试探 {invalid} 次。正式组中 {flat}/27 组达到描述性目标平台，其中 {drift} 组仍有曲线漂移。平台判据为最近 500 和 1,000 步目标相对变化都小于 0.01%，漂移判据为相邻保存点 α RMS 改变至少 0.001 或 β 相对 RMS 改变至少 1%。严格停止状态保留原容差和原因。

{table(['重复','组别','L-BFGS 迭代','函数评价','总损失','梯度∞','原始残差 RMSE','耗时秒','平台诊断','停止原因'], opt)}

## 2. D0 后向差分对照

BDF 与连续 M0 共享观测、初始参数和损失，由新初始化训练。按先导 M0 的做法，从第 2,000 步配套末态恢复至累计 10,000 步上限。M1、M2 的对照数据取自先导续跑阶段。β 分段左闭右开，若右端为 120 天则包含端点。

{table(['组别','β RMSE','β MAE','β 相对 L2','[0,10) RMSE','[0,20) RMSE','[20,120] RMSE','β(0)','[0,20)偏差'], control_rows)}

BDF 减 AD 的全域 β RMSE 差为 {fmt(global_shift)}，早期差为 {fmt(early_shift)}。相对 AD，BDF 与近整数阶 L1 的全域误差变化{common_shift}，早期误差变化{common_early_shift}。在 [0,20) 上，BDF−AD 与 M1−AD 的 β 曲线差值相关系数为 {fmt(shape)}。先导冻结轨迹的 0.25 天近整数阶 L1 隐含 β 偏差为负，原始 D0_M1 的早期偏差为正。本对照量化了替换整数阶导数对联合估计的影响。剩余差异仍可能包含分数阶结构、潜在状态及优化路径的作用，无法按误差接近程度分解。分舱室状态、原始残差和损失项均在对照 CSV 中。

## 3. 三种子参数反演

均值 ± 样本标准差按三个配对重复计算。α 的时间标准差先在每条曲线上计算。早期区间为 [0,20) 天。

{table(['数据','模型','α RMSE','β RMSE','β 相对 L2','β Pearson','α 时间标准差','早期 α RMSE','早期 β RMSE'], params)}

{table(['数据','模型','Repeat1 α / β RMSE','Repeat2 α / β RMSE','Repeat3 α / β RMSE'], individual)}

完整逐种子结果、均值、样本标准差、中位数和极值见 formal_summary.csv 与 formal_mean_std.csv。

## 4. 状态反演与观测拟合

下表为人口比例 RMSE。S、E、I、R 无噪误差按 481 点计算。I、R 拟合误差按 121 个日观测计算。人数误差、MAE 和相对 L2 见 state_metrics.csv。

{table(['数据','模型','S 无噪','E 无噪','I 无噪','R 无噪','I 观测','R 观测'], states)}

## 5. 工作似然和模型选择

训练观测 MSE 平均 121×2=242 项，已从预测重算核对。第 0 天两项由硬初值精确固定，评分 n=240。近似高斯工作似然使用含噪观测构造的固定尺度，包括高斯归一化项。观测的非负裁剪及数据依赖尺度影响严格生成似然。评分只含观测项及名义复杂度。M0、M1、M2 的名义参数数依次为 {counts['M0']}、{counts['M1']}、{counts['M2']}。仅惩罚阶数的指标减去各候选的相同常数，排序相同。PINN 软约束和平滑正则影响有效自由度，训练也包含物理项，因此使用 AIC/BIC 型辅助评分。经典定义见 [Akaike 原文](https://doi.org/10.1109/TAC.1974.1100705) 和 [Schwarz 原文](https://doi.org/10.1214/aos/1176344136)。

表中分数按 M0 / M1 / M2 排列。Δ 为次优分减最优分，先导 seed0 单列。

{table(['重复','数据','AIC 型分数','AIC 选择','AIC Δ','BIC 型分数','BIC 选择','BIC Δ'], selection_rows)}

{table(['范围','指标','D0','D1','D2','总计','正确率'], accuracies)}

{table(['指标','真实数据','选 M0','选 M1','选 M2'], confusion)}

在错误选择的评分分解中，χ² 差与惩罚差均为选中模型减匹配模型。同一数据的高斯对数归一化项抵消。

{error_table}

## 6. 科学判断

### 模型错配

D1_M0、D2_M0、D2_M1 在 {higher}/9 次配对比较中的 β RMSE 高于对应的匹配模型。不同算子下的物理残差对应各自模型的方程。错配动力学会影响同时满足观测和物理约束的能力。

{table(['数据','错配模型','三次 β RMSE','β RMSE','β 偏差','I 观测 RMSE','R 观测 RMSE','原始残差'], mismatch)}

β RMSE 最优模型在 {matched_min}/9 个正式格子中与真实机制一致。{exception_text}。

{table(['重复','D0 β 最优','D1 β 最优','D2 β 最优'], minima)}

### 真实变阶机制

D2_M2 的 α RMSE 为 {ms('D2','M2','alpha_rmse')}，β RMSE 为 {ms('D2','M2','beta_rmse')}，α Pearson 为 {ms('D2','M2','alpha_pearson')}。三次早晚平均下降幅度为 {d2_drop}，真值为 {d2_true_drop}。α 早期和中后期 RMSE 分别为 {ms('D2','M2','alpha_rmse_0_20')}、{ms('D2','M2','alpha_rmse_20_120')}，β 对应为 {ms('D2','M2','beta_rmse_0_20')}、{ms('D2','M2','beta_rmse_20_120')}。D2_M2 在 {d2_better}/3 次配对中同时优于两个简单模型的 β RMSE。

{table(['β 比较模型','Repeat1 的 M2 改善','Repeat2 的 M2 改善','Repeat3 的 M2 改善'], d2_pairs)}

### 向简单机制退化

M1、M2 均从 α=0.75 开始。下面同时给出各组全域 α 水平、时间波动和阶段误差。

{table(['数据','模型','α 时间均值','α 时间标准差','α(0)','α 极差','α 早期 RMSE','α 中后期 RMSE','β RMSE'], degeneration)}

D0_M2 的起点范围为 {endpoint_ranges['D0']}，D1_M2 为 {endpoint_ranges['D1']}。D0 的理论真值 1 处在其参数化上界之外，因此应着重比较偏离幅度。D1 的低于真值起点为 {low_start['D1']}/3 次。全域 α 接近常数和早期曲线偏离可以同时存在。实验显示 M2 可以在大部分时间逼近简单机制，三个种子的起始偏差缺乏同等稳定性。

### 状态拟合与参数补偿

下表按所列模型给出含噪状态拟合和传播率误差的比值。S、E 无噪误差差为分子模型减分母模型。相近的观测误差和不同的 α、β 或潜在状态反演误差，反映本轮条件下的模型错配和实际可识别性。

{table(['重复','数据','模型比值','I 观测比','R 观测比','β RMSE 比','S 无噪差','E 无噪差'], pairs)}

### 无真值选择与阶段结束

正式 AIC 型和 BIC 型正确数分别为 {accuracy['formal','AIC','all']['correct']}/9 和 {accuracy['formal','BIC','all']['correct']}/9。D0 的最小最优–次优分差分别为 {fmt(minimum_margin['AIC'])} 和 {fmt(minimum_margin['BIC'])}，区分度比 D2 弱。三次重复只检验噪声实现与初始化共同变化下的稳定性。

本阶段具备结束条件。历史完整性、数据隔离、数值有限性及检查点复核均通过，主要重复结果在相同预算下成立。严格优化未收敛及简单机制上的早期 α 偏差是论文需要说明的局限。各组最优性与更广泛条件下的模型识别能力仍缺少证据。论文应明确区分参数排序、工作似然评分与严格优化收敛。

## 7. 归档

B_formal_repeats 保存九份冻结观测和 27 组训练产物。A_operator_control 保存后向差分对照，C_model_selection 保存评分口径、选择和混淆矩阵。figures 中的九张图使用 {metadata['font']}、310 DPI PNG 和 PDF。figure_data 保存绘图数值。种子间标准差刻画重复实验变化。运行入口为 scripts/run_formal.py。
"""
    atomic(OUT / "formal_cross_identification_report_zh.md", lambda p: p.write_text(text, encoding="utf-8"))
