from .io import EXPERIMENTS, MODELS, atomic, read_json
from .refinement import B, C, OUT
from .refinement_analysis import NESTED_KEYS, read_rows
from .report import table


def number(value):
    if value is None:
        return "—"
    if value == 0:
        return "0"
    return f"{value:.4g}"


def pct(value):
    if value is None:
        return "—"
    return "0.00%" if value == 0 else f"{value:+.3g}%"


def pair(a, b):
    return f"{number(a)} → {number(b)}"


def report(results, summaries, nesting):
    order = {row["experiment"]: row for row in summaries if row["comparison"] == "A_vs_original"}
    early = read_rows(OUT / "early_stage_metrics.csv")
    base_early = {(row["experiment"], row["parameter"], row["segment"]): (float(row["before"]), float(row["after"]))
                  for row in early if row["comparison"] == "A_vs_original" and row["metric"] == "rmse"}
    parameter_rows, opt_rows, early_rows = [], [], []
    for key in EXPERIMENTS:
        row = order[key]
        parameter_rows.append([key, number(row["alpha_rmse_before"]), number(row["alpha_rmse_after"]), pct(row["alpha_rmse_improvement_pct"]),
                               number(row["beta_rmse_before"]), number(row["beta_rmse_after"]), pct(row["beta_rmse_improvement_pct"]),
                               f"{row['total_before']:.6f}", f"{row['total_after']:.6f}", row["status"]])
        node = results[key]["platform"]
        opt_rows.append([key, row["iteration"], row["function_evaluations"], f"{row['added_runtime_seconds']:.1f}",
                         number(results[key]["diagnostics"]["selected"]["grad_inf"]), number(results[key]["diagnostics"]["raw_residual_rmse"]),
                         row["stop_reason"], pct(100 * node["objective_relative_drop_500"]) if node["objective_relative_drop_500"] is not None else "—",
                         pct(100 * node["objective_relative_drop_1000"]) if node["objective_relative_drop_1000"] is not None else "—", node["diagnostic"]])
        if not key.endswith("M2"):
            continue
        end = results[key]
        new, old = end["metrics"], end["baseline_metrics"]
        early_rows.append([key, pair(old["alpha"]["initial"], new["alpha"]["initial"]),
                           *[pair(*base_early[key, p, label]) for label in ("0_20", "20_120") for p in ("alpha", "beta")],
                           pair(old["alpha"]["std"], new["alpha"]["std"]),
                           pair(old["alpha"]["total_variation"], new["alpha"]["total_variation"])])

    nesting_rows = []
    for validation in nesting["groups"]:
        nesting_rows.append([validation["experiment"], f"{validation['M1_total']:.8f}",
                             f"{validation['mapped_M2_total']:.8f}", number(validation["max_abs_difference"]["total"]),
                             number(validation["max_abs_difference"]["caputo"]), number(validation["mapped_M2_alpha_penalty"])])
    detail_nested = []
    if nesting["decision"]["run_both"]:
        for key in NESTED_KEYS:
            n = results[key]
            a = results[f"{key[:2]}_M2"]
            init_alpha = n["cases"]["Mapped M1"]["alpha"][0]
            for version, metrics_, objective in (("原始 M2", a["baseline_metrics"], order[f"{key[:2]}_M2"]["total_before"]),
                                                   ("实验 A M2", a["metrics"], order[f"{key[:2]}_M2"]["total_after"]),
                                                   ("实验 B M2", n["metrics"], n["diagnostics"]["selected"]["total"])):
                detail_nested.append([key[:2], version, f"{objective:.6f}", f"{metrics_['alpha']['initial']:.6f}",
                                      number(metrics_["early"]["alpha", "0_20"]["rmse"]), number(metrics_["early"]["beta", "0_20"]["rmse"]),
                                      number(metrics_["alpha"]["std"]), number(metrics_["alpha"]["total_variation"]), number(metrics_["beta"]["rmse"])])
            d = n["diagnostics"]
            print(f"{key} mapped alpha={init_alpha:.8f}, final status {d['status']}", flush=True)

    c = read_rows(OUT / "operator_diagnostics.csv")
    slices = {(row["step"], row["method"], row["segment"], row["compartment"]): row for row in c}
    operator_rows = []
    for h in ("0.25", "0.125", "0.0625"):
        for method in ("Backward", "L1_0.99981", "L1_0.999999"):
            all_ = slices[h, method, "all", "combined"]
            beta = slices[h, method, "0_20", "S"]
            operator_rows.append([h, method, number(float(all_["derivative_rmse"])), number(float(all_["gap_to_backward_rmse"])),
                                  number(float(beta["beta_implied_rmse"])), number(float(beta["beta_implied_bias"]))])
    error_comparison = read_rows(C / "D0_M1_error_comparison.csv")
    c0, c1 = [next(row for row in error_comparison if row["version"] == label and row["segment"] == "0_20") for label in ("original", "refined")]
    interpolation = read_json(C / "method.json")
    interp_max = max(interpolation["holdout_max_abs_by_compartment"].values())
    max_amp = max(float(row["denominator_inverse_max"]) for row in read_rows(C / "interpolation_validation.csv"))
    min_denom = min(float(row["denominator_min"]) for row in read_rows(C / "interpolation_validation.csv"))
    audit = read_json(OUT / "historical_integrity_audit.json")
    winners = [min(MODELS, key=lambda m: order[f"{d}_{m}"]["beta_rmse_after"]) for d in ("D0", "D1", "D2")]
    state = read_rows(OUT / "state_metrics_comparison.csv")
    state_lookup = {(row["experiment"], row["scope"], row["compartment"]): row for row in state
                    if row["comparison"] == "A_vs_original" and row["metric"] == "rmse"}
    state_rows = [[key, *[pair(float(state_lookup[key, scope, k]["before"]), float(state_lookup[key, scope, k]["after"]))
                         for k, scope in (("S", "noiseless_state"), ("E", "noiseless_state"), ("I", "noisy_observation"), ("R", "noisy_observation"))]]
                  for key in EXPERIMENTS]
    nesting_table = table(["数据", "版本", "总损失", "α(0)", "α [0,20) RMSE", "β [0,20) RMSE", "α 时间标准差", "α 总变差", "β 全域 RMSE"], detail_nested)
    final_statuses = [f"{key[:2]} 的 B 组执行 {results[key]['diagnostics']['iteration']} 步，新增耗时 {results[key]['diagnostics']['runtime_seconds']:.1f} 秒，停止原因 `{results[key]['diagnostics']['stop_reason']}`"
                      for key in NESTED_KEYS if key in results]
    nested_results = (f"两组都重建 L-BFGS，保留全部参数可训练。{'。'.join(final_statuses)}。\n\n{nesting_table}\n\n"
                      "D0 在嵌套路径中保持近整数阶，早期 α 偏差远低于独立初始化的 A 组。D0 的 β RMSE 也低于 A 组，仍高于整数阶 M0。"
                      "D1 嵌套路径把总目标降得更低，但早期 α、β RMSE 和全域 β RMSE 均高于 A 组 M2。D1 的映射起点本来近似常数阶，额外优化后产生了阶数波动。"
                      "D0 支持优化路径依赖，D1 进一步表明更低的观测与物理目标未必对应更准的真值反演。B 的起点和累计计算预算均不同，仅用于专项诊断。"
                      if final_statuses else "实验 A 后的偏差均低于本轮触发阈值，B 仅完成两组映射验证。")
    result = f"""# SEIR-PINN 交叉辨识优化续跑与数值诊断

## 1. 九组严格续跑

九组均从对应的终端参数、梯度、100 对曲率向量、历史迭代数与函数评价数恢复。逐元素验证 `resume.pt` 与原 `final.pt` 的优化末态一致，九组原最佳参数也与末态一致。本轮以相配的末态参数和优化器状态进入第 2001 步，保留原强 Wolfe 线搜索和容差。原有冻结数据、模型结构、配置和损失继续使用，Adam 复跑步数为 0。最终检查点按训练目标选择，参数真值仅用于事后评价。

{table(['组别', '原 α RMSE', 'A α RMSE', 'α 改善', '原 β RMSE', 'A β RMSE', 'β 改善', '原总损失', 'A 总损失', '状态'], parameter_rows)}

改善率采用（原值−新值）/原值。原值为零时改善率留空。训练日志按接受迭代保存，前 2,000 步保留原有日志分辨率。A 的 β RMSE 最优模型依次为 {'、'.join(winners)}，由原来的三组匹配最优变为两组。D1 的排序变化发生在全域 β，匹配的常数阶 M1 仍有更小的阶数误差。D1_M0 和 D2_M0/M1 的传播率误差在额外优化后仍明显高于这些数据上的最优组。

{table(['组别', '累计迭代', '累计函数评价', '新增秒数', '梯度∞范数', '原始残差 RMSE', '停止原因', '500 步相对下降', '1000 步相对下降', '平台期诊断'], opt_rows)}

平台期是描述性判断。500 和 1000 步窗口的相对变化都小于 0.01% 时视为目标近平台，再用相邻保存点的 α RMS 变化 0.001 或 β 相对 RMS 变化 1% 判断参数漂移。判据只用于诊断。D2_M0 和 D2_M1 的目标近平台，参数仍有漂移。其余组的目标在至少一个窗口仍有可测下降。`milestone_diagnostics.csv` 保存相邻节点的 RMS 和最大曲线变化。

## 2. 三组 M2 的早期变化

分段均按左闭右开计数，以第 120 天为右端的区间包含第 120 天。α 总变差是在 0.25 天评价点间的绝对增量之和。

{table(['实验', 'α(0)', 'α [0,20) RMSE', 'β [0,20) RMSE', 'α [20,120] RMSE', 'β [20,120] RMSE', 'α 时间标准差', 'α 总变差'], early_rows)}

D0_M2 的早期 α 低估加重，同时 β 反演改善。D1_M2 的原始早期大幅低估被大幅减弱，起点轻微高估，仍有小幅变阶。D2_M2 的初始 α 更接近真值，α、β 全域及早期 RMSE 均下降。D0_M1 的早期 β RMSE 从 {number(base_early['D0_M1', 'beta', '0_20'][0])} 降到 {number(base_early['D0_M1', 'beta', '0_20'][1])}，早期有符号均值由正变负。

以下状态比较统一使用人口比例。S、E 对照无噪真值，I、R 对照含噪日观测。`state_metrics_comparison.csv` 也保存 I、R 对无噪轨迹和四舱室的人数误差。

{table(['组别', 'S 无噪 RMSE', 'E 无噪 RMSE', 'I 观测 RMSE', 'R 观测 RMSE'], state_rows)}

D0 的 M0 与 M2 续跑后仍有几乎相同的 I、R 观测误差，M2 的 β RMSE 约为 M0 的 {order['D0_M2']['beta_rmse_after']/order['D0_M0']['beta_rmse_after']:.2f} 倍，S 无噪 RMSE 也更高。D1 的 M1 与 M2 观测误差仍接近，β RMSE 的优势换到 M2。D2_M2 的 α、β 与 I、R 观测误差改善，S、E 无噪误差反而增大。因此，相近的状态拟合仍可对应不同的参数估计。

## 3. M1→M2 嵌套初始化

两组映射均通过，逐项核对状态、α、β、Caputo 导数、残差、观测项、物理项及两项正则。D0 的 A 组在 [0,20) α RMSE 仍为 0.04047，初值绝对误差为 0.08353，触发成对 B 对照。触发阈值为任一数据的早期 α RMSE ≥0.01 或初值绝对偏差 ≥0.02，是本轮预先写入脚本的描述性判断。

A 结束时，两组 M2 的目标已低于各自 M1 映射起点。该差值在 D0 为 {number(nesting['decision']['groups'][0]['A_M2_minus_mapped_M2_objective'])}，在 D1 为 {number(nesting['decision']['groups'][1]['A_M2_minus_mapped_M2_objective'])}。实际训练 B 的依据是早期偏差和路径对照价值。

{table(['实验', 'M1 总损失', '映射 M2 总损失', '损失绝对差', '导数最大绝对差', 'α 罚项'], nesting_rows)}

{nested_results}

## 4. 整数阶与 L1 数值误差

从冻结的 0.01 天 D0 轨迹计算连续 SEIR 右端，通过三次 Hermite 插值获得非共点网格状态，斜率由冻结状态和 β 给出。用隔点留出和独立三次样条核对，留出点四舱室最大绝对误差为 {number(interp_max)}。本检查没有再积分生成数据。隐含 β 只使用 t>0 且 S·I≥1e−8 的点，实际最小有效分母为 {number(min_denom)}，最大倒数约为 {number(max_amp)}。所有时点的导数、残差、分母与隐含 β 可在绘图数据中复核。

{table(['步长（天）', '算子', '全域导数 RMSE', '相对同网格后差 RMSE', '早期隐含 β RMSE', '早期隐含 β 有符号均值'], operator_rows)}

同网格下 α=0.999999 与后向差分的差异只有约 1.14e−8，0.25 天后向差分与连续导数的差异约为 1.88e−5。步长减到 0.0625 天，近整数极限的导数 RMSE 约降至四分之一。

在 0<t<20 的共同网格上，0.25 天 α=0.99981 算子的隐含 β RMSE 为 {number(float(c0['operator_rmse']))}，约为原始 D0_M1 反演误差 {number(float(c0['inferred_rmse']))} 的 {float(c0['operator_to_inferred_rmse']):.1%}。前者有符号偏差 {number(float(c0['operator_bias']))}，后者为 {number(float(c0['inferred_bias']))}，误差形状相关系数为 {number(float(c0['error_shape_pearson']))}。因此，该算子效应有可测量级，单独作用于真实轨迹时无法解释原始的早期高估。续跑后 D0_M1 同段有符号偏差为 {number(float(c1['inferred_bias']))}，形状相关系数为 {number(float(c1['error_shape_pearson']))}。这种方向一致仍无法分解整套反演中优化、状态估计和算子误差的贡献。

## 5. 综合科学判断

1. 增加 L-BFGS 预算对九组目标函数都有改善，对参数误差的收益依模型而异。D1_M2、D2_M2 的联合恢复改善最明显。
2. 三组匹配模型中，D0_M0 的 β 和 D2_M2 的 α、β 改善。D1_M1 的 α 与 β RMSE 均小幅或相对增大，其阶数全域绝对误差仍小于 0.00033。
3. A 组有两种匹配模型仍为各数据的 β 最优模型。D1 的 β 最优移至 M2，不能用旧矩阵的 3/3 概括续跑结果。
4. 优化路径明显影响 D0 的早期 α，以及 D1 中目标与真值误差的关系。B 的额外预算和不同起点并存，现有证据不足以把早期偏差主要归因于路径，也不足以判定固有不可识别性。
5. 0.25 天的离散误差可测，并随网格加密下降。冻结轨迹上的偏差大小和方向可约束解释范围。
6. D0 的独立 M2 仍有明显早期表观变阶，D1 的 A 组幅度大幅减弱，B 组在更低目标下重新出现更明显的阶数偏离。
7. 当前证据不足以支持引入新阶数正则化。现有正则与不同初始化已经产生截然不同的结果，新正则会改变原目标并使诊断混杂。
8. 建议暂缓多种子正式实验。九组 A 和两组 B 都到达迭代上限，D1 的排名发生变化，且拟合目标与早期参数误差在不同路径上并不同步。

## 6. 下一步与归档

若下一阶段需要区分反演中的连续与离散算子贡献，建议先由用户决定是否批准一组 D0 的整数阶离散算子训练对照。实验 A、B 的训练步长保持 0.25 天，本轮工作至此结束。

历史 SHA-256 审计覆盖 {audit['file_count']} 个文件，变化文件数为 {len(audit['changed'])}。包含原训练配置、冻结训练和评价数据、九组全部结果、历史代码及相邻的 BPINN V4 ZIP。新增的 A、B、C 结果和图表都在本目录。`figure_data/` 保存全套绘图原值，`figures/` 提供 Times New Roman 风格的 PNG 和 PDF。复现入口为 `scripts/run_refinement.py`。
"""
    atomic(OUT / "refinement_report_zh.md", lambda path: path.write_text(result, encoding="utf-8"))
