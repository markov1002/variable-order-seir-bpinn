def fmt(value, significant=6):
    return "—" if value is None else f"{value:.{significant}g}"


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(str,row)) + " |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*[line(row) for row in rows]])


def write_report(summaries,sections,equal,out):
    a,b=summaries
    interface = a["stage"]=="interface"
    title = "V5 双条件接口测试" if interface else "V5 正式长采样与固定隐藏层敏感性"
    sample_rows, angle_rows, state_rows, param_rows = [],[],[],[]
    for s in summaries:
        code = s["experiment"][0]
        for r in s["sampler"]:
            sample_rows.append([code,r["chain"],r["seed"],r["stage"],r["draws"],r["divergences"],
                                fmt(r["final_step_size"]),fmt(r["acceptance_probability"]),fmt(r["actual_state_update_rate"]),
                                fmt(r["mean_potential_calls"]),r["tree_depth_max"],fmt(r["tree_depth_cap_fraction"]),
                                fmt(r["budget_exhausted_fraction"]),fmt(r["ebfmi"]),fmt(r["elapsed_seconds"])])
        for name,d in s["diagnostics"].items():
            angle_rows.append([code,name,fmt(d["rhat_worst"],8),fmt(d["rhat_median"],8),fmt(d["bulk_worst"]),fmt(d["tail_worst"]),
                               fmt(d["mcse_worst"]), d["rank_rhat_outside_threshold"],d["bulk_ess_outside_threshold"],
                               d["tail_ess_outside_threshold"],d.get("rank_rhat_worst_day","—")])
        for k in ("alpha","beta"):
            p=s["terms"][k]
            corr=next(x["pearson_mean"] for x in s["correlation"] if x["start"]==0 and x["end"]==20)
            param_rows.append([code,k,fmt(p["rmse"]),fmt(p["mae"]),fmt(p["relative_l2"]),fmt(p["corr"]),
                               fmt(p["coverage"]),fmt(p["width"]),fmt(corr),s["interval_status"]])
        for name in "SEIR":
            p=s["terms"][name]
            state_rows.append([code,name,"潜在状态",fmt(p["rmse_people"]),fmt(p["coverage"]),fmt(p["width_people"])])
        for name in "IR":
            p=s["predictive"][name]
            state_rows.append([code,name,"含噪样本内预测","—",fmt(p["coverage"]),fmt(p["width_people"])])
    sensitivity = [[label,r["parameter"],f"{r['start']}–{r['end']}",fmt(r["mean_curve_rmse"]),
                   fmt(r["mean_abs_diff_over_pooled_sd"]),fmt(r["mean_overlap_iou"]),fmt(r["width_relative_diff"]),
                   fmt(r["mean_abs_diff_over_mcse_sum"]),fmt(r["fraction_abs_diff_gt_2_mcse_sum"])]
                   for label,src in (("A→B",sections),("先导→B",equal)) for r in src]
    note = ("本报告的链为技术接口样本，预算远短于正式设定。所有数值仅验证读写、诊断、绘图与归档流程。"
            if interface else "A 使用 seed0，B 使用 seed1。各组基于各自固定特征基，诊断在组内计算。")
    done = "\n".join(f"- {s['experiment']} 保存 {s['formal_n']} 个正式阶段样本，预热每链 {s['warmup_each']} 次。"
                     f"区间状态 {s['interval_status']}，抽样作业时间跨度 {s['wall_seconds']:.1f} 秒。"
                     f"描述性漂移标记 {s['marked_drift_count']} 条。"
                     f"特征基 SHA-256 为 {s['feature_sha256']}。" for s in summaries)
    i_latent = [100*s["terms"]["I"]["coverage"] for s in summaries]
    i_predictive = [100*s["predictive"]["I"]["coverage"] for s in summaries]
    text=f"""# {title}

{note}

{done}

## 组内采样诊断

尝试树深来自实际构树，E-BFMI 来自动量刷新后的 Hamiltonian 能量。状态更新率与接受概率分别统计。

{table(['组','链','种子','阶段','步数','发散','最终步长','接受概率','状态更新率','平均调用','最大树深','树深触顶比例','511耗尽比例','E-BFMI','链秒数'],sample_rows)}

{table(['组','参数或函数','最大R̂','中位R̂','最小bulk','最小tail','最大均值MCSE','R̂异常数','bulk异常数','tail异常数','函数最大R̂天'],angle_rows)}

R̂ 以 rank-normalized split 与 folded 的较大者定义。目标为 R̂≤1.01、bulk/tail ESS≥400、正式发散为零，并检查调用预算和正式轨迹漂移。第 0 天硬初值状态属于结构常量。完整时间点及原始参数的 MCSE 和每千次调用/秒的有效样本数可查各组 CSV。

## 后验参数、潜在状态及观测预测

{table(['组','参数','RMSE','MAE','相对 L2','均值与真值 Pearson','95%真值包含','平均宽度','前20天α–β平均相关','区间状态'],param_rows)}

{table(['组','舱室','区间类型','人数RMSE','区间包含比例','平均宽度（人数）'],state_rows)}

区间采用原生样本分位数。单一合成数据上的时间点包含比例描述该轨迹的区间表现。I 的潜在状态与加入观测噪声的样本内预测使用各自的包含率口径。

先导实验潜在 I 的时间点真值包含比例为 77.18%。本次 A、B 的对应值为 {i_latent[0]:.2f}% 和 {i_latent[1]:.2f}%。A、B 的加入噪声后 I 样本内观测包含比分别为 {i_predictive[0]:.2f}% 和 {i_predictive[1]:.2f}%。表中的变化供比较，单凭本试验无法归因于时间离散误差。

## 固定隐藏层敏感性

逐时间点定义差值为右组减左组。均值差以两组方差平均后开方的后验标准差归一化。区间 IoU 为交集长度除以并集长度。两组使用相同采样种子，MCSE 比较同时保存独立近似与 MCSE 之和。下表报告较保守的 MCSE 之和参考及超出其两倍的时间点比例，作为描述性比较。

{table(['对照','参数','天','均值曲线RMSE','平均绝对差/合并SD','平均区间IoU','平均宽度相对差','平均绝对差/MCSE和','差>2×MCSE和的比例'],sensitivity)}

A 与 B 的正式样本预算不同，故另以已有 seed0 先导与 B 进行等预算比较。技术接口档案的对照只供流程测试。上述条件后验分别报告，比较范围限于指定的两个固定 MAP 特征基。

## 归档

各组目录提供联合后验样本、参数与状态曲线、含噪预测、逐步诊断、每 25 个正式样本块及图件。comparison 提供 V3、V4、V5 先导和正式对比、逐段敏感性、区间比较及绘图原值。图件实际字体见每组 figure_metadata.json。
"""
    (out/"V5_formal_report_zh.md").write_bytes(text.encode("utf-8"))
