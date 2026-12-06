"""Formal scoring, macro results, MCMC gate verification and automatic 30-cutoff aggregation."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from .baselines import baselines, METHODS
from .fix1.common import write_csv, write_json
from .fix1.geometry import arrays
from .fix1.workflow import lock, set_threads
from .metrics import score
from .ranking_gate import (
    DIAGNOSTIC_FIELDS, RANK_FIELDS, cutoff_gate, diagnostic_inputs, formal_ranking, is_gate_input,
    model_eligibility, valid_number,
)
from .windows import ROOT, RESULTS, MODEL, official, tasks, read, sha


def write_rows(path, rows, fields=None):
    if not rows and fields is None:
        raise ValueError(f"No rows for {path}")
    names = list(fields) if fields is not None else list(dict.fromkeys(k for r in rows for k in r))
    write_csv(path, [names] + [[r.get(k) for k in names] for r in rows])


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def evaluate_task(task, base):
    out = task.path(base)
    x = load_npz(out / "forecast.npz")
    y = x["actual"]
    rule = str(x["selected"])
    rows = []
    for kind in ("R0", "R1", "selected"):
        choices = rule if kind == "selected" else kind
        pred = x[f"predictive_{choices}"]
        info = read(out / "forecast_solver.json")["rules"][choices]
        for horizon in (7, 14):
            for j, target in enumerate("IR"):
                obs = y[:horizon, j]
                all_draws = pred[:, :horizon, j]
                valid = np.isfinite(all_draws).all()
                values = score(all_draws.mean(axis=0), obs, all_draws) if valid else {
                    k: None for k in ("RMSE", "MAE", "WIS", "CRPS", "PICP95", "MPIW95")}
                if valid and target == "I":
                    mean = all_draws.mean(axis=0)
                    values.update(peak_day_error=int(abs(mean.argmax() - obs.argmax())),
                                  peak_height_error=float(abs(mean.max() - obs.max())))
                rows.append(dict(country=task.country, model=task.model, origin=task.label, cutoff=task.cutoff,
                                 horizon=horizon, target=target, rule=kind, selected_rule=rule,
                                 forecast_valid=bool(valid), failed_draws=info["failure_count"], **values))
    return rows


def baseline_rows(task, destination):
    dates, counts = official(task.country)
    path = destination / task.country / task.label / "baseline.npz"
    if not path.exists():
        arrays(path, **baselines(counts[:task.cutoff + 1].copy(), task.rng_seed))
    values = load_npz(path)
    y = counts[task.cutoff + 1:task.cutoff + 15]
    scored = []
    for name in METHODS:
        for h in (7, 14):
            pred = values.get(f"{name}_{h}_samples")
            for j, target in enumerate("IR"):
                x = values[f"{name}_point"][:h, j]
                dist = pred[..., j] if pred is not None else None
                scored.append(dict(country=task.country, model=name, origin=task.label, cutoff=task.cutoff,
                                   horizon=h, target=target, rule="selected", selected_rule="",
                                   forecast_valid=True, probability_available=dist is not None,
                                   internal_residual_origins=int(values[f"{name}_{h}_origins"]),
                                   **score(x, y[:h, j], dist)))
    return scored


KEYS = ("country", "model", "horizon", "target", "rule")
METRICS = ("RMSE", "MAE", "PICP95", "MPIW95", "CRPS", "WIS", "peak_day_error", "peak_height_error")


def macro(rows):
    group = defaultdict(list)
    for row in rows:
        group[tuple(row[k] for k in KEYS)].append(row)
    out = []
    for key, records in group.items():
        row = dict(zip(KEYS, key))
        row["origins"] = len(records)
        for name in METRICS:
            vals = [r.get(name) for r in records if r.get(name) is not None]
            row[name] = float(np.mean(vals)) if vals else None
            row[name + "_origins"] = len(vals)
        out.append(row)
    return out


def skill(rows):
    key = lambda r: tuple(r[k] for k in ("country", "origin", "horizon", "target", "rule"))
    baseline = {key(row): row for row in rows if row["model"] == "M0"}
    output = []
    for r in rows:
        if r["model"] in ("M1", "M2"):
            ref = baseline[key(r)]
            scored = {f"{m}_skill": 1 - r[m] / ref[m] if r[m] is not None and ref[m] and ref[m] > 0 else None
                      for m in ("WIS", "CRPS")}
            output.append(dict(**{k: r[k] for k in (*KEYS, "origin", "cutoff")}, **scored,
                               diagnostic_status=r.get("diagnostic_status"),
                               eligibility_status=r.get("eligibility_status"),
                               ranking_eligible=r.get("ranking_eligible"),
                               reference_diagnostic_status=ref.get("diagnostic_status"),
                               reference_ranking_eligible=ref.get("ranking_eligible")))
    return output


def groups_ready(results_root=RESULTS):
    """Verify all 30 formal cutoff receipts (supporting both 6-group and 30-array HPC execution)."""
    base = results_root / "formal"
    all_tasks = list(tasks())
    for name in sorted({t.name for t in all_tasks}):
        expected = {}
        for task in (t for t in all_tasks if t.name == name):
            out = task.path(base)
            receipt = out / "completed.json"
            if not receipt.exists():
                return False
            marker = read(receipt)
            if marker["smoke"] or marker["group"] != task.name or marker["origin"] != task.label:
                return False
            hashes = marker["hashes"]
            if not {"forecast.npz", "forecast_solver.json", "rule_selection.json"} <= hashes.keys():
                raise ValueError(f"Incomplete forecast receipt {out}")
            for artifact, digest in hashes.items():
                if not is_gate_input(artifact) and sha(out / artifact) != digest:
                    raise ValueError(f"Invalid forecast artifact {out / artifact}")
            expected[task.label] = sha(receipt)
        group_path = results_root / "groups" / f"{name}.json"
        payload = {"group": name, "origins": expected}
        if not group_path.exists():
            write_json(group_path, payload)
        elif read(group_path) != payload:
            write_json(group_path, payload)
    return True


def build_results(base, dest, *, fixture=False):
    from .figures import figures
    rows, baseline, sampling, numerical, rule, map_rows, gates = [], [], [], [], [], [], []
    for task in tasks():
        out = task.path(base)
        ident = dict(country=task.country, model=task.model, origin=task.label, cutoff=task.cutoff)
        gate, chains = cutoff_gate(task, out)
        gates.append(gate)
        diag = gate["diagnostic_status"]
        rows.extend(dict(r, diagnostic_status=diag) for r in evaluate_task(task, base))
        for r in chains:
            sampling.append(dict(
                r, **ident, rank_rhat=gate["max_rhat"],
                bulk_ess=gate["min_bulk_ess"], tail_ess=gate["min_tail_ess"],
                failed_variables=gate["failed_diagnostic_variables"],
                diagnostics_passed=diag == "PASS", diagnostic_status=diag,
                tree_depth_warning=gate["tree_depth_warning"], failure_reason=gate["failure_reason"],
            ))
        for k, r in read(out / "forecast_solver.json")["rules"].items():
            numerical.append(dict(**ident, rule=k, **{p: v for p, v in r.items() if p != "solver_failures"},
                                  failure_log=f"{task.country}/{task.model}/{task.label}/forecast_solver.json"))
        sel = read(out / "rule_selection.json")
        for k, r in sel["rules"].items():
            rule.append(dict(**ident, rule=k, selected=sel["selected"], inner_end=sel["train_end"],
                             reason=sel["reason"], laplace_draws=sel["draws"], **r))
        for label, folder in (("outer", out), ("inner", out / "inner")):
            mt = read(folder / "map/metrics.json")
            dims = read(folder / "parameter_layout.json")
            map_rows.append(dict(
                **ident, layer=label, **mt["optimization"], objective=mt["best_loss"],
                fit_I_RMSE=mt["observation"]["I"]["rmse_people"], fit_R_RMSE=mt["observation"]["R"]["rmse_people"],
                fixed_dim=dims["fixed_dim"], free_dim=dims["free_dim"],
                **{f"{k}_residual_rms": v["raw_rmse"] for k, v in mt["physical"].items()},
            ))
        if task.model == "M0":
            baseline.extend(baseline_rows(task, dest / "baselines"))
    dest.mkdir(parents=True, exist_ok=True)
    eligibility = model_eligibility(gates)
    by_model = {(r["country"], r["model"]): r for r in eligibility}
    for r in rows:
        model = by_model[r["country"], r["model"]]
        r.update(eligibility_status=model["eligibility_status"], ranking_eligible=model["ranking_eligible"])
    for r in baseline:
        r.update(diagnostic_status="NOT_APPLICABLE", eligibility_status="NOT_APPLICABLE", ranking_eligible=None)
    all_rows = rows + baseline
    summaries = macro(all_rows)
    for r in summaries:
        model = by_model.get((r["country"], r["model"]))
        for k in ("diagnostic_status", "eligibility_status", "ranking_eligible"):
            r[k] = model[k] if model else None if k == "ranking_eligible" else "NOT_APPLICABLE"
    scores = skill(rows)
    ranking = formal_ranking(summaries, eligibility)
    sets = dict(
        metrics_by_cutoff=all_rows, metrics_macro=summaries, skill_scores=scores, rule_selection=rule,
        mcmc_diagnostics=sampling, solver_diagnostics=numerical, map_diagnostics=map_rows, baselines=baseline,
        diagnostics_gate=gates, model_eligibility=eligibility, formal_ranking=ranking,
    )
    field_order = {"diagnostics_gate": DIAGNOSTIC_FIELDS, "formal_ranking": RANK_FIELDS}
    for name, vals in sets.items():
        write_rows(dest / f"rolling_forecast_{name}.csv", vals, field_order.get(name))
    audit_csv = ROOT / "reports/rolling_forecast_leakage_audit.csv"
    if audit_csv.is_file():
        (dest / "rolling_forecast_leakage_audit.csv").write_bytes(audit_csv.read_bytes())
    figures(dest, base)
    report(dest, summaries, gates, eligibility, ranking, numerical, fixture)
    return len(all_rows)


def report(dest, summaries, gates, eligibility, ranking, numerical, fixture):
    lines = [
        "# 第五阶段滚动短期概率预测研究报告（eqweight 正式版）", "",
        "本报告由逐截点正式结果、原始观测和原生预测样本自动生成。" if not fixture else "这是专用输出测试夹具，数值不属于正式实验。", "",
        "## 目的与数据", "",
        "比较两国分别五个截点、两种跨度（7 天、14 天）下的整数阶（M0）、常数阶（M1）和变阶（M2）SEIR-BPINN。I/R 为原始日观测，S/E 为潜变量。",
        "意大利 98 天，马来西亚 176 天。完整预测窗口和训练终点见实验配置。", "",
        "## 因果后验与动力学（eqweight 锁定协议）", "",
        "每个截点独立训练前缀 MAP，固定隐藏层及初值门控，采用标准等权异方差高斯似然（活跃感染 I 亚线性方差缩放、累计移除 R 比例方差缩放）、"
        "Cox–de Boor 单节点右边界零斜率条件先验、均值保持分数阶先验、条件 Fisher 几何与白化 Pyro NUTS。"
        "内层提前七天重估前缀 MAP 和 Laplace 几何，按等权标准化 WIS 冻结 R0/R1 延续规则。",
        "M0 从截点态以隐式欧拉推进，M1/M2 在 0.25 天均匀重构网格保留全域历史，使用逐行当前阶数 L1 核及区间阻尼 Newton。"
        "预测分布锚定于截点真实观测 y_obs(t_c)，并叠加严格因果的 h 步经验新息离散度。", "",
        "## 原始预测指标与覆盖表现", "",
        "下表展示主规则的描述性汇总。R0、R1、主规则及 WIS/CRPS skill 全部写入 CSV，诊断状态单列。",
        "诊断不通过的原始预测指标继续保留。", "",
        "|国家|模型|预测天数|舱室|WIS|CRPS|原生95%包含|区间宽度|有概率评分的截点|诊断状态|",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]

    def f(x):
        return "缺失" if x is None else f"{x:.4g}"

    for r in summaries:
        if r["rule"] == "selected":
            lines.append(
                f"|{r['country']}|{r['model']}|{r['horizon']}|{r['target']}|{f(r['WIS'])}|{f(r['CRPS'])}|"
                f"{f(r['PICP95'])}|{f(r['MPIW95'])}|{r['WIS_origins']}|{r['diagnostic_status']}|"
            )
    lines.extend([
        "", "## NUTS 诊断与正式排名资格", "",
        f"每截点需要 {MODEL['chains']} 条已完成的正式链，基准预算各 {MODEL['samples']} 个样本（预热 {MODEL['warmup']} 步，目标接受率 {MODEL['target_accept']}；"
        "临界截点在严格保持同一后验目标不变的前提下自动执行自适应步长与样本加密升级至 3200/4000 样本、目标接受率 0.975/0.99），"
        "正式发散为零，最大秩归一化 R-hat 不超过 1.01，"
        "最小 Bulk/Tail ESS 均至少为 400，且所需诊断有效。缺失或无效为 INCOMPLETE，越界为 FAIL。",
        "每个国家的每个模型须有五个 PASS 才可正式排名。树深触顶单独警告，包含每链次数、比例及树深上限。",
        "单独触顶可与 PASS 同时出现。", "",
        "|国家|模型|PASS|FAIL|INCOMPLETE|排名资格|",
        "|---|---|---:|---:|---:|---|",
    ])
    for r in eligibility:
        lines.append(
            f"|{r['country']}|{r['model']}|{r['passed_cutoffs']}|{r['failed_cutoffs']}|"
            f"{r['incomplete_cutoffs']}|{r['eligibility_status']}|"
        )
    lines.extend([
        "", "## 暂定成绩顺序", "",
        "以下按五截点主规则汇总分值列出描述性顺序。该顺序供比较原始表现，正式比较使用下一节的资格门控。", "",
    ])
    for country in ("Italy", "Malaysia"):
        for h in (7, 14):
            for target in "IR":
                for m in ("WIS", "CRPS"):
                    ready = sorted(
                        (r for r in summaries if r["country"] == country and r["horizon"] == h and r["target"] == target
                         and r["rule"] == "selected" and r[f"{m}_origins"] == 5 and valid_number(r[m])
                         and r["model"] in ("M0", "M1", "M2")),
                        key=lambda r: (r[m], r["model"]),
                    )
                    values = "、".join(f"{r['model']} {f(r[m])} [{r['eligibility_status']}]" for r in ready) or "五截点评分不足"
                    lines.append(f"- {country} {h} 天 {target} {m}，{values}。")
    lines.extend([
        "", "## 最终正式模型比较", "",
        "正式比较只使用有资格且有五截点有效评分的模型。至少需要两个可比较模型才给出名次。同分并列。"
        "三种规则各自排名。以下展示主规则，完整结果见 rolling_forecast_formal_ranking.csv。", "",
    ])
    for country in ("Italy", "Malaysia"):
        eligible = [r["model"] for r in eligibility if r["country"] == country and r["ranking_eligible"]]
        if not eligible:
            lines.append(f"- {country} · NO_FORMAL_RANKING_AVAILABLE。")
        elif len(eligible) == 1:
            lines.append(f"- {country} · SINGLE_ELIGIBLE_MODEL。仅 {eligible[0]} 具备资格，无法进行模型间比较。")
        else:
            selected = [r for r in ranking if r["country"] == country and r["rule"] == "selected"]
            buckets = defaultdict(list)
            for r in selected:
                buckets[r["horizon"], r["target"], r["metric"]].append(r)
            for (h, target, m), records in buckets.items():
                ranked = sorted((r for r in records if r["rank"] is not None), key=lambda r: r["rank"])
                result = "、".join(f"第 {r['rank']} 名 {r['model']}（{f(r['score'])}）" for r in ranked)
                lines.append(f"- {country} {h} 天 {target} {m}，{result or '可比较模型不足'}。")
    broken = [f"{r['country']}/{r['model']}/{r['origin']}" for r in gates if r["diagnostic_status"] != "PASS"]
    warned = [
        f"{r['country']}/{r['model']}/{r['origin']} {r['tree_depth_hits']} 次 ({r['tree_depth_hit_rate']:.2%})"
        for r in gates if r["tree_depth_warning"]
    ]
    fail = sum(r["failure_count"] for r in numerical)
    lines.extend([
        "", "## 诊断与求解失败", "",
        f"采样质量未通过的截点共 {len(broken)} 组。" + ("、".join(sorted(broken)) if broken else ""),
        f"触及树深上限的截点共 {len(warned)} 组。" + ("、".join(warned) + "。" if warned else ""),
        f"两延续规则共记录 {fail} 个失败样本。相关分布整列保持缺失，原始样本和失败定位单独保留。",
        "短期样本外滚动窗口可能重叠。五截点先分开计分再宏平均，两国和两跨度各自解读。",
        "结果条件于固定隐藏层、初值门控及固定动力学参数，各区间为原生分位数。七天择规则只反映每一截点唯一内层伪预测窗口。",
        "", "## 复现", "",
        "运行入口与作业、失败续跑、方法和输出清单位于 README.md 与 HPC_PORTING_GUIDE.md。全部 30 组明细见 rolling_forecast_metrics_by_cutoff.csv。", "",
    ])
    (dest / "Stage5_Rolling_Probabilistic_Forecasting_Report_zh.md").write_text("\n".join(lines), encoding="utf-8")


AGGREGATION_PROTOCOL = "stage5-eqweight-nuts-ranking-gate-v1"


def summary_destination(results):
    standard = results / "summary"
    if standard.exists() and any(standard.iterdir()) and not (standard / "aggregation_protocol.json").is_file():
        return results / "summary_eqweight"
    return standard


def if_ready(results_root=RESULTS):
    set_threads()
    with lock(results_root / "aggregation.lock"):
        if not groups_ready(results_root):
            return False
        dest = summary_destination(results_root)
        protocol = dest / "aggregation_protocol.json"
        if dest.exists() and any(dest.iterdir()) and (not protocol.exists() or read(protocol) != {"protocol": AGGREGATION_PROTOCOL}):
            raise ValueError(f"Refusing to overwrite existing summary outputs in {dest}")
        if not protocol.exists():
            write_json(protocol, {"protocol": AGGREGATION_PROTOCOL})
        base = results_root / "formal"
        inputs = diagnostic_inputs(tasks(), base)
        marker = dest / "summary_completed.json"
        refresh = dest / "summary_refresh.json"
        if marker.exists():
            saved = read(marker)
            if not refresh.exists() and not all((dest / n).is_file() and sha(dest / n) == v for n, v in saved["hashes"].items()):
                raise ValueError("Summary integrity mismatch")
            if not refresh.exists() and saved.get("diagnostic_inputs") == inputs:
                return True
            if not refresh.exists():
                write_json(refresh, {"diagnostic_inputs": inputs})
        count = build_results(base, dest)
        names = [protocol] + list(dest.glob("*.csv")) + list(dest.glob("*.md")) + list((dest / "figures").glob("*"))
        write_json(marker, dict(
            groups=6, origins=30, rows=count,
            diagnostic_inputs=inputs,
            hashes={p.relative_to(dest).as_posix(): sha(p) for p in names},
        ))
        refresh.unlink(missing_ok=True)
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=None, help="Optional override for output results directory")
    p.add_argument("--require-complete", action="store_true", help="Exit with code 2 if any of the 30 cutoffs is not yet complete")
    args = p.parse_args()
    results_root = args.results_dir.resolve() if args.results_dir else RESULTS
    os.environ["STAGE5_RESULTS_DIR"] = str(results_root)
    if not if_ready(results_root):
        print("Waiting for all 30 validated formal cutoffs")
        if args.require_complete:
            sys.exit(2)


if __name__ == "__main__":
    main()
