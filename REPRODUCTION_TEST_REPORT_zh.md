# AMM 复现代码端到端测试报告

2026 年 12 月 6 日。参考环境：Windows CPython 3.9.23、PyTorch 2.5.1（CPU，`float64`）、NumPy 1.26.4、SciPy 1.11.4、Pyro 1.9.1、ArviZ 0.17.1、xarray 2024.7.0、pandas 2.1.4、Matplotlib 3.8.0、psutil 7.1.3。测试均在隔离临时副本中执行。

## 执行结果（26 项自动检查 + L1 完整数值验证 + S4 官方后验对账）

- 语法与配置静态编译：98 个 Python 文件、62 个 JSON 配置文件全部通过。
- `tests/smoke.py` 全部 **26 项检查 100% PASS**：
  - `frozen` / `rebuild`：校验包内双国冻结 CSV，并由官方原始快照逐字节重建验证一致。
  - `deps`：全部科学计算依赖导入正常。
  - `stage1` / `stage2` / `stage2-baselines`：A/B 冻结几何加载、Stage 2 配对初始化及三份归档基准 CSV 校验通过。
  - `stage3` / `stage3-report` / `stage4` / `stage4-cli`：六组模型目标与先验本地验证、阈值下穿插值及 CLI 检查通过。
  - `stage5` / `stage5-cli` / `stage5-baselines` / `stage5-aggregation` / `forecast-eval`：60 窗口无泄漏审计与 Italy M2/O2 预测回归（`1e-7` 容差）通过。
  - `l1` / `l1-grid` / `l1-extra` + 独立完整运行 `verify_l1.py --root . --out runs/l1`：解析解收敛阶、合成前向轨迹与 Stage 5 保历史延拓全部通过。
  - `dynamics` / `dynamics-run`：使用包内默认附带的马来西亚窗口前 MAP 轨迹完整运行 `run_diagnostics.py --root . --out runs/dynamics`，生成经验有效移除率、敏感度与窗口前截断图表通过。
  - `prior` + 官方 Stage 3 后验归档实测：运行 `run_prior_posterior_alpha.py` 精确复现补充材料 `Table S1` 全部指标（先验尾质量 `9.75%` 及 `0.19%–1.71%`、`Pareto k` 为 `-0.098, -0.005, -0.123, +0.774`）。
  - `grid` / `noise` / `i-only` / `appendix-a` / `appendix-a-eval`：三个修订启动器 CLI、`M3` 嵌套 `M0` 预检及附录 A 四模型冻结 MAP 评测图表生成全部通过。
