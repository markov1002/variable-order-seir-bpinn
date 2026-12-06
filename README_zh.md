# 变阶分数阶 SEIR–BPINN 论文复现代码库

本仓库对应论文 *Variable-order fractional SEIR models via Bayesian physics-informed neural networks: Order misspecification, parameter identification and probabilistic forecasting*，覆盖合成反演与观测辨识、意马两国历史拟合、冻结子系统有效再生数及滚动概率预测。 [English README](README.md) · [论文图表映射](docs/PAPER_CODE_MAPPING.md) · [MIT 许可证](LICENSE)

## 安装与快速核查

在解压后的目录执行。原环境为 Python 3.9.23，直接依赖版本见 `requirements.txt`。

```sh
conda env create -f environment.yml
conda activate amm-reproduction
# 已有独立 Python 3.9.23 环境时，可使用：
python -m pip install -r requirements.txt

python -B scripts/prepare_data.py
python -B tests/smoke.py
```

Windows 可使用已激活 Conda 环境的 PowerShell。轻量测试在临时副本检查依赖、配置、冻结数据、Stage 1 MAP/Fisher 加载、Stage 2 初始化、Stage 3 目标和先验、阈值插值、Stage 5 预测及附录 A。 [测试报告](REPRODUCTION_TEST_REPORT_zh.md)

两份冻结国别 CSV 已纳入包中。官方数据下载、再分发条款、字段、日期及重建方式见数据说明。下载后重建的文件与正式冻结文件逐字节一致。 [数据来源与 SHA-256](data/DATA_SOURCES.md)

## 五阶段入口与输出

| 阶段及论文位置 | 进入目录后运行 | 输出 |
|---|---|---|
| Stage 1 V5-Fix1，§4.2 | `Stage1_Synthetic_BPINN_V5` 中 `python -B spline_frac_seir_bpinn_v5.py chain --group A --chain 0` | A/B 条件后验、轨迹、可信区间和后验相关 |
| Stage 2 formal_v3，§§4.3–4.5 | `Stage2_Cross_Identification` 中 `python -B -m scripts.run_formal --stage train --jobs 1` | 27 组配对推断及 1 组 BDF 对照 |
| Stage 3 EqWeight，§§5.1–5.3 | `Revision_Stage3_EqWeight/stage3_eqweight_hpc` 中 `python -B -m src.run_full Italy_M0` | 六组历史 MAP/NUTS、诊断和同日 I/R 联合信息准则 |
| Stage 4 EqWeight，§5.4、S1 | `Revision_Stage4_EqWeight/run_stage4_eqweight_update.py` 加 `--archive` 和 `--out` | 冻结有效再生数、Matignon 核验、三类关键日期 |
| Stage 5 EqWeight，§6、S5 | `Stage5_Rolling_Probabilistic_Forecasting/official_code_and_config` 中 `python -B -m src.runner --task-index 0` | 30 个滚动任务的观测锚定预测和评分 |

- Stage 1 的 A、B 分别采用冻结的 MAP 种子 0 和 1。每组链编号 0–3，对应种子 11、22、33、44。A/B 每链正式抽样 2,000/500 次，预热各 1,000 次。两组结束后执行 `python -B spline_frac_seir_bpinn_v5.py aggregate`。
- Stage 2 用 `--stage prepare` 核对观测、种子和初始化。完成 `--stage train` 后用 `--stage report` 生成图表。三次配对使用数据种子 2025–2027、训练种子 1–3。BDF 对照用 2024/0。加密、3% 噪声及 I-only 各有独立目录，使用正式 D2 结果。
- Stage 3 分别运行 Italy_M0/M1/M2、Malaysia_M0/M1/M2。`python -B -m src.public_archive_report --results results --out paper_products` 生成同日联合 PSIS-LOO、WAIC、差值和后验图。Stage 4 的输入须为六组通过 EqWeight 第 0 档诊断的后验归档。
- Stage 5 运行 `python -B -m src.verify_package` 对应 Supplementary S5 入口。正式任务用 `--task-index` 逐项指定 0–29。意大利截点 43/53/63/73/83 天，马来西亚 81/101/121/141/161 天。MAP 基础种子 31000，预测 92000，链种子 11、22、33、44。完成后用 `src.baselines` 和 `src.aggregate --require-complete` 生成主评分，`Revision_Forecast_Evaluation/forecast_evaluation.py` 另对每日净移除和 Recent7 评分。
- Caputo–L1、动力学诊断、先验和附录 A 的输入、命令、输出及图表限制见 [工作流](docs/WORKFLOWS.md) 和 [图表映射](docs/PAPER_CODE_MAPPING.md)。

CPU 双精度是正式口径，基础检查可在普通 CPU 上执行。GPU 尚未核验。归档单链内存峰值约为 Stage 3 的 1.58–1.85 GiB、Stage 5 的 1.49–3.77 GiB。四链同时运行时还有 MAP/Fisher、本机协调进程及数组开销。归档最长单链约 108 分钟和 65 分钟，完整复现另含队列与后处理。Slurm 示例、环境和常见问题见 [工作流](docs/WORKFLOWS.md)。

代码采用 [MIT 许可证](LICENSE) 开源；附带数据集的来源署名与再分发条款见 [data/DATA_SOURCES.md](data/DATA_SOURCES.md)。各文件 SHA-256 校验和与溯源清单见 `SHA256SUMS`、`SOURCE_MANIFEST.csv` 及 [代码审计报告](CODE_AUDIT_REPORT_zh.md)。
