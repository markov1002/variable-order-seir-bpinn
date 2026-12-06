# AMM 复现代码公开版审计报告

2026 年 12 月 6 日。对应论文正式投稿版 V4 与 `SCI2_Final` 五阶段锁定基线。全部溯源文件、原始与公开版 SHA-256、字节数及适配说明见 [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv)。

## 模块覆盖与闭环状态

| 模块 | 正式来源 | 溯源文件数 | 说明与验证状态 |
|---|---|---:|---|
| Stage 1（§4.2） | `Stage1_Synthetic_BPINN_V5` 及冻结 V5-Fix1 数据/MAP/几何输入 | 27 | A/B 两组冻结 MAP 与 Fisher 几何原生加载通过；仅保留论文正式 A/B 汇总分支。 |
| Stage 2（§§4.3–4.5） | `Stage2_Cross_Identification` 与 `results_official_formal_v3` 基准表 | 44 | 配对初始化与 BDF 核对通过；已纳入 `alpha_metrics.csv`、`beta_metrics.csv`、`model_selection_scores.csv` 供修订评测直接读取。 |
| Stage 3（§§5.1–5.3） | `Revision_Stage3_EqWeight/stage3_eqweight_hpc` 与公开汇总入口 | 37 | 六组目标、梯度、似然、先验与档位验证通过；同日 `(I, R)` 联合条件 PSIS-LOO/WAIC 汇总脚本就绪。 |
| Stage 4（§5.4, S1） | `Revision_Stage4_EqWeight` 与冻结日期汇总 | 3 | CLI 与阈值下穿线性插值核验通过；接收 Stage 3 第 0 档后验归档。 |
| Stage 5（§6, S5） | `Stage5_Rolling_Probabilistic_Forecasting/official_code_and_config` | 46 | S5 验证入口（Italy M2/O2 MAP/Laplace 回归夹具）、60 窗口无泄漏审计、三类外部基线及 Recent7 评分全部就绪。 |
| 补充诊断与附录 A | 网格加密、3% 噪声、`I-only`、L1 验证、动力学诊断、先验敏感性、附录 A `M3` | 65 | 已内置马来西亚窗口前截断诊断轨迹（`Fig. S2(b)`）及 `arviz.psislw` 的 `Table S1` `Pareto k` 完整计算逻辑；附录 A 四模型冻结 MAP 对照直接可跑。 |

## 许可证、数据与安全核查

- **开源许可**：代码采用 [MIT License](LICENSE) 发布；附带的两份国别冻结 CSV（`italy_IR_98days.csv`、`malaysia_IR_176days.csv`）遵循各自官方公开数据许可条款，署名与重建方法见 [data/DATA_SOURCES.md](data/DATA_SOURCES.md)。
- **隐私与凭证脱敏**：对仓库全部文本与二进制文件（`.npz`、`.pt`）执行路径、主机名、集群账户及密钥模式扫描，**0 处个人路径或敏感信息残留**。
- **大体积后验产物说明**：因 GitHub 单文件与仓库体积限制，307,600 条正式 MCMC 后验样本及全量滚动预测数组不直接放入 Git 树，研究者可按 [docs/WORKFLOWS.md](docs/WORKFLOWS.md) 完整重算，或向通讯作者获取归档压缩包。
