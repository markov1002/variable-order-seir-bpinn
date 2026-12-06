# Variable-order fractional SEIR BPINN reproduction package

This repository accompanies *Variable-order fractional SEIR models via Bayesian physics-informed neural networks: Order misspecification, parameter identification and probabilistic forecasting*. It covers synthetic inverse problems, order cross-identification, historical fits to two national series, frozen-subsystem reproduction numbers, and rolling probabilistic forecasts. [中文说明](README_zh.md) · [Paper figures and tables](docs/PAPER_CODE_MAPPING.md) · [MIT License](LICENSE)

## Setup and verification

Use Python 3.9.23 with the versions pinned in `requirements.txt`. Install from the package root.

```sh
conda env create -f environment.yml
conda activate amm-reproduction
# Or install into an existing Python 3.9.23 environment:
python -m pip install -r requirements.txt

python -B scripts/prepare_data.py
python -B tests/smoke.py
```

The smoke suite checks frozen data, Stage 1 frozen MAP/Fisher inputs, the Stage 2 design, Stage 3 model objectives and priors, Stage 4 threshold interpolation, Stage 5 forecasting and Appendix A. It uses a temporary copy. Formal training and sampling have separate entry points. Windows users may use the same Python commands from an activated Conda PowerShell. [Reproduction test results](REPRODUCTION_TEST_REPORT_zh.md)

Both frozen national CSVs are bundled. The source downloads and transformations reproduced each CSV byte for byte. The source dataset terms, four output columns, dates and SHA-256 hashes are documented. [Data preparation and attribution](data/DATA_SOURCES.md)

## Formal modules

| Stage / paper section | Working directory | Main command and output |
|---|---|---|
| 1 V5-Fix1, §4.2 | `Stage1_Synthetic_BPINN_V5` | `python -B spline_frac_seir_bpinn_v5.py chain --group A --chain 0`. A/B chain draws, recovery curves, conditional credible intervals and trajectory correlation |
| 2 formal_v3, §§4.3–4.5 | `Stage2_Cross_Identification` | `python -B -m scripts.run_formal --stage train --jobs 1`. 27 paired deterministic fits and one BDF control |
| 3 EqWeight, §§5.1–5.3 | `Revision_Stage3_EqWeight/stage3_eqweight_hpc` | `python -B -m src.run_full Italy_M0`. Six MAP/NUTS fits, I/R diagnostics and within-window information criteria |
| 4 EqWeight, §5.4 and S1 | `Revision_Stage4_EqWeight` | `run_stage4_eqweight_update.py --archive ... --out ...`. Frozen effective R, stability labels, three dates and intervals |
| 5 EqWeight, §6 and S5 | `Stage5_Rolling_Probabilistic_Forecasting/official_code_and_config` | `python -B -m src.runner --task-index 0`. 30 rolling fits, anchored probabilistic forecasts and WIS/CRPS/coverage |

Run the table commands inside their working directories. The appendix and supporting scripts use paths relative to the package root or explicit command-line paths. Use a separate writable results directory where supported. The table below and [workflows](docs/WORKFLOWS.md) identify the required outputs and where heavy arrays belong.

### Running and reporting

1. **Stage 1.** Run chain indices 0–3 for groups A and B, then `python -B spline_frac_seir_bpinn_v5.py aggregate`. Frozen MAP seeds are 0 and 1. The chain seeds are 11, 22, 33 and 44. A/B retain 2,000/500 draws per chain after 1,000 warmup iterations. The V5-Fix1 sampler imports the bundled reference implementation under `inputs/`. The package contains the original synthetic data, both MAPs and geometry arrays.
2. **Stage 2.** Run `--stage prepare` for the observation and initialization checks. Run `--stage train`, followed by `--stage report`. Seeds 2025–2027 generate paired observations, and seeds 1–3 initialize the fits. The D0 backward-difference control uses seeds 2024/0. Formal AIC/BIC and BDF use the archived formal observation and comparator inputs. Grid, 3% noise and I-only checks use the three `Revision_*` directories and read the formal D2 runs.
3. **Stage 3.** Execute `src.run_full` for Italy_M0/M1/M2 and Malaysia_M0/M1/M2. `python -B -m src.public_archive_report --results results --out paper_products` reads the six accepted runs and produces the comparison tables and plot panels. Its same-day PSIS-LOO and WAIC refer to the fixed conditional posterior. To transfer the six dense arrays to Stage 4 use `scripts/package_stage3_results.py` from the package root.
4. **Stage 4.** Supply the EqWeight archive to `--archive`. Use the regenerated package above or the archived source identified by SHA-256 in [workflows](docs/WORKFLOWS.md). `--out` receives the formal frequency, crossing-date and posterior outputs. Pair Stage 4 only with Stage 3 EqWeight data and model configurations.
5. **Stage 5.** Run `python -B -m src.verify_package`, the verification entry in S5. It uses a bundled frozen MAP/Laplace regression fixture and can inspect the full archived four-case fixture if supplied separately. The formal task indices are 0–29. The Italian origins are days 43/53/63/73/83 and the Malaysian origins are 81/101/121/141/161. The base seeds are 31000 (MAP) and 92000 (prediction). The chain seeds are 11, 22, 33, 44. After the 30 validated runs, `python -B -m src.baselines` runs Persistence, ETS and MLP, and `python -B -m src.aggregate --require-complete` builds the summaries. Supplemental scoring combines the formal `forecast.npz` files with Recent7 evaluation for daily net removals.

[Run commands, artifact contracts and troubleshooting](docs/WORKFLOWS.md) also covers L1, dynamics, prior sensitivity and Appendix A.

## Computing resources

The formal reference uses CPU float64. GPU execution was not assessed, and the frozen device configuration is CPU. Recorded per-chain peak RSS was 1.58–1.85 GiB in Stage 3 and 1.49–3.77 GiB in Stage 5. Four concurrent chains also need headroom for the coordinator, MAP/Fisher calculations and forecast arrays. Stage 3's longest recorded chain took about 108 minutes. Among completed Stage 5 chains the maximum was about 65 minutes. Full reproduction includes optimization, file I/O, queue time and in Stage 5 two higher-budget jobs. The [workflows](docs/WORKFLOWS.md) describe the Slurm arrays and local checks.

## License and provenance

Code is released under the [MIT License](LICENSE); dataset terms and attribution are documented in [data/DATA_SOURCES.md](data/DATA_SOURCES.md). Model source, input, and output SHA-256 digests are recorded in `SOURCE_MANIFEST.csv` and `SHA256SUMS`. Large archived posterior chains and full prediction arrays are stored outside the repository due to GitHub file-size limits and can be regenerated with the commands above or requested from the corresponding author. See [CODE_AUDIT_REPORT_zh.md](CODE_AUDIT_REPORT_zh.md) and [docs/PAPER_CODE_MAPPING.md](docs/PAPER_CODE_MAPPING.md) for details.
