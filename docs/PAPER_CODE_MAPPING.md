# Paper-to-code mapping

Numbering follows the V4 main manuscript and its supplementary material. “Components” means the source data and plotting workflow can be regenerated with the stated inputs. Exact panel layout, labels and final typesetting may still require assembly. Full model fitting and sampling were outside the release checks.

| Main figure | Stage or analysis | Generator and required data | Reproduction scope |
|---|---|---|---|
| Fig. 1, conditional BPINN workflow | Methods §§2–3 | Stage 1 `v5_core.py`; Stage 3 `src/run_full.py`, `src/fix1/{model,conditioning,geometry,sampling}.py`; Stage 5 `src/{runner,forecast,solver}.py` | Method sources supplied. The conceptual diagram is a manually composed manuscript figure. |
| Fig. 2, synthetic recovery and conditional correlation | Stage 1 | `v5_aggregate.py`, `v5_figures.py` with group A `joint_posterior_samples.npz`, truth and model tensors in `inputs/data.npz`, and posterior summaries | Scientific components; archived chain arrays generated separately. |
| Fig. 3, D0/D1/D2 × M0/M1/M2 | Stage 2 | `scripts/run_formal.py --stage report`, `src/formal_figures.py`, paired curves and frozen truth in `data/evaluation`; archived `figure_data/formal_curves.csv` | Panel data and plotting code. Two-page manuscript assembly is external. |
| Fig. 4, removal sensitivity | Dynamics / Stage 2 | `Revision_Dynamics_Diagnostics/run_diagnostics.py` sensitivity function and Stage 2 D2 truth; `D2_alpha_scan.csv` | Archived curve data and full dynamics inputs supplied. |
| Fig. 5, I-only versus I/R | Stage 2 observation revision | `train_i_only.py` and `evaluate_identifiability.py`, D2-M2 predictions/checkpoints from Stage 2 and corresponding I-only fits | Requires the paired 1% archives generated in the workflows. |
| Fig. 6, grid refinement and 3% noise | Stage 2 grid/noise revisions | `Revision_Grid_Refinement/evaluate_revision.py`, `Revision_Noise_Robustness/evaluate_revision.py`, each run's `predictions.npz`, `final.pt` and Stage 2 1% fits | Components; combined panel arrangement assembled separately. |
| Fig. 7, Italy | Stage 3 | `src.public_archive_report`, three Italy `tier0/I_predictive.csv` and `R_predictive.csv` files and frozen Italy counts | Requires EqWeight fits; Stage 3 archive plot layout is a precursor to V4. |
| Fig. 8, Malaysia | Stage 3 | As above with the three Malaysia fits and frozen Malaysia counts | Requires EqWeight fits. |
| Fig. 9, two-country order and transmission | Stage 3 | `src.public_archive_report` and six `tier0/trajectories.csv` | Components; V4 axis presentation may differ. |
| Fig. 10, reproduction number and three dates | Stage 4 | `run_stage4_eqweight_update.py`, six qualifying Stage 3 EqWeight `joint_posterior.npz` arrays, EqWeight vendor configs and frozen I/R CSVs | Archive- or recomputation-dependent. |
| Fig. 11, Italy 14-day rolling forecasts | Stage 5 | `src/aggregate.py`, `src/figures.py`, formal Italy `forecast.npz` files for M0/M1/M2 and eligible origins | Components. |
| Fig. 12, Malaysia 14-day rolling forecasts | Stage 5 | Same scripts, formal Malaysia prediction arrays and original origins | Components. |
| Fig. 13(a), paired forecast WIS | Stage 5 and forecast evaluation | `src/figures.py`, `forecast_evaluation.py`, metrics by cutoff and shared-scope baselines | Separate plot components and archived score summaries. |
| Fig. 13(b), daily net removals | Forecast evaluation | `Revision_Forecast_Evaluation/forecast_evaluation.py`, formal draws, `delta_R_macro.csv` and Recent7 history | Components; archived score summary included. |
| Fig. A1, competing removal mechanism | Appendix A | `Supporting_Analysis/Appendix_A_M3/evaluate_m3.py` with frozen Italian EqWeight M0/M1/M2 MAPs and M3 MAP | Evaluator verified in a temporary copy. |

| Main table | Stage or analysis | Generator and required data |
|---|---|---|
| Table 1, stage design and checks | 1–5 | Assemble from frozen configs, archived stage summaries, and Stage 4 `stage4_verification.json`. This manuscript summary is manually assembled. |
| Table 2, synthetic accuracy and sampling | 1 | `v5_aggregate.py`, `v5_analysis.py`, both A/B group draws and same synthetic truth. Bundled JSON summaries and CSV diagnostics support numeric verification. |
| Table 3, cross-identification | 2 | `src/formal_analysis.py`, `src/formal_selection.py` with formal predictions, reproducible truth and observation manifests. Archived `formal_summary.csv` included. |
| Table 4, I-only/I/R | 2 observation revision | `evaluate_identifiability.py`, D2-M2 paired estimates and `paired_summary.csv`. |
| Table 5, grid/noise | 2 grid and noise revisions | Both `evaluate_revision.py` files with saved Stage 2 predictions, run configurations, metrics and checkpoints. |
| Table 6, real-data reconstruction | 3 | `src/posterior.py` with `map/metrics.json`, posterior predictive and residual CSVs, NUTS diagnostics; state and order posteriors in `trajectories.csv`. |
| Table 7, conditional PSIS-LOO and WAIC | 3 | `src.public_archive_report`, paired `log_likelihood_ir`, `theta`, `population`, `scored_dates` from six EqWeight arrays. Archived `within_eqweight_ic.csv` and `paired_elpd.csv` included. |
| Table 8, dates and lags | 4 | `run_stage4_eqweight_update.py` → `three_key_dates_R12.csv` (archived copy included), EqWeight dense draws and official I peaks. |
| Table 9(a), full-origin state scores | 5 | `src/metrics.py`, `src/aggregate.py` and supplemental evaluator; validated formal forecasts and common five-model rows. |
| Table 9(b), shared valid Italy origins | 5 | `forecast_evaluation.py` and archived `fair_model_comparison.csv`; common-origin masks and stage baseline availability. |
| Table 9(c), daily net removal | Forecast evaluation | `forecast_evaluation.py` with observation-path differences, original formal forecasts, `delta_R_macro.csv` and Recent7. |
| Table A1, MAP comparisons | Appendix A | `evaluate_m3.py` → `tables/model_comparison.csv`. Shipped frozen four MAP fits, validated in a separate copy. |

| Supplementary item | Generator / data | Status |
|---|---|---|
| Fig. S1(a–b), L1 and history-preserving continuation | `Revision_L1_Verification/verify_l1.py`; analytic functions, Stage 2 D2 fine-grid truth, Stage 1 reference and executable Stage 5 solver | Individual panels available. The shipped reference tables give numeric anchors. |
| Fig. S2(a), empirical removal rate | `run_diagnostics.py`, verified raw national case/death inputs and frozen windows | Components from source snapshots; see workflow prerequisites. |
| Fig. S2(b), pre-window contribution | `run_diagnostics.py`, Malaysia raw history plus bundled `Revision_Dynamics_Diagnostics/inputs/malaysia_m2_prewindow_map_trajectory.csv` | Reproducible from raw national snapshots and bundled trajectory; archived summary included. |
| Fig. S3(a), residual ACF | `src.public_archive_report`, six EqWeight `residual_acf.csv` files | Components. |
| Fig. S3(b), prior/posterior | `run_prior_posterior_alpha.py` plus EqWeight Malaysia M1 posterior; induced density and PSIS-weighted summary | Script covers distribution components and PSIS diagnostics. |
| Fig. S4(a–b), ranks and interval misses | `forecast_evaluation.py` with 30 predictions, baseline archives and original windows | Components; archived score, leave-one-out and coverage summaries included. |
| Table S1, alternative-prior sensitivity | `run_prior_posterior_alpha.py`, archived Malaysia M1 draws, `malaysia_m1_boundary_prior_sensitivity.csv` and `malaysia_m1_is_weight_diagnostics.csv` | Reproduces induced priors, Kish ESS, weight shares and PSIS Pareto-k diagnostics (`arviz.psislw`). Bundled CSVs included. |
| Table S2, MAP objective components | M3 `evaluate_m3.py`, the archived EqWeight and M3 MAPs | Evaluated against `tables/map_objective_components.csv`. |

For exact reproduction of the final PDF composition use the approved submission figures. Figure generation in this package is separate from editorial layout and raster placement.
