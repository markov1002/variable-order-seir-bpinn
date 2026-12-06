#!/usr/bin/env bash
# Submit with site-specific sbatch flags, then give this script 1, 3 or 5.
set -euo pipefail
script="${BASH_SOURCE[0]}"
[[ "$script" == */* ]] || script="./$script"
root="${SLURM_SUBMIT_DIR:-$(cd -- "${script%/*}/.." && pwd)}"
python_bin="${PYTHON:-python}"
index="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:?Supply stage 1, 3 or 5}" in
  1)
    (( index >= 0 && index <= 7 ))
    cd "$root/Stage1_Synthetic_BPINN_V5"
    group=A
    if (( index >= 4 )); then group=B; fi
    exec "$python_bin" -B spline_frac_seir_bpinn_v5.py chain --group "$group" --chain "$((index % 4))"
    ;;
  3)
    (( index >= 0 && index <= 5 ))
    cd "$root/Revision_Stage3_EqWeight/stage3_eqweight_hpc"
    groups=(Italy_M0 Italy_M1 Italy_M2 Malaysia_M0 Malaysia_M1 Malaysia_M2)
    exec "$python_bin" -B -m src.run_full "${groups[index]}"
    ;;
  5)
    (( index >= 0 && index <= 29 ))
    cd "$root/Stage5_Rolling_Probabilistic_Forecasting/official_code_and_config"
    exec "$python_bin" -B -m src.runner --task-index "$index"
    ;;
  *) printf '%s\n' 'Valid stages are 1, 3 and 5.' >&2; exit 2 ;;
esac
