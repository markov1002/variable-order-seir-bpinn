#!/usr/bin/env bash
# Former site directives are supplied through local sbatch options.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Stage 3 package directory}"
python_bin="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$python_bin" -B -m src.run_full "${1:?Supply one EqWeight country/model group}"
