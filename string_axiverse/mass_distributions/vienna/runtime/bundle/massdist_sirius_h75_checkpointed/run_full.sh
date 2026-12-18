#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin="${MASSDIST_PYTHON:-python}"
python_bin=$(command -v "$python_bin") || { echo "Activate the tested CYTools environment first." >&2; exit 1; }
workers="${MASSDIST_WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"
h11="${MASSDIST_H11:-75}"
polytopes="${MASSDIST_POLYTOPES:-100}"
triangulations="${MASSDIST_TRIANGULATIONS:-10}"
digits="${MASSDIST_DPS:-140}"
run_dir="${MASSDIST_RUN_DIR:-$source_dir/h${h11}_full_run}"
mkdir -p "$run_dir"
run_dir=$(cd -- "$run_dir" && pwd)
export MPLCONFIGDIR="$run_dir/.matplotlib"
mkdir -p "$MPLCONFIGDIR"

"$python_bin" -c 'import cytools, cvxopt, pyarrow; print("Pilot imports OK")'
"$python_bin" "$source_dir/massdist_array.py" prepare --output "$run_dir" \
  --h11 "$h11" --polytopes "$polytopes" --triangulations "$triangulations" \
  --sample-cache "${MASSDIST_SAMPLE_CACHE:-$source_dir/sample_cache}" \
  --attempt-seconds "${MASSDIST_ATTEMPT_SECONDS:-600}" \
  --workers "$workers" --group-size "$polytopes" --dps "$digits"
cd "$run_dir"
"$python_bin" massdist_array.py solve --task 0 --workers "$workers" --dps "$digits"
"$python_bin" massdist_array.py collect --dps "$digits"
"$python_bin" MassDistSweep.py --plot-only "results_dps$digits/sweep_summary.json" --smooth-dex 2
printf 'Plot: %s/results_dps%s/mass_spectra_smooth_2dex.png\n' "$run_dir" "$digits"
