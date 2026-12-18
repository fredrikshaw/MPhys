#!/usr/bin/env bash
set -euo pipefail
[[ -r manifest.json ]] || { echo "Submit from the prepared directory or use sbatch --chdir." >&2; exit 1; }
set -- massdist_array.py solve --task "${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch --array}" \
  --workers "${SLURM_CPUS_PER_TASK:-4}"
if [[ -n "${MASSDIST_DPS:-}" ]]; then
  set -- "$@" --dps "$MASSDIST_DPS"
fi
exec "${MASSDIST_PYTHON:?Export the absolute path to the NAS Python executable}" "$@"
