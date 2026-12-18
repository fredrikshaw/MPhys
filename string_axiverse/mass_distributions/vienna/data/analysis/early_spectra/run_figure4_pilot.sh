#!/usr/bin/env bash
set -euo pipefail

# Put this file beside figure4_h30_pilot.json in the shared pilot directory.
# Optional environment variables: MASSDIST_IMAGE (a compatible .sif),
# MASSDIST_PYTHON (Python executable), SLURM_PARTITION, and SLURM_TIME.

workdir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$workdir"

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

[[ -r figure4_h30_pilot.json && -r samples/h11_30.parquet ]] ||
    fail "Put this launcher in the extracted pilot directory beside figure4_h30_pilot.json."

make_runner() {
    # The login home is not mounted on the compute node.
    export XDG_CACHE_HOME="$workdir/.runtime-cache"
    export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
    export MPLBACKEND=Agg
    mkdir -p "$MPLCONFIGDIR"
    if [[ -n "${MASSDIST_IMAGE:-}" ]]; then
        [[ -r "$MASSDIST_IMAGE" ]] || fail "Cannot read container image $MASSDIST_IMAGE."
        local runtime
        runtime=$(command -v apptainer || command -v singularity) ||
            fail "Load the cluster's Apptainer or Singularity module first."
        export APPTAINERENV_XDG_CACHE_HOME="$XDG_CACHE_HOME" SINGULARITYENV_XDG_CACHE_HOME="$XDG_CACHE_HOME"
        export APPTAINERENV_MPLCONFIGDIR="$MPLCONFIGDIR" SINGULARITYENV_MPLCONFIGDIR="$MPLCONFIGDIR"
        export APPTAINERENV_MPLBACKEND=Agg SINGULARITYENV_MPLBACKEND=Agg
        runner=("$runtime" exec --cleanenv --bind "$workdir:$workdir" "$MASSDIST_IMAGE" "${MASSDIST_PYTHON:-python3}")
    else
        runner=("${MASSDIST_PYTHON:-python}")
        command -v "${runner[0]}" >/dev/null 2>&1 ||
            fail "Activate a compatible Python environment or set MASSDIST_IMAGE."
    fi
}

check_python() {
    "${runner[@]}" -c '
import sys
if sys.version_info < (3, 12):
    sys.exit("This pilot needs Python 3.12 or newer.")
from importlib.metadata import version
if version("cytools") != "1.4.12":
    sys.exit("This pilot was validated with CYTools 1.4.12.")
import cytools, cvxopt, gmpy2, matplotlib, mpmath, pyarrow, tqdm
from cytools.calabiyau import CalabiYau
assert hasattr(CalabiYau, "mori_cone_cap")
print("Pilot runtime OK")
' || fail "Pilot runtime check failed. Use a compatible Python environment or a supported container."
}

case "${1:-}" in
    --check)
        make_runner
        check_python
        ;;
    --compute)
        make_runner
        check_python
        "${runner[@]}" MassDistCluster.py run figure4_h30_pilot.json \
          --samples samples --all --jobs 4 --workers 1 --batch-size 1 --run-dir pilot-results
        "${runner[@]}" MassDistCluster.py collect figure4_h30_pilot.json \
          --batch-size 1 --run-dir pilot-results
        "${runner[@]}" MassDistSweep.py \
          --plot-only pilot-results/blocks_1/sweep_summary.json --smooth-dex 2
        printf 'Plot saved at %s/pilot-results/blocks_1/mass_spectra_smooth_2dex.png\n' "$workdir"
        ;;
    "")
        make_runner
        check_python
        command -v srun >/dev/null 2>&1 || fail "Slurm srun was not found."
        exec srun --partition="${SLURM_PARTITION:-CLUSTER}" --nodes=1 --ntasks=1 \
          --cpus-per-task=4 --time="${SLURM_TIME:-00:30:00}" --chdir="$workdir" \
          bash "$workdir/${BASH_SOURCE[0]##*/}" --compute
        ;;
    *)
        fail "Usage: bash run_figure4_pilot.sh [--check]"
        ;;
esac
