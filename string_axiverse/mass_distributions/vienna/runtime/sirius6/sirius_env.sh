#!/usr/bin/env bash
set -euo pipefail
umask 077
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$base"
if [[ -n "${MASSDIST_ENV:-}" ]]; then
    export PATH="$MASSDIST_ENV/bin:$PATH"
fi
export MPLCONFIGDIR="$base/.mpl" XDG_CACHE_HOME="$base/.cache" NUMBA_CACHE_DIR="$base/.numba"
export PYTHONPATH="$base/bundle:$base"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR"
