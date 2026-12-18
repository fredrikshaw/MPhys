#!/bin/bash
# Keep the two sweep queues and public catalogue fetcher active for this login.
set -u
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out="$(dirname "$runtime")/data"
python="${MASSDIST_PYTHON:-$(command -v python3)}"
if [[ ! -x "$python" ]]; then
    echo "Python environment missing at $python" >&2
    exit 1
fi
export PYTHONPATH="$runtime/bundle/massdist_sirius_h75_checkpointed"
export MASSDIST_PYTHON="$python"
export MPLCONFIGDIR="$runtime/matplotlib" MPLBACKEND=Agg XDG_CACHE_HOME="$runtime/cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
fetch_pid=
runner_pid=
interrupted=0
trap 'interrupted=1' TERM INT
while [[ "$interrupted" == 0 && ! -f "$runtime/stop" ]]; do
    if [[ -z "$fetch_pid" ]] || ! kill -0 "$fetch_pid" 2>/dev/null; then
        /bin/bash "$runtime/fetch_catalog.sh" "$out" >> "$runtime/catalog-fetch.log" 2>&1 &
        fetch_pid=$!
    fi
    if [[ -z "$runner_pid" ]] || ! kill -0 "$runner_pid" 2>/dev/null; then
        "$python" -u "$runtime/run_sweep.py" >> "$runtime/coordinator.log" 2>&1 &
        runner_pid=$!
    fi
    sleep 10
done
if [[ "$interrupted" != 0 && -n "$runner_pid" ]] && kill -0 "$runner_pid" 2>/dev/null; then
    kill -TERM "$runner_pid"
fi
if [[ -n "$runner_pid" ]]; then
    wait "$runner_pid"
fi
if [[ -n "$fetch_pid" ]] && kill -0 "$fetch_pid" 2>/dev/null; then
    kill -TERM "$fetch_pid"
    wait "$fetch_pid"
fi
