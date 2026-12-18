#!/usr/bin/env bash
# Fetch pending public Vienna catalogue requests without expiring the sweep.
set -u
out="${1:?Usage: fetch_catalog.sh OUTPUT_DIRECTORY}"
inbox="$out/../runtime/catalog"
stop="$out/../runtime/stop"
python="${MASSDIST_PYTHON:-$(command -v python3)}"
# Avoid holding a long-lived stdout handle in the sync-provider directory.
log="${TMPDIR:-/tmp}/massdist-catalog-$(id -u).log"
exec >> "$log" 2>&1
mkdir -p "$inbox" || exit
shopt -s nullglob

while [ ! -f "$stop" ]; do
    for request in "$inbox"/pending_*; do
        [ -f "$stop" ] && exit 0
        name=${request##*/}
        [[ "$name" =~ ^pending_([1-9][0-9]{0,2})_(800|3200|12800|cornell)$ ]] || continue
        h=${BASH_REMATCH[1]}
        limit=${BASH_REMATCH[2]}
        ((h <= 491)) || continue
        failed="$inbox/failed_${h}_${limit}"
        if [[ "$limit" == cornell ]]; then
            result="$inbox/h${h}_cornell.json"
            if [ -s "$result" ] || "$python" -u "$out/../runtime/catalog.py" --timed-cornell "$out" "$h"; then
                rm -f "$failed"
                echo "Fetched h11=$h from pinned KS Cornell"
            else
                code=$?
                printf 'KS Cornell exit code %s\n' "$code" > "$failed"
            fi
            rm -f "$request"
            continue
        fi
        response="$inbox/h${h}_l${limit}.html"
        if [ ! -s "$response" ]; then
            temporary="$response.download"
            if curl -fLsS --connect-timeout 8 --max-time 120 --max-filesize 32000000 \
                "https://quark.itp.tuwien.ac.at/cgi-bin/cy/cydata.cgi?h12=$h&L=$limit" -o "$temporary"
            then
                if [ -s "$temporary" ] && mv -f "$temporary" "$response"; then
                    rm -f "$failed"
                    echo "Fetched h11=$h (limit $limit)"
                else
                    printf 'Empty response or failed to save download\n' > "$failed"
                fi
            else
                code=$?
                printf 'curl exit code %s\n' "$code" > "$failed"
                echo "Catalogue request failed for h11=$h (limit $limit)" >&2
            fi
            rm -f "$temporary"
        fi
        rm -f "$request"
    done
    sleep 3
done
