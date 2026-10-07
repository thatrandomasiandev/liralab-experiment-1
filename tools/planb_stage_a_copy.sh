#!/usr/bin/env bash
#
# Copy only the blinded Plan B Stage A inputs from CARC.
# This script never requests an outcome CSV or scheduler log.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

bundle="$(mktemp -t planb-stage-a.XXXXXX.tar.gz)"
listing="$(mktemp -t planb-stage-a.XXXXXX.list)"
cleanup() {
    rm -f "$bundle" "$listing"
}
trap cleanup EXIT

ssh discovery 'bash -s' >"$bundle" <<'REMOTE'
set -euo pipefail

root="/project2/biyik_1165/jjt_373/LIRALab-Experiment-1"
cd "$root"

file_list="$(mktemp)"
cleanup() {
    rm -f "$file_list"
}
trap cleanup EXIT

find BPref/exp -type f \
    \( -name 'versions.json' \
       -o -name 'prefbuf_190000.npz' \
       -o -name 'archive_190000.npz' \
       -o -name 'reward_model_190000_0.pt' \
       -o -name 'reward_model_190000_1.pt' \
       -o -name 'reward_model_190000_2.pt' \) \
    \( -path '*/PEBBLE_planb_control_m0.2_fb1000*_seed*/*' \
       -o -path '*/PEBBLE_rime_walker_m0.2_fb1000*_seed*/*' \) \
    -print |
while IFS= read -r path; do
    case "$path" in
        */checkpoints/*)
            run="${path%/checkpoints/*}"
            ;;
        */versions.json)
            run="${path%/versions.json}"
            ;;
        *)
            continue
            ;;
    esac

    base="${run##*/}"
    seed="${base##*_seed}"
    case "$base" in
        PEBBLE_planb_control_m0.2_fb1000*)
            ((seed >= 21104 && seed <= 21153)) || continue
            ;;
        PEBBLE_rime_walker_m0.2_fb1000*)
            ((seed >= 21154 && seed <= 21203)) || continue
            ;;
        *)
            continue
            ;;
    esac
    printf '%s\n' "$path"
done | LC_ALL=C sort -u >"$file_list"

for seed in $(seq 21104 21203); do
    count="$(
        awk -v suffix="_seed${seed}/" \
            'index($0, suffix) { count++ } END { print count + 0 }' \
            "$file_list"
    )"
    if [[ "$count" -ne 6 ]]; then
        printf 'Seed %s: expected 6 Stage A inputs, found %s\n' \
            "$seed" "$count" >&2
        exit 1
    fi
done

tar -czf - -T "$file_list"
REMOTE

tar -tzf "$bundle" >"$listing"
bad=0
while IFS= read -r member; do
    case "$member" in
        */train.csv|*/eval.csv|*/causal_window.csv|*/reward_update_metrics.csv|*.out|*.out.*)
            printf 'Forbidden file in bundle: %s\n' "$member" >&2
            bad=1
            ;;
        */versions.json|\
        */checkpoints/prefbuf_190000.npz|\
        */checkpoints/archive_190000.npz|\
        */checkpoints/reward_model_190000_0.pt|\
        */checkpoints/reward_model_190000_1.pt|\
        */checkpoints/reward_model_190000_2.pt)
            ;;
        *)
            printf 'Unexpected file in bundle: %s\n' "$member" >&2
            bad=1
            ;;
    esac
done <"$listing"
if [[ "$bad" -ne 0 ]]; then
    exit 1
fi

tar -xzf "$bundle" -C "$repo_root"

forbidden="$(
    find BPref/exp -type f \
        \( -name 'train.csv' \
           -o -name 'eval.csv' \
           -o -name 'causal_window.csv' \
           -o -name 'reward_update_metrics.csv' \
           -o -name '*.out' \
           -o -name '*.out.*' \) \
        \( -path '*/PEBBLE_planb_control_m0.2_fb1000*_seed*/*' \
           -o -path '*/PEBBLE_rime_walker_m0.2_fb1000*_seed*/*' \) \
        -print -quit
)"
if [[ -n "$forbidden" ]]; then
    printf 'Forbidden local arrival: %s\n' "$forbidden" >&2
    exit 1
fi

printf 'Copied and verified Plan B Stage A inputs for seeds 21104-21203.\n'
