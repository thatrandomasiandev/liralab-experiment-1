#!/usr/bin/env bash
#
# Copy only the blinded Plan B Stage B outcome CSVs from CARC.
# This script never requests a scheduler log, checkpoint, or non-registered run.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

bundle="$(mktemp -t planb-stage-b.XXXXXX.tar.gz)"
listing="$(mktemp -t planb-stage-b.XXXXXX.list)"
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
    \( -name 'train.csv' \
       -o -name 'eval.csv' \
       -o -name 'causal_window.csv' \
       -o -name 'reward_update_metrics.csv' \) \
    \( -path '*/PEBBLE_planb_control_m0.2_fb1000_*_seed*/*' \
       -o -path '*/PEBBLE_rime_walker_m0.2_fb1000_*_seed*/*' \
       -o -path '*/PEBBLE_nullspace_baserate_m0.2_fb1000_*_seed*/*' \) \
    -print |
while IFS= read -r path; do
    run="${path%/*}"
    base="${run##*/}"
    seed="${base##*_seed}"
    [[ "$seed" =~ ^[0-9]+$ ]] || continue

    case "$base" in
        PEBBLE_planb_control_m0.2_fb1000_*_seed*)
            ((seed >= 21104 && seed <= 21153)) || continue
            ;;
        PEBBLE_rime_walker_m0.2_fb1000_*_seed*)
            ((seed >= 21154 && seed <= 21203)) || continue
            ;;
        PEBBLE_nullspace_baserate_m0.2_fb1000_*_seed*)
            ((seed >= 21031 && seed <= 21040)) || continue
            ;;
        *)
            continue
            ;;
    esac
    printf '%s\n' "$path"
done | LC_ALL=C sort -u >"$file_list"

for seed in $(seq 21031 21040) $(seq 21104 21203); do
    count="$(
        awk -v suffix="_seed${seed}/" \
            'index($0, suffix) { count++ } END { print count + 0 }' \
            "$file_list"
    )"
    if [[ "$count" -ne 4 ]]; then
        printf 'Seed %s: expected 4 Stage B outcomes, found %s\n' \
            "$seed" "$count" >&2
        exit 1
    fi
done

total="$(wc -l <"$file_list" | tr -d '[:space:]')"
if [[ "$total" -ne 440 ]]; then
    printf 'Expected 440 Stage B outcomes, found %s\n' "$total" >&2
    exit 1
fi

tar -czf - -T "$file_list"
REMOTE

tar -tzf "$bundle" >"$listing"
printf 'Plan B Stage B bundle (440 files; listing before extraction):\n'
while IFS= read -r member; do
    printf '%s\n' "$member"
done <"$listing"

bad=0
while IFS= read -r member; do
    run="${member%/*}"
    base="${run##*/}"
    seed="${base##*_seed}"

    case "${member##*/}" in
        train.csv|eval.csv|causal_window.csv|reward_update_metrics.csv)
            ;;
        *)
            printf 'Unexpected file in bundle: %s\n' "$member" >&2
            bad=1
            continue
            ;;
    esac

    if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
        printf 'Non-numeric seed in bundle: %s\n' "$member" >&2
        bad=1
        continue
    fi

    case "$base" in
        PEBBLE_planb_control_m0.2_fb1000_*_seed*)
            if ((seed < 21104 || seed > 21153)); then
                printf 'Out-of-range arm A seed in bundle: %s\n' "$member" >&2
                bad=1
            fi
            ;;
        PEBBLE_rime_walker_m0.2_fb1000_*_seed*)
            if ((seed < 21154 || seed > 21203)); then
                printf 'Out-of-range arm B seed in bundle: %s\n' "$member" >&2
                bad=1
            fi
            ;;
        PEBBLE_nullspace_baserate_m0.2_fb1000_*_seed*)
            if ((seed < 21031 || seed > 21040)); then
                printf 'Out-of-range S1 seed in bundle: %s\n' "$member" >&2
                bad=1
            fi
            ;;
        *)
            printf 'Unexpected experiment in bundle: %s\n' "$member" >&2
            bad=1
            ;;
    esac
done <"$listing"
if [[ "$bad" -ne 0 ]]; then
    exit 1
fi

for seed in $(seq 21031 21040) $(seq 21104 21203); do
    count="$(
        awk -v suffix="_seed${seed}/" \
            'index($0, suffix) { count++ } END { print count + 0 }' \
            "$listing"
    )"
    if [[ "$count" -ne 4 ]]; then
        printf 'Seed %s: expected 4 listed outcomes, found %s\n' \
            "$seed" "$count" >&2
        exit 1
    fi
done

total="$(wc -l <"$listing" | tr -d '[:space:]')"
if [[ "$total" -ne 440 ]]; then
    printf 'Expected 440 listed outcomes, found %s\n' "$total" >&2
    exit 1
fi

tar -xzf "$bundle" -C "$repo_root"

printf 'Copied and verified 440 Plan B Stage B outcomes for arm A, arm B, and S1.\n'
