#!/usr/bin/env bash
#
# Copy only the phase-2 determinism train.csv and versions.json files from CARC.
# This script never requests a scheduler log, checkpoint, phase-2 arm run,
# or any experiment other than the two determinism tags in the amendment.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

bundle="$(mktemp -t phase2-determinism.XXXXXX.tar.gz)"
listing="$(mktemp -t phase2-determinism.XXXXXX.list)"
cleanup() {
    rm -f "$bundle" "$listing"
}
trap cleanup EXIT

ssh discovery 'bash -s' >"$bundle" <<'REMOTE'
set -euo pipefail

root="/project2/biyik_1165/jjt_373/LIRALab-Experiment-1"
cd "$root"

candidates="$(mktemp)"
file_list="$(mktemp)"
cleanup() {
    rm -f "$candidates" "$file_list"
}
trap cleanup EXIT

find BPref/exp -type f \
    \( -name 'train.csv' -o -name 'versions.json' \) \
    \( -path '*/PEBBLE_phase2_determinism_histenv_m0.2_fb1000_*_seed*/*' \
       -o -path '*/PEBBLE_phase2_determinism_m0.2_fb1000_*_seed*/*' \) \
    -print |
LC_ALL=C sort -u >"$candidates"

while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    name="${path##*/}"
    run="${path%/*}"
    base="${run##*/}"
    seed="${base##*_seed}"

    case "$path" in
        *PEBBLE_phase2_control*|*PEBBLE_phase2_rime*|*PEBBLE_phase2_oracle*|*PEBBLE_phase2_btmatched*)
            printf 'Refusing phase-2 arm path: %s\n' "$path" >&2
            exit 1
            ;;
    esac

    case "$name" in
        train.csv|versions.json)
            ;;
        *)
            printf 'Unexpected file: %s\n' "$path" >&2
            exit 1
            ;;
    esac

    case "$base" in
        PEBBLE_phase2_determinism_histenv_m0.2_fb1000_*_seed*)
            ;;
        PEBBLE_phase2_determinism_m0.2_fb1000_*_seed*)
            ;;
        *)
            printf 'Unexpected experiment: %s\n' "$path" >&2
            exit 1
            ;;
    esac

    if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
        printf 'Non-numeric seed: %s\n' "$path" >&2
        exit 1
    fi
    case "$seed" in
        21051|21052|21053|21055)
            ;;
        *)
            printf 'Seed outside the determinism set: %s\n' "$path" >&2
            exit 1
            ;;
    esac

    printf '%s\n' "$path"
done <"$candidates" >"$file_list"

expect_pair() {
    local tag="$1"
    local seed="$2"
    local train_count versions_count
    train_count="$(
        awk -v tag="$tag" -v suffix="_seed${seed}/train.csv" '
            index($0, tag) && index($0, suffix) { count++ }
            END { print count + 0 }
        ' "$file_list"
    )"
    versions_count="$(
        awk -v tag="$tag" -v suffix="_seed${seed}/versions.json" '
            index($0, tag) && index($0, suffix) { count++ }
            END { print count + 0 }
        ' "$file_list"
    )"
    if [[ "$train_count" -ne 1 || "$versions_count" -ne 1 ]]; then
        printf 'Tag %s seed %s: expected 1 train.csv and 1 versions.json, found %s and %s\n' \
            "$tag" "$seed" "$train_count" "$versions_count" >&2
        exit 1
    fi
}

for tag in \
    PEBBLE_phase2_determinism_histenv_m0.2_fb1000_ \
    PEBBLE_phase2_determinism_m0.2_fb1000_
do
    for seed in 21051 21052 21053 21055; do
        expect_pair "$tag" "$seed"
    done
done

parents="$(
    awk '{ n = split($0, parts, "/"); parent = parts[1];
           for (i = 2; i < n; i++) parent = parent "/" parts[i];
           print parent }' "$file_list" | LC_ALL=C sort -u | wc -l | tr -d '[:space:]'
)"
if [[ "$parents" -ne 8 ]]; then
    printf 'Expected 8 determinism runs, found %s\n' "$parents" >&2
    exit 1
fi

total="$(wc -l <"$file_list" | tr -d '[:space:]')"
if [[ "$total" -ne 16 ]]; then
    printf 'Expected 16 determinism files, found %s\n' "$total" >&2
    exit 1
fi

tar -czf - -T "$file_list"
REMOTE

tar -tzf "$bundle" >"$listing"

bad=0
while IFS= read -r member; do
    [[ -n "$member" ]] || continue
    name="${member##*/}"
    run="${member%/*}"
    base="${run##*/}"
    seed="${base##*_seed}"

    case "$member" in
        *PEBBLE_phase2_control*|*PEBBLE_phase2_rime*|*PEBBLE_phase2_oracle*|*PEBBLE_phase2_btmatched*)
            printf 'Refusing phase-2 arm path in bundle: %s\n' "$member" >&2
            bad=1
            continue
            ;;
    esac

    case "$name" in
        train.csv|versions.json)
            ;;
        *)
            printf 'Unexpected file in bundle: %s\n' "$member" >&2
            bad=1
            continue
            ;;
    esac

    case "$base" in
        PEBBLE_phase2_determinism_histenv_m0.2_fb1000_*_seed*)
            ;;
        PEBBLE_phase2_determinism_m0.2_fb1000_*_seed*)
            ;;
        *)
            printf 'Unexpected experiment in bundle: %s\n' "$member" >&2
            bad=1
            continue
            ;;
    esac

    if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
        printf 'Non-numeric seed in bundle: %s\n' "$member" >&2
        bad=1
        continue
    fi
    case "$seed" in
        21051|21052|21053|21055)
            ;;
        *)
            printf 'Seed outside the determinism set in bundle: %s\n' "$member" >&2
            bad=1
            ;;
    esac
done <"$listing"
if [[ "$bad" -ne 0 ]]; then
    exit 1
fi

expect_pair() {
    local tag="$1"
    local seed="$2"
    local train_count versions_count
    train_count="$(
        awk -v tag="$tag" -v suffix="_seed${seed}/train.csv" '
            index($0, tag) && index($0, suffix) { count++ }
            END { print count + 0 }
        ' "$listing"
    )"
    versions_count="$(
        awk -v tag="$tag" -v suffix="_seed${seed}/versions.json" '
            index($0, tag) && index($0, suffix) { count++ }
            END { print count + 0 }
        ' "$listing"
    )"
    if [[ "$train_count" -ne 1 || "$versions_count" -ne 1 ]]; then
        printf 'Tag %s seed %s: expected 1 listed train.csv and 1 versions.json, found %s and %s\n' \
            "$tag" "$seed" "$train_count" "$versions_count" >&2
        exit 1
    fi
}

for tag in \
    PEBBLE_phase2_determinism_histenv_m0.2_fb1000_ \
    PEBBLE_phase2_determinism_m0.2_fb1000_
do
    for seed in 21051 21052 21053 21055; do
        expect_pair "$tag" "$seed"
    done
done

parents="$(
    awk '{ n = split($0, parts, "/"); parent = parts[1];
           for (i = 2; i < n; i++) parent = parent "/" parts[i];
           print parent }' "$listing" | LC_ALL=C sort -u | wc -l | tr -d '[:space:]'
)"
if [[ "$parents" -ne 8 ]]; then
    printf 'Expected 8 listed determinism runs, found %s\n' "$parents" >&2
    exit 1
fi

total="$(wc -l <"$listing" | tr -d '[:space:]')"
if [[ "$total" -ne 16 ]]; then
    printf 'Expected 16 listed determinism files, found %s\n' "$total" >&2
    exit 1
fi

printf 'Phase-2 determinism bundle (16 files; listing before extraction):\n'
while IFS= read -r member; do
    printf '%s\n' "$member"
done <"$listing"

tar -xzf "$bundle" -C "$repo_root"

printf 'Copied and verified 16 phase-2 determinism files: train.csv and versions.json for both determinism tags and seeds 21051, 21052, 21053, 21055.\n'
