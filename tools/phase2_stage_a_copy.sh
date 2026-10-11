#!/usr/bin/env bash
#
# Copy only the phase-2 flip-audit inputs named in Amendment 2.
# Outcome tables and scheduler logs are not requested.
# Run the name-and-size listing first and commit that paste before this copy.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

bundle="$(mktemp -t phase2-stage-a.XXXXXX.tar.gz)"
listing="$(mktemp -t phase2-stage-a.XXXXXX.list)"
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
       -o -name 'rime_update_metrics.csv' \
       -o -name 'prefbuf_*.npz' \
       -o -name 'archive_*.npz' \
       -o -name 'reward_model_*_0.pt' \
       -o -name 'reward_model_*_1.pt' \
       -o -name 'reward_model_*_2.pt' \) \
    \( -path '*/PEBBLE_phase2_control_m0.2_fb1000*_seed*/*' \
       -o -path '*/PEBBLE_phase2_rime_m0.2_fb1000*_seed*/*' \) \
    -print |
while IFS= read -r path; do
    case "$path" in
        */checkpoints/*)
            run="${path%/checkpoints/*}"
            ;;
        */versions.json)
            run="${path%/versions.json}"
            ;;
        */rime_update_metrics.csv)
            run="${path%/rime_update_metrics.csv}"
            ;;
        *)
            continue
            ;;
    esac

    base="${run##*/}"
    seed="${base##*_seed}"
    case "$base" in
        PEBBLE_phase2_control_m0.2_fb1000_*)
            ((seed >= 21204 && seed <= 21239)) || continue
            ;;
        PEBBLE_phase2_rime_m0.2_fb1000_*)
            ((seed >= 21240 && seed <= 21275)) || continue
            ;;
        *)
            continue
            ;;
    esac
    case "$(basename "$path")" in
        versions.json|rime_update_metrics.csv)
            ;;
        prefbuf_[0-9]*.npz|archive_[0-9]*.npz)
            ;;
        reward_model_[0-9]*_[012].pt)
            ;;
        *)
            continue
            ;;
    esac
    printf '%s\n' "$path"
done | LC_ALL=C sort -u >"$file_list"

if [[ ! -s "$file_list" ]]; then
    printf 'No phase-2 flip-audit inputs matched.\n' >&2
    exit 1
fi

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
        */rime_update_metrics.csv|\
        */checkpoints/prefbuf_[0-9]*.npz|\
        */checkpoints/archive_[0-9]*.npz|\
        */checkpoints/reward_model_[0-9]*_[012].pt)
            case "$member" in
                */PEBBLE_phase2_control_m0.2_fb1000_*/checkpoints/*|\
                */PEBBLE_phase2_control_m0.2_fb1000_*/versions.json|\
                */PEBBLE_phase2_control_m0.2_fb1000_*/rime_update_metrics.csv|\
                */PEBBLE_phase2_rime_m0.2_fb1000_*/checkpoints/*|\
                */PEBBLE_phase2_rime_m0.2_fb1000_*/versions.json|\
                */PEBBLE_phase2_rime_m0.2_fb1000_*/rime_update_metrics.csv)
                    ;;
                *)
                    printf 'Unexpected file in bundle: %s\n' "$member" >&2
                    bad=1
                    ;;
            esac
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
        \( -path '*/PEBBLE_phase2_control_m0.2_fb1000*_seed*/*' \
           -o -path '*/PEBBLE_phase2_rime_m0.2_fb1000*_seed*/*' \) \
        -print -quit
)"
if [[ -n "$forbidden" ]]; then
    printf 'Forbidden local arrival: %s\n' "$forbidden" >&2
    exit 1
fi

printf 'Copied and verified phase-2 flip-audit inputs.\n'
printf 'Members: %s\n' "$(wc -l <"$listing" | tr -d ' ')"
