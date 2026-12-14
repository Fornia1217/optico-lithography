#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
    printf 'Usage: %s [config.yaml] [--run-id ID] [--resume] [--include-e4 | --optico-plus | --experiments "exp1 exp2 ..."] [--bundle-name NAME.tar.gz] [--auto-shutdown]\n' "$0"
    exit 0
fi
source "$(dirname "${BASH_SOURCE[0]}")/_autodl_common.sh"
config=configs/metal_256_full.yaml
if [[ "$#" -gt 0 && "$1" != --* ]]; then
    config="$1"
    shift
fi
run_id=default
resume=0
shutdown_after=0
experiments=(E0 E1 E2 E3)
selection=
include_e4=0
bundle_name=
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --run-id) run_id="${2:?--run-id requires a value}"; shift 2 ;;
        --resume) resume=1; shift ;;
        --include-e4) experiments+=(E4); include_e4=1; shift ;;
        --optico-plus|--experiments)
            [[ -z "$selection" ]] || { echo "Select experiments once." >&2; exit 2; }
            selection="$1"
            if [[ "$1" == "--optico-plus" ]]; then
                experiments=(E2_C E2_EdgeTV E2_C_EdgeTV)
                shift
            else
                read -r -a experiments <<< "${2:?--experiments requires a list}"
                shift 2
            fi ;;
        --bundle-name) bundle_name="${2:?--bundle-name requires a filename}"; shift 2 ;;
        --auto-shutdown) shutdown_after=1; shift ;;
        *) echo "Unknown option "$1"" >&2; exit 2 ;;
    esac
done
pack_flags=()
if [[ -n "$selection" ]]; then
    [[ "$include_e4" -eq 0 && "${#experiments[@]}" -gt 0 ]] || {
        echo "Use one experiment selection option and a nonempty list." >&2
        exit 2
    }
    if [[ "$run_id" == default ]]; then
        run_id=incremental
        if [[ "$selection" == "--optico-plus" ]]; then run_id=optico_plus; fi
    fi
    if [[ -z "$bundle_name" ]]; then bundle_name="cloud_results_bundle_$run_id.tar.gz"; fi
    pack_flags+=(--experiments "${experiments[@]}")
fi
if [[ -n "$bundle_name" ]]; then
    [[ "$bundle_name" =~ ^[A-Za-z0-9_-]+\.tar\.gz$ && "$bundle_name" != cloud_results_bundle.tar.gz ]] || {
        echo "Use a distinct bundle filename ending in .tar.gz." >&2
        exit 2
    }
    pack_flags=(--bundle-name "$bundle_name" ${pack_flags[@]+"${pack_flags[@]}"})
fi
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid run ID" >&2; exit 2; }
if [[ "$shutdown_after" -eq 1 ]]; then
    command -v shutdown >/dev/null
fi
optico_prepare_roots
loader_flags=()
if command -v nvidia-smi >/dev/null 2>&1; then
    vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')"
    if [[ "$vram_mib" =~ ^[0-9]+$ ]] && (( vram_mib >= 20000 )); then
        loader_flags=(--micro-batch-size 4 --grad-accum-steps 2 --num-workers 4)
    fi
fi
source scripts/cloud/_run_cuda_experiments.sh
bash scripts/cloud/03_pack_results_for_local.sh "$config" "$run_id" ${pack_flags[@]+"${pack_flags[@]}"}
if [[ "$shutdown_after" -eq 1 ]]; then
    sync
    shutdown -h now
fi
