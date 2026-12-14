#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: $0 [config.yaml] [run-id] [--bundle-name NAME.tar.gz] [--experiments exp1 exp2 ...]"
    exit 0
fi
source "$(dirname "${BASH_SOURCE[0]}")/_autodl_common.sh"
config=configs/metal_256_full.yaml
run_id=default
if [[ "$#" -gt 0 && "$1" != --* ]]; then config="$1"; shift; fi
if [[ "$#" -gt 0 && "$1" != --* ]]; then run_id="$1"; shift; fi
bundle_name=
experiments=()
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --bundle-name) bundle_name="${2:?--bundle-name requires a filename}"; shift 2 ;;
        --experiments)
            shift
            while [[ "$#" -gt 0 && "$1" != --* ]]; do
                read -r -a listed <<< "$1"
                experiments+=(${listed[@]+"${listed[@]}"})
                shift
            done
            [[ "${#experiments[@]}" -gt 0 ]] || { echo "No experiments specified." >&2; exit 2; } ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid run ID" >&2; exit 2; }
pack_flags=()
if [[ "${#experiments[@]}" -gt 0 ]]; then
    pack_flags+=(--experiments "${experiments[@]}")
    if [[ -z "$bundle_name" ]]; then bundle_name="cloud_results_bundle_$run_id.tar.gz"; fi
fi
if [[ -n "$bundle_name" ]]; then
    [[ "$bundle_name" =~ ^[A-Za-z0-9_-]+\.tar\.gz$ && "$bundle_name" != cloud_results_bundle.tar.gz ]] || {
        echo "Use a distinct bundle filename ending in .tar.gz." >&2; exit 2;
    }
    pack_flags+=(--no-clobber)
else
    bundle_name=cloud_results_bundle.tar.gz
fi
bundle="/root/autodl-tmp/$bundle_name"
optico_prepare_roots
optico_check_disk "$bundle" "$bundle.tmp"
"$OPTICO_PYTHON" -m src.evaluation.pack_results --config "$config" --run-id "$run_id" \
    --output "$bundle" ${pack_flags[@]+"${pack_flags[@]}"}
