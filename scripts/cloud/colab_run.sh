#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: $0 [config.yaml] [--run-id ID] [--resume] [--include-e4] [--prepare-only] [--workers N] [--cache-archive]"
    exit 0
fi
source "$(dirname "${BASH_SOURCE[0]}")/_colab_common.sh"
config=configs/metal_256_full.yaml
if [[ "$#" -gt 0 && "$1" != --* ]]; then
    config="$1"
    shift
fi
run_id=default
resume=0
prepare_only=0
cache_archive=0
workers=2
experiments=(E0 E1 E2 E3)
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --run-id) run_id="${2:?--run-id requires a value}"; shift 2 ;;
        --resume) resume=1; shift ;;
        --include-e4)
            if [[ "${#experiments[@]}" -eq 4 ]]; then experiments+=(E4); fi
            shift ;;
        --prepare-only) prepare_only=1; shift ;;
        --workers) workers="${2:?--workers requires a value}"; shift 2 ;;
        --cache-archive) cache_archive=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ && "$workers" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid run ID or feature worker count." >&2
    exit 2
}
optico_prepare_colab
[[ -f "$config" ]] || { echo "Configuration not found: $config" >&2; exit 1; }
[[ -x "$OPTICO_PYTHON" ]] || { echo "Run colab_setup.sh first." >&2; exit 1; }

"$OPTICO_PYTHON" scripts/cloud/colab_prepare_data.py "$config" "$workers" "$cache_archive"
if [[ "$prepare_only" -eq 1 ]]; then
    exit 0
fi

read -r micro accumulation num_workers < <("$OPTICO_PYTHON" - <<'PY'
import sys
import torch
from src.project_config import colab_batch_profile

if not torch.cuda.is_available():
    raise SystemExit("Choose a GPU runtime in Colab.")
gpu = torch.cuda.get_device_properties(0)
settings = colab_batch_profile(gpu.total_memory)
print(f"{gpu.name}: {gpu.total_memory / (1024 ** 3):.1f} GiB; loader={settings}", file=sys.stderr)
print(*settings)
PY
)
loader_flags=(--micro-batch-size "$micro" --grad-accum-steps "$accumulation" --num-workers "$num_workers")
source scripts/cloud/_run_cuda_experiments.sh
"$OPTICO_PYTHON" -m src.evaluation.pack_results --config "$config" --run-id "$run_id" \
    --output "$OPTICO_ARTIFACTS_ROOT/cloud_results_bundle.tar.gz" --experiments "${experiments[@]}"
