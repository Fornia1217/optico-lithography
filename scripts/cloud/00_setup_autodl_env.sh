#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: $0 [CUDA PyTorch image, with or without an attached GPU]"
    exit 0
fi
source "$(dirname "${BASH_SOURCE[0]}")/_autodl_common.sh"
optico_prepare_roots

bash scripts/cloud/_setup_cuda_env.sh
