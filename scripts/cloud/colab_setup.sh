#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: $0 (run after mounting Google Drive in Colab)"
    exit 0
fi
source "$(dirname "${BASH_SOURCE[0]}")/_colab_common.sh"
optico_prepare_colab

# Inherit Colab's CUDA PyTorch, while isolating the course project's dependency pins.
if [[ ! -x "$OPTICO_PYTHON" && "$OPTICO_PYTHON" == "$OPTICO_PROJECT_ROOT/.colab-venv/bin/python" ]]; then
    python -m venv --system-site-packages .colab-venv
fi
before="$("$OPTICO_PYTHON" -c 'import torch; print(torch.__file__, torch.__version__, torch.version.cuda)')"
bash scripts/cloud/_setup_cuda_env.sh
after="$("$OPTICO_PYTHON" -c 'import torch; print(torch.__file__, torch.__version__, torch.version.cuda)')"
[[ "$before" == "$after" ]] || { echo "The runtime Torch installation changed during setup." >&2; exit 1; }
