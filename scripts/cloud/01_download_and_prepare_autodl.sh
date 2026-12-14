#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: $0 [config.yaml] [workers]"
    exit 0
fi
source "$(dirname "${BASH_SOURCE[0]}")/_autodl_common.sh"
optico_prepare_roots
if [[ -f /etc/network_turbo ]]; then
    set +u
    source /etc/network_turbo
    set -u
fi
config="${1:-configs/metal_256_full.yaml}"
workers="${2:-2}"
[[ "$#" -le 2 ]] || { echo "Use --help for usage." >&2; exit 2; }

if "$OPTICO_PYTHON" - <<'PY'
from pathlib import Path
import os
import runpy

find_payload = runpy.run_path("scripts/cloud/01_prepare_data.py")["find_payload"]
try:
    payload = find_payload(Path(os.environ["LITHOBENCH_DATA_ROOT"]))
except ValueError:
    raise SystemExit(1)
print(f"Using the existing extracted payload: {payload}")
PY
then
    :
else
    archive="$LITHOBENCH_DATA_ROOT/lithodata.tar.gz"
    downloads="$LITHOBENCH_DATA_ROOT/.download"
    optico_check_disk "$archive" "$downloads" "$LITHOBENCH_DATA_ROOT/payload"
    if [[ ! -f "$archive" ]]; then
        mkdir -p "$downloads"
        "$OPTICO_PYTHON" -m gdown --continue \
            'https://drive.google.com/uc?id=1MzYiRRxi8Eu2L6WHCfZ1DtRnjVNOl4vu' \
            -O "$downloads/lithodata.tar.gz"
        mv -- "$downloads/lithodata.tar.gz" "$archive"
    fi
    "$OPTICO_PYTHON" scripts/cloud/extract_archive.py "$archive"
fi
"$OPTICO_PYTHON" scripts/cloud/01_prepare_data.py --config "$config" --workers "$workers"
