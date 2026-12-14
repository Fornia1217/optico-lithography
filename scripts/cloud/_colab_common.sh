#!/usr/bin/env bash
# Shared Colab paths. Raw layouts read from VM disk, results persist in Drive.
OPTICO_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$OPTICO_PROJECT_ROOT"
export OPTICO_COLAB_DRIVE="${OPTICO_COLAB_DRIVE:-/content/drive/MyDrive}"
export LITHOBENCH_DATA_ROOT="${LITHOBENCH_DATA_ROOT:-/content/lithobench_data}"
export OPTICO_ARTIFACTS_ROOT="${OPTICO_ARTIFACTS_ROOT:-$OPTICO_COLAB_DRIVE/optico_artifacts}"
export OPTICO_COLAB_CACHE="${OPTICO_COLAB_CACHE:-$OPTICO_COLAB_DRIVE/lithobench_cache/lithodata.tar.gz}"
export OPTICO_PYTHON="${OPTICO_PYTHON:-$OPTICO_PROJECT_ROOT/.colab-venv/bin/python}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export TMPDIR="${OPTICO_COLAB_TMP:-/content/optico-tmp}"
export MPLCONFIGDIR="$TMPDIR/matplotlib"

optico_prepare_colab() {
    if [[ ! -d "$OPTICO_COLAB_DRIVE" ]] || ! mountpoint -q "$(dirname "$OPTICO_COLAB_DRIVE")"; then
        echo "Mount Google Drive in the notebook before running this script." >&2
        return 1
    fi
    python - <<'PY'
import os
from pathlib import Path

keys = ("OPTICO_COLAB_DRIVE", "LITHOBENCH_DATA_ROOT", "OPTICO_ARTIFACTS_ROOT",
        "OPTICO_COLAB_CACHE", "TMPDIR")
drive, data, artifacts, cache, scratch = [Path(os.environ[key]).resolve() for key in keys]
if not artifacts.is_relative_to(drive) or not cache.is_relative_to(drive):
    raise SystemExit("Colab artifacts and the archive cache must be inside mounted MyDrive.")
if any(path.is_relative_to(drive) for path in (data, scratch)):
    raise SystemExit("Extracted layouts and temporary files must stay on the Colab VM disk.")
PY
    mkdir -p "$LITHOBENCH_DATA_ROOT" "$OPTICO_ARTIFACTS_ROOT" "$TMPDIR" "$MPLCONFIGDIR"
}

optico_stem() {
    local name
    name="$(basename "$1")"
    name="${name%.*}"
    [[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid config stem: $name" >&2; return 2; }
    printf '%s\n' "$name"
}
