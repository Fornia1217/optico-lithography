#!/usr/bin/env bash
# Shared AutoDL disk guard. Source this file from the cloud entry points.
OPTICO_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$OPTICO_PROJECT_ROOT"
export OPTICO_PYTHON="${OPTICO_PYTHON:-python}"
export LITHOBENCH_DATA_ROOT="${LITHOBENCH_DATA_ROOT:-/root/autodl-tmp/lithobench_data}"
export OPTICO_ARTIFACTS_ROOT="${OPTICO_ARTIFACTS_ROOT:-/root/autodl-tmp/optico_artifacts}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

optico_check_disk() {
    "$OPTICO_PYTHON" - "$@" <<'PY'
import os
from pathlib import Path
import sys

disk = Path("/root/autodl-tmp").resolve()
if not disk.is_dir() or disk.stat().st_dev == Path("/").stat().st_dev:
    raise SystemExit("/root/autodl-tmp is not a mounted data disk.")
for value in sys.argv[1:]:
    path = Path(value)
    if not path.is_absolute():
        raise SystemExit(f"AutoDL paths must be absolute: {path}")
    parent = path.resolve()
    while not parent.exists():
        parent = parent.parent
    if parent.stat().st_dev == Path("/").stat().st_dev:
        raise SystemExit(f"Path is on the system disk: {path}")
PY
}

optico_prepare_roots() {
    optico_check_disk "$LITHOBENCH_DATA_ROOT" "$OPTICO_ARTIFACTS_ROOT" \
        "$OPTICO_ARTIFACTS_ROOT/.tmp" "$OPTICO_ARTIFACTS_ROOT/.mplconfig"
    export TMPDIR="$OPTICO_ARTIFACTS_ROOT/.tmp"
    export MPLCONFIGDIR="$OPTICO_ARTIFACTS_ROOT/.mplconfig"
    mkdir -p "$LITHOBENCH_DATA_ROOT" "$OPTICO_ARTIFACTS_ROOT" "$TMPDIR" "$MPLCONFIGDIR"
}

optico_stem() {
    local name
    name="$(basename "$1")"
    name="${name%.*}"
    [[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid config stem: $name" >&2; return 2; }
    printf '%s\n' "$name"
}
