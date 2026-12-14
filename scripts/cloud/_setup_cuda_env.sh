#!/usr/bin/env bash
set -euo pipefail

"$OPTICO_PYTHON" - <<'PY'
import sys
import torch

if sys.version_info < (3, 10):
    raise SystemExit("Use a cloud runtime with Python >= 3.10.")
if not torch.version.cuda or not hasattr(torch.amp, "GradScaler"):
    raise SystemExit("Use a CUDA PyTorch image with torch.amp.GradScaler (PyTorch >= 2.3).")
print(f"Using preinstalled torch={torch.__version__}, CUDA build={torch.version.cuda},"
      f" GPU currently visible={torch.cuda.is_available()}")
PY
"$OPTICO_PYTHON" -m pip install --no-cache-dir -r requirements-cloud.txt

commit=9c74e82218e377eaf6d02d113fc1ce6e36c92aa6
repo=external/lithobench
if [[ ! -d "$repo/.git" ]]; then
    mkdir -p "$repo"
    git -C "$repo" init
    git -C "$repo" remote add origin https://github.com/shelljane/lithobench.git
    git -C "$repo" config remote.origin.promisor true
    git -C "$repo" config remote.origin.partialclonefilter blob:none
    git -C "$repo" sparse-checkout init --cone
    git -C "$repo" sparse-checkout set benchmark config kernel lithobench pycommon pyilt pylitho thirdparty/adaptive-boxes
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --depth=1 --filter=blob:none origin "$commit"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$repo" rev-parse HEAD)" == "$commit" ]] || {
    echo "Expected LithoBench commit $commit" >&2
    exit 1
}
if [[ ! -d "$repo/thirdparty/adaptive-boxes" ]]; then
    git -C "$repo" sparse-checkout add thirdparty/adaptive-boxes
fi
test -f "$repo/kernel/kernels/focus.pt"

if ! command -v cc >/dev/null; then
    apt-get update
    apt-get install -y --no-install-recommends build-essential
fi
build="$(mktemp -d "$TMPDIR/adaptive-boxes.XXXXXXXX")"
trap 'rm -r -- "$build"' EXIT
cp -R "$repo/thirdparty/adaptive-boxes/." "$build/"
"$OPTICO_PYTHON" scripts/cloud/build_adaptive_boxes.py "$build"
c_dir="$build/adabox/decomposition/cpp"
cc -O3 -fPIC -shared -Wno-implicit-int "$c_dir/getters.c" -o "$c_dir/getters.so" -lm
"$OPTICO_PYTHON" -m pip install --no-deps --no-cache-dir --force-reinstall "$build"
"$OPTICO_PYTHON" - <<'PY'
import ctypes
from pathlib import Path

import adabox
import torch
from src.evaluation.lithosim_wrapper import _shots

ctypes.CDLL(str(Path(adabox.__file__).parent / "decomposition/cpp/getters.so"))
mask = torch.zeros((256, 256))
mask[3:8, 3:6] = 1
mask[6:8, 6:10] = 1
result = _shots(mask, shot_seed=42)
assert result["shot_method"] == "adaptive-boxes" and result["shot_count"] == 2, result
print("Verified upstream adaptive-boxes decomposition and the compiled helper.")
PY
