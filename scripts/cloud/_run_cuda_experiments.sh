#!/usr/bin/env bash
# Sourced by the platform launchers after validating their roots.

stem="$(optico_stem "$config")"
resolved_paths="$("$OPTICO_PYTHON" - "$config" "${experiments[@]}" <<'PYCODE'
import sys
from src.project_config import ALL_EXPERIMENTS, load_config, resolve_paths

config, *experiments = sys.argv[1:]
if not experiments or len(set(experiments)) != len(experiments) or not set(experiments) <= set(ALL_EXPERIMENTS):
    raise SystemExit("Select a nonempty list of distinct known experiments.")
paths = resolve_paths(load_config(config))
print(paths["run_dir"])
print(paths["manifest_dir"])
PYCODE
)"
artifact_run_root="${resolved_paths%%$'\n'*}"
manifest_root="${resolved_paths#*$'\n'}"
logs="$artifact_run_root/formal/$stem/$run_id"
if declare -F optico_check_disk >/dev/null; then
    optico_check_disk "$logs" "$OPTICO_ARTIFACTS_ROOT/evaluations"
fi
if [[ -n "${selection:-}" ]]; then
    # A baseline or another selection may already own this run directory.
    selection_file="$logs/.experiment-selection"
    selected_experiments="${experiments[*]}"
    if [[ -f "$selection_file" ]]; then
        [[ "$(cat "$selection_file")" == "$selected_experiments" ]] || {
            echo "Experiment selection differs from the existing run: $run_id" >&2; exit 2;
        }
    elif [[ -e "$logs" || -e "$OPTICO_ARTIFACTS_ROOT/evaluations/$stem/$run_id" ]]; then
        echo "Select a new run ID for incremental execution: $run_id" >&2
        exit 2
    else
        mkdir -p "$(dirname "$logs")"
        mkdir "$logs"
        printf '%s\n' "$selected_experiments" > "$selection_file"
    fi
fi
mkdir -p "$logs"
exec > >(tee -a "$logs/cloud_run.log") 2>&1
"$OPTICO_PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("Switch the cloud runtime to NVIDIA GPU mode.")
print(torch.cuda.get_device_name())
PY
weights="$manifest_root/$stem/train_difficulty_weights.csv"
weights_audit="$manifest_root/$stem/train_difficulty_weights_audit.json"
for exp in "${experiments[@]}"; do
    if [[ "$exp" == E2_C || "$exp" == E2_C_EdgeTV ]]; then
        if [[ ! -f "$weights" || ! -f "$weights_audit" ]]; then
            "$OPTICO_PYTHON" -m src.spark_jobs.01b_train_difficulty_weights --config "$config" --backend pandas
        fi
        break
    fi
done
inventory="$logs/nvidia_gpu_inventory.csv"
if [[ ! -s "$inventory" ]]; then
    nvidia-smi --query-gpu=index,uuid,memory.total --format=csv > "$inventory"
else
    nvidia-smi --query-gpu=index,uuid,memory.total --format=csv,noheader >> "$inventory"
fi
if [[ "$resume" -eq 0 || ! -s "$logs/nvidia_smi_memory.csv" ]]; then
    printf '%s\n' 'timestamp,gpu_uuid,memory_used_mib' > "$logs/nvidia_smi_memory.csv"
fi
nvidia-smi --query-gpu=timestamp,uuid,memory.used --format=csv,noheader,nounits -l 1 \
    >> "$logs/nvidia_smi_memory.csv" &
OPTICO_GPU_MONITOR_PID=$!

stop_monitor() {
    if [[ -n "${OPTICO_GPU_MONITOR_PID:-}" ]]; then
        kill "$OPTICO_GPU_MONITOR_PID" 2>/dev/null || true
        wait "$OPTICO_GPU_MONITOR_PID" 2>/dev/null || true
        OPTICO_GPU_MONITOR_PID=
    fi
}
trap stop_monitor EXIT
trap 'exit 130' INT TERM
for exp in "${experiments[@]}"; do
    mkdir -p "$logs/$exp"
    extra=()
    if [[ "$resume" -eq 1 && -f "$logs/$exp/last.pt" ]]; then
        extra+=(--resume)
    fi
    "$OPTICO_PYTHON" -m src.training.trainer --config "$config" --run-id "$run_id" \
        --device cuda --experiment "$exp" ${extra[@]+"${extra[@]}"} ${loader_flags[@]+"${loader_flags[@]}"} 2>&1 | tee -a "$logs/$exp/train.log"
done
# Every selected checkpoint is frozen before any final-test layout is opened.
for exp in "${experiments[@]}"; do
    eval_flags=()
    if [[ "$resume" -eq 1 ]]; then
        eval_flags+=(--resume)
    fi
    "$OPTICO_PYTHON" -m src.evaluation.evaluator --config "$config" --run-id "$run_id" \
        --device cuda --experiment "$exp" --require-native-shots ${eval_flags[@]+"${eval_flags[@]}"} 2>&1 | tee -a "$logs/$exp/evaluate.log"
done
combine_flags=()
if [[ -n "${selection:-}" ]]; then
    combine_flags+=(--combine-output "$OPTICO_ARTIFACTS_ROOT/evaluations/$stem/$run_id")
fi
"$OPTICO_PYTHON" -m src.evaluation.evaluator --config "$config" --run-id "$run_id" \
    --combine "${experiments[@]}" ${combine_flags[@]+"${combine_flags[@]}"}
stop_monitor
"$OPTICO_PYTHON" - "$logs" <<'PY'
import csv
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
peak = {}
with (directory / "nvidia_smi_memory.csv").open() as stream:
    for row in csv.DictReader(stream, skipinitialspace=True):
        used = row["memory_used_mib"]
        if used.isdigit():
            gpu = row["gpu_uuid"]
            peak[gpu] = max(peak.get(gpu, 0), int(used))
if not peak:
    raise SystemExit("No valid nvidia-smi memory samples were recorded.")
(directory / "nvidia_smi_peak_mib.json").write_text(json.dumps(peak, indent=2) + "\n")
PY
