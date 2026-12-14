"""Blind evaluation and representative figures using the Phase 1 manifests."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
import torch

from src.evaluation.lithosim_wrapper import LithoSim, eval_raw, select_device
from src.models.baselines import build_model
from src.models.op_kernel import save_phase_kernel
from src.models.optico_net import capture_bottleneck
from src.project_config import (
    ALL_EXPERIMENTS, AUTODL_DISK, BASE_EXPERIMENTS, DEFAULT_CONFIG, config_matches, experiment_role,
    load_config, require_autodl_storage, resolve_paths,
)
from src.spark_jobs.layout_features import file_sha256
from src.training.data import (
    load_layout, manifest_rows, model_input, native_layout, scoped_path, smoke_rows,
)
from src.training.trainer import run_directory


INTEGER_METRICS = ("l2", "pvb", "epe_in", "epe_out", "epe_total", "shot_count", "shot_count_proxy")
STRING_META = (
    "sample_id", "dataset", "split", "asset_kind", "run_id", "experiment", "result_role",
    "config_stem", "checkpoint", "layout_path", "model_device", "simulation_device", "device_name",
    "shot_method", "shot_backend_error", "pp_shot_method", "pp_shot_backend_error",
)
INTEGER_META = ("eval_resolution", "shot_resolution", "model_resolution", "target_source_height",
                "target_source_width", "warmup_iterations",
                "postprocess_kernel", "delta_epe", "delta_shot", "delta_shot_proxy")


def postprocess_mask(image, size):
    if type(size) is not int or size < 1 or size % 2 != 1:
        raise ValueError("Morphology kernel size must be positive and odd.")
    grid = np.ones((size, size), dtype=np.uint8)
    image = image.detach().to(device="cpu", dtype=torch.uint8).numpy()
    cleaned = cv2.morphologyEx(image, cv2.MORPH_OPEN, grid)
    return torch.from_numpy(cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, grid)).float()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _time_forward(model, incoming, device):
    from time import perf_counter

    sync(device)
    start = perf_counter()
    predicted = model(incoming)
    sync(device)
    return predicted, (perf_counter() - start) * 1000


def _metrics(raw, processed):
    def fields(values, prefix):
        values = values | {"epe_total": values["epe"]}
        return {prefix + key: values[key] for key in INTEGER_METRICS} | {
            prefix + key: values.get(key) for key in ("shot_method", "shot_backend_error")
        }

    metrics = fields(raw, "") | fields(processed, "pp_")
    metrics["delta_epe"] = processed["epe"] - raw["epe"]
    for name, delta in (("shot_count", "delta_shot"), ("shot_count_proxy", "delta_shot_proxy")):
        before, after = raw[name], processed[name]
        metrics[delta] = after - before if before is not None and after is not None else None
    return metrics


def evaluation_rows(config, paths, config_stem, smoke):
    if smoke:
        root = paths["data_root"] / "smoke"
        return [(root, row) for row in smoke_rows(root)["evaluation"]]
    directory = paths["manifest_dir"] / config_stem
    catalog = directory / "layout_features.csv"
    audit = json.loads((directory / "split_audit.json").read_text())
    if not audit["passed"] or audit["catalog_sha256"] != file_sha256(catalog):
        raise ValueError("Blind evaluation requires the audited Phase 1 feature catalog.")
    rows = []
    expected = {"MetalSet_test": ("MetalSet", "test"), "StdMetal": ("StdMetal", "ood"),
                    "ICCAD2013": ("ICCAD2013", "benchmark_test"),
                    "StdContact": ("StdContact", "ood")}
    requested = [expected[name] for name in config["evaluation"]["datasets"]]
    for row in manifest_rows(catalog):
        if (row["dataset"], row["split"]) not in requested:
            continue
        if row["asset_kind"] != "cloud" or row["error"] or not row["sha256"]:
            raise ValueError(f"Invalid blind-evaluation catalog entry {row['sample_id']}.")
        root = paths["data_root"] if row["split"] == "test" else paths["lithobench_root"]
        rows.append((root, row))
    if {(row["dataset"], row["split"]) for _, row in rows} != set(requested):
        raise ValueError("At least one requested blind dataset is missing from the audited catalog.")
    return rows


def _incoming(root, row, config, device):
    target = load_layout(scoped_path(root, row["layout_path"]), row.get("sha256") or row["expected_sha256"])
    return model_input(target, config)[None].to(device), native_layout(target)[0], target.shape[-2:]


def write_metrics(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No per-sample results to export.")
    keys = ["config_stem", "run_id", "experiment", "sample_id"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate sample keys in evaluation export.")
    for col in STRING_META:
        if col == "device_name" and col not in frame:
            frame[col] = frame["model_device"]
        frame[col] = frame[col].astype("string")
    for col in (*INTEGER_META, *INTEGER_METRICS, *(f"pp_{name}" for name in INTEGER_METRICS)):
        frame[col] = frame[col].astype("Int64")
    outputs = {"csv": frame.to_csv, "parquet": frame.to_parquet}
    for extension, write in outputs.items():
        path = directory / f"per_sample_metrics.{extension}"
        temp = directory / f".per_sample_metrics.{extension}.tmp"
        write(temp, index=False)
        temp.replace(path)


def _representative_rows(metrics, limit):
    candidates = {"id": [], "ood": []}
    for row in metrics:
        bucket = "ood" if row["split"] in ("ood", "smoke_ood") else "id"
        candidates[bucket].append(row)
    for group in candidates.values():
        group.sort(key=lambda row: (-row["epe_total"], -row["pvb"], row["sample_id"]))
    picks = []
    for index in range(max(map(len, candidates.values()), default=0)):
        for bucket, group in candidates.items():
            if index < len(group):
                picks.append((bucket, group[index]))
            if len(picks) >= limit:
                return picks[:limit]
    return picks


def save_representative(path, target, prediction, nominal, activations, sample_id):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def cpu(tensor):
        return tensor.detach().float().cpu().numpy()

    errors = nominal.cpu() != target.bool()
    real = activations[0]
    magnitude = (torch.hypot(real, activations[1]) if len(activations) == 2 else real.abs()).mean(1)[0]
    grids = [
        (cpu(target), "Target layout", "gray"),
        (cpu(prediction), "Predicted binary mask", "gray"),
        (cpu(nominal), "Nominal resist", "gray"),
        (cpu(errors), "Resist mismatch", "magma"),
        (cpu(magnitude), "Bottleneck mean |U|", "inferno"),
    ]
    fig, axes = plt.subplots(1, len(grids), figsize=(13.5, 3.2), layout="constrained")
    fig.suptitle(sample_id)
    for axis, (image, title, cmap) in zip(axes, grids):
        axis.imshow(image, cmap=cmap, interpolation="nearest")
        axis.set_title(title)
        axis.set_axis_off()
    fig.savefig(path, dpi=135)
    plt.close(fig)


def _write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class EvaluationProgress:
    def __init__(self, directory, key, resume):
        self.root = directory / ".progress" / key
        self.rows = {}
        self.pending = []
        self.index = 0
        self.resume = resume
        if not resume:
            return
        if self.root.exists():
            chunks = sorted(self.root.glob("*.json"))
            for path in chunks:
                for row in json.loads(path.read_text(encoding="utf-8")):
                    if row["sample_id"] in self.rows:
                        raise ValueError(f"Duplicate sample in resumed evaluation: {row['sample_id']}")
                    self.rows[row["sample_id"]] = row
            if chunks:
                self.index = int(chunks[-1].stem)

    def append(self, row):
        self.rows[row["sample_id"]] = row
        if self.resume:
            self.pending.append(row)
            if len(self.pending) >= 16:
                self.flush()

    def flush(self):
        if self.pending:
            self.root.mkdir(parents=True, exist_ok=True)
            self.index += 1
            _write_json(self.root / f"{self.index:08}.json", self.pending)
            self.pending.clear()


@torch.no_grad()
def evaluate(config, paths, config_stem, experiment, run, output, *, smoke=False, device=None,
             require_native=False, resume=False):
    device = select_device() if device is None else torch.device(device)
    settings = config["evaluation"]
    signature = (settings["size"], settings["shot_count"]["size"], settings["interpolation"],
                 settings["align_corners"], settings["mask_threshold_comparator"],
                 settings["mask_threshold"], settings["l2_reduction"], settings["timing"]["batch_size"])
    if signature != ([2048, 2048], [256, 256], "bilinear", False, ">", 0.5, "sum", 1):
        raise ValueError("This evaluator requires the frozen native-grid protocol in AGENTS.md.")
    checkpoint = run / "best.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = saved["metadata"]
    expected_role = experiment_role(experiment, smoke)
    if ((metadata["role"], metadata["experiment"], metadata["config_stem"],
         metadata["run_id"], saved["stage"]) != (
            expected_role, experiment, config_stem, run.parent.name, 2)
            or not config_matches(metadata["config"], config)):
        raise ValueError("Checkpoint, experiment and evaluation configuration do not match.")
    commit = subprocess.check_output(["git", "-C", str(paths["lithobench_root"]),
                                      "rev-parse", "HEAD"], text=True).strip()
    if metadata["lithobench_commit"] != commit:
        raise ValueError("Evaluation LithoBench commit differs from the training commit.")
    samples = evaluation_rows(config, paths, config_stem, smoke)
    if smoke:
        catalog_sha = file_sha256(paths["data_root"] / "smoke" / "manifest.csv")
    else:
        audit = json.loads((paths["manifest_dir"] / config_stem / "split_audit.json").read_text())
        catalog_sha = audit["catalog_sha256"]
        if metadata["manifest_sha256"] != audit["training_manifest_sha256"]:
            raise ValueError("Checkpoint training manifests differ from the evaluation audit.")
    source = {row["sample_id"]: (root, row) for root, row in samples}
    if len(source) != len(samples):
        raise ValueError("Duplicate sample IDs in the evaluation manifest.")
    checkpoint_sha = file_sha256(checkpoint)
    key = hashlib.sha256(json.dumps({
        "checkpoint": checkpoint_sha, "catalog": catalog_sha, "protocol": settings, "native": require_native,
        "schema": 1,
    }, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    completion = output / "evaluation_metadata.json"
    if resume and completion.is_file():
        previous = json.loads(completion.read_text(encoding="utf-8"))
        if (previous.get("resume_key") == key and
                all((output / f"per_sample_metrics.{ext}").is_file() for ext in ("csv", "parquet"))):
            print(f"{experiment}: using completed evaluation in {output}", flush=True)
            return
    completion.unlink(missing_ok=True)
    progress = EvaluationProgress(output, key, resume)
    if not progress.rows.keys() <= source.keys():
        raise ValueError("Resume journal contains layouts outside the current evaluation set.")
    model = build_model(config, experiment).to(device).eval()
    model.load_state_dict(saved["model"])
    simulator = LithoSim(config, device=device)
    warmups = settings["timing"]["warmup_iterations"]
    grid, _, _ = _incoming(*samples[0], config, device)
    for _ in range(warmups):
        model(grid)
    sync(device)
    morphology = settings["postprocess"]["kernel_size"]
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    for index, (root, row) in enumerate(samples, start=1):
        if row["sample_id"] in progress.rows:
            continue
        incoming, target, source_shape = _incoming(root, row, config, device)
        prediction, duration = _time_forward(model, incoming, device)
        shot_seed = int.from_bytes(hashlib.sha256(f"{config['seed']}:{row['sample_id']}".encode())
                                   .digest()[:4], "big")
        raw, mask, _ = eval_raw(prediction[0, 0], target, simulator, count_shots=True,
                                shot_seed=shot_seed, return_images=True)
        clean = postprocess_mask(mask, morphology)
        processed = (raw if torch.equal(mask.cpu(), clean) else
                     eval_raw(clean, target, simulator, count_shots=True, shot_seed=shot_seed,
                              prepared_binary=True))
        if require_native and (raw["shot_count"] is None or processed["shot_count"] is None):
            raise RuntimeError(f"Native Shot Count backend unavailable: {raw.get('shot_backend_error') or processed.get('shot_backend_error')}")
        progress.append({field: row[field] for field in
                         ("sample_id", "dataset", "split", "asset_kind", "layout_path")} | {
            "run_id": run.parent.name, "experiment": experiment, "result_role": expected_role,
            "config_stem": config_stem, "checkpoint": str(checkpoint.relative_to(paths["artifacts_root"])),
            "model_device": str(device), "simulation_device": str(simulator.compute_device),
            "device_name": device_name,
            "simulation_cpu_fallback": simulator.cpu_fallback, "inference_ms": duration,
            "model_resolution": incoming.shape[-1], "eval_resolution": 2048, "shot_resolution": 256,
            "target_source_height": source_shape[0], "target_source_width": source_shape[1],
            "warmup_iterations": warmups, "postprocess_kernel": morphology,
        } | _metrics(raw, processed))
        if index % 50 == 0 or index == len(samples):
            print(f"{experiment}: evaluated {index}/{len(samples)} layouts", flush=True)

    progress.flush()
    rows = [progress.rows[row["sample_id"]] for _, row in samples]
    write_metrics(rows, output)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    if model.first_op is not None:
        import matplotlib
        matplotlib.use("Agg")
        save_phase_kernel(model.first_op, figures / "op_phase.png")
    selected = []
    for rank, (bucket, pick) in enumerate(_representative_rows(rows, settings["representative_limit"]), 1):
        incoming, target, _ = _incoming(*source[pick["sample_id"]], config, device)
        with capture_bottleneck(model) as activations:
            prediction = model(incoming)[0, 0]
        _, mask, nominal = eval_raw(prediction, target, simulator, return_images=True)
        name = f"{rank:02}_{bucket}_{Path(pick['sample_id']).name}.png"
        save_representative(figures / name, target, mask, nominal, activations[-1], pick["sample_id"])
        selected.append({"rank": rank, "id_ood": bucket, "sample_id": pick["sample_id"], "file": name})
    _write_json(completion, {
        "checkpoint_sha256": checkpoint_sha, "lithobench_commit": commit, "resume_key": key,
        "protocol": settings, "fft_probe": asdict(simulator.fft_probe),
        "timing_boundary": "model forward only, synchronized, batch size 1",
        "morphology": "binary opening followed by closing; square kernel on native grid",
        "representatives": selected,
    })
    print(f"Evaluated {len(rows)} layouts -> {output}", flush=True)


def evaluation_path(paths, config_stem, run_id, experiment, smoke):
    run = run_directory(paths, config_stem, experiment, run_id, smoke)
    root = paths["artifacts_root"] / ("smoke/evaluations" if smoke else "evaluations")
    output = root / config_stem / run_id / experiment
    if AUTODL_DISK.is_dir():
        require_autodl_storage(output)
    return run, output


def read_completed_metrics(directory, experiment, config_stem, run_id):
    if not (directory / "evaluation_metadata.json").is_file():
        raise FileNotFoundError(f"Evaluation is incomplete: {directory}")
    frame = pd.read_parquet(directory / "per_sample_metrics.parquet")
    for field, value in (("experiment", experiment), ("config_stem", config_stem), ("run_id", run_id)):
        if frame.empty or not frame[field].eq(value).fillna(False).all():
            raise ValueError(f"Evaluation metrics have unexpected {field}: {directory}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", choices=ALL_EXPERIMENTS)
    parser.add_argument("--run-id", default="default")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--require-native-shots", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed evaluation or journaled rows.")
    parser.add_argument("--combine", nargs="+", choices=ALL_EXPERIMENTS)
    parser.add_argument("--combine-output", type=Path, help="Write combined metrics only to this directory.")
    parser.add_argument("--baseline-run-id", help="Source run ID for base experiments in --combine.")
    parser.add_argument("--baseline-artifacts-root", type=Path, help="Artifact root of the baseline run.")
    args = parser.parse_args()
    if (args.combine_output or args.baseline_run_id or args.baseline_artifacts_root) and not args.combine:
        parser.error("Combine options require --combine.")
    if args.baseline_artifacts_root and not args.baseline_run_id:
        parser.error("--baseline-artifacts-root requires --baseline-run-id.")
    if args.baseline_run_id and not args.combine_output:
        parser.error("Cross-run combining requires --combine-output.")
    config = load_config(args.config)
    paths = resolve_paths(config)
    experiment = args.experiment or config["experiment"]
    run, output = evaluation_path(paths, args.config.stem, args.run_id, experiment, args.smoke)
    if args.combine:
        tables = []
        root = paths["artifacts_root"] / ("smoke/evaluations" if args.smoke else "evaluations")
        for experiment in args.combine:
            baseline = args.baseline_run_id is not None and experiment in BASE_EXPERIMENTS
            run_id = args.baseline_run_id if baseline else args.run_id
            _, path = evaluation_path(paths, args.config.stem, run_id, experiment, args.smoke)
            if baseline and args.baseline_artifacts_root:
                path = args.baseline_artifacts_root / path.relative_to(paths["artifacts_root"])
            tables.append(read_completed_metrics(path, experiment, args.config.stem, run_id))
        if args.baseline_run_id:
            sample_key = ["dataset", "split", "sample_id"]
            expected = set(tables[0][sample_key].itertuples(index=False, name=None))
            if any(set(table[sample_key].itertuples(index=False, name=None)) != expected for table in tables):
                raise ValueError("Cross-run evaluation manifests have different sample keys.")
        combined = pd.concat(tables, ignore_index=True)
        if args.combine_output:
            if AUTODL_DISK.is_dir():
                require_autodl_storage(args.combine_output)
            write_metrics(combined, args.combine_output)
        else:
            write_metrics(combined, output.parent)
            write_metrics(combined, root)
        return
    evaluate(config, paths, args.config.stem, experiment, run, output, smoke=args.smoke,
             device=args.device, require_native=args.require_native_shots, resume=args.resume)


if __name__ == "__main__":
    main()
