"""Two-stage ILT training, with reproducible epoch-boundary resume."""

import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
from tempfile import gettempdir
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler

from src.evaluation.lithosim_wrapper import LithoSim, select_device
from src.models.baselines import build_model, trainable_parameters
from src.project_config import (
    ALL_EXPERIMENTS, AUTODL_DISK, DEFAULT_CONFIG, DEFAULT_OPTICO_PLUS, DIFFICULTY_EXPERIMENTS,
    EDGE_TV_EXPERIMENTS, INNOVATION_EXPERIMENTS, config_matches, experiment_role, load_config,
    loader_settings, require_autodl_storage, resolve_paths,
)
from src.training.data import training_datasets
from src.training.losses import PhysicsLoss


def run_directory(paths, config_stem, experiment, run_id, smoke):
    for value in (config_stem, experiment, run_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(f"Invalid run path element: {value!r}")
    directory = (paths["run_dir"] / ("smoke" if smoke else "formal") /
                 config_stem / run_id / experiment).resolve()
    if not directory.is_relative_to(paths["run_dir"]):
        raise ValueError("Run path must be inside the configured run root.")
    if AUTODL_DISK.is_dir():
        require_autodl_storage(directory)
    return directory


def atomic_save(content, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def write_history(run, history):
    log = run / "training.jsonl"
    temporary = log.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(record) + "\n" for record in history))
    temporary.replace(log)


def freeze_seed(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _configure_worker(_worker_id):
    import cv2
    cv2.setNumThreads(1)


def make_loaders(train_data, val_data, device, settings, seed):
    """Reuse workers across epochs while keeping the epoch sampler RNG independent."""
    workers = settings["num_workers"]
    pinned = device.type == "cuda"
    sampler_rng = torch.Generator()
    options = {
        "batch_size": settings["micro_batch_size"], "num_workers": workers,
        "pin_memory": pinned, "persistent_workers": pinned and workers > 0,
    }
    if workers:
        # Keep prefetch memory bounded for native 2048 px layout tensors.
        options.update(worker_init_fn=_configure_worker, prefetch_factor=1)
    train_loader = DataLoader(train_data, sampler=RandomSampler(train_data, generator=sampler_rng),
                              generator=torch.Generator().manual_seed(seed), **options)
    val_loader = DataLoader(val_data, generator=torch.Generator().manual_seed(seed + 1), **options)
    return train_loader, val_loader, sampler_rng


def _epoch(model, loader, device, stage, loss_fn, *, optimizer=None, scaler=None, accumulation=1):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(3, dtype=torch.float64, device="cpu")
    updates = count = 0
    micro = loader.batch_size
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for index, batch_data in enumerate(loader):
            target, reference, native, *weights = batch_data
            incoming = target.to(device, non_blocking=loader.pin_memory)
            amp = training and scaler.is_enabled()
            with torch.autocast(device_type="cuda", enabled=True) if amp else nullcontext():
                mask = model(incoming)
            if stage == 1:
                loss = F.mse_loss(mask.float(), reference.to(device, non_blocking=loader.pin_memory))
                terms = loss, loss, torch.zeros_like(loss)
            else:
                sample_weights = weights[0].to(device, non_blocking=loader.pin_memory) if training and weights else None
                terms = loss_fn(mask, native.to(device, non_blocking=loader.pin_memory),
                                guide=incoming, sample_weights=sample_weights)
                loss = terms[0]
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite loss in stage {stage}, microbatch {index}.")
            batch = len(target)
            count += batch
            totals += torch.stack([value.detach().cpu().double() for value in terms]) * batch
            if training:
                start = (index // accumulation) * accumulation * micro
                window = min(micro * accumulation, len(loader.dataset) - start)
                scaler.scale(loss * (batch / window)).backward()
                if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                    if not amp:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    updates += int(scaler.get_scale() >= scale)
                    optimizer.zero_grad(set_to_none=True)
    return {"loss": float(totals[0] / count), "mse": float(totals[1] / count),
            "tv": float(totals[2] / count), "samples": count, "updates": updates}


def train(config, paths, config_stem, experiment, run, *, smoke=False, resume=None,
          device=None, amp_override=None, **loader_overrides):
    if run.joinpath("last.pt").exists() and resume is None:
        raise FileExistsError(f"Run exists. Use --resume or select a different run ID: {run}")
    device = select_device() if device is None else torch.device(device)
    settings = config["training"]
    loading = loader_settings(settings, **loader_overrides)
    amp_setting = settings["amp"] if amp_override is None else amp_override
    if amp_setting not in (True, False, "auto"):
        raise ValueError("AMP setting must be auto or boolean.")
    amp = experiment != "E0" and device.type == "cuda" and amp_setting is not False
    use_difficulty_weights = experiment in DIFFICULTY_EXPERIMENTS
    train_data, val_data, signature = training_datasets(
        config, paths, config_stem, smoke=smoke, use_difficulty_weights=use_difficulty_weights,
    )
    freeze_seed(config["seed"], device)
    model = build_model(config, experiment).to(device)
    sim = LithoSim(config, device=device)
    grid = (128, 128) if smoke else tuple(settings["stage2"]["simulation_size"])
    if grid != (2048, 2048) and not smoke:
        raise ValueError("The current formal protocol requires the native 2048×2048 LithoSim grid.")
    edge_adaptive = experiment in EDGE_TV_EXPERIMENTS
    tv_mode = "edge_adaptive" if edge_adaptive else "uniform"
    edge_config = config.get("optico_plus", DEFAULT_OPTICO_PLUS)["edge_tv"] if edge_adaptive else None
    tv = settings["stage2"]["lambda_tv"] if edge_adaptive or experiment in ("E3", "E4") else 0.0
    simulation_batch_size = 1 if device.type == "cuda" else None
    physics = PhysicsLoss(sim, grid, tv, simulation_batch_size=simulation_batch_size,
                          tv_mode=tv_mode, edge_tv_kwargs=edge_config)
    loader, val, sampler_rng = make_loaders(train_data, val_data, device, loading, config["seed"])
    duration = [1, 1] if smoke else [settings["stage1"]["epochs"], settings["stage2"]["epochs"]]
    if any(type(epochs) is not int or epochs < 1 for epochs in duration):
        raise ValueError("Both training stages require at least one epoch.")
    provenance = subprocess.check_output(["git", "-C", str(paths["lithobench_root"]),
                                          "rev-parse", "HEAD"], text=True).strip()
    metadata = {
        "role": experiment_role(experiment, smoke),
        "experiment": experiment, "run_id": run.parent.name, "config_stem": config_stem,
        "config": config, "manifest_sha256": signature, "lithobench_commit": provenance,
        "amp": amp, "device": str(device), "sim_device": str(sim.compute_device),
        "sim_cpu_fallback": sim.cpu_fallback, "stage2_grid": list(grid),
        "trainable_parameters": trainable_parameters(model), "train_samples": len(train_data),
        "validation_samples": len(val_data), "stage_epochs": duration,
        "dataloader": loading, "simulation_batch_size": simulation_batch_size,
        "stage2_lambda_tv": tv,
    }
    innovation_fields = ()
    if experiment in INNOVATION_EXPERIMENTS:
        innovation_metadata = {
            "smoke": smoke, "tv_mode": tv_mode, "edge_tv_config": edge_config,
            "use_difficulty_weights": use_difficulty_weights,
            "difficulty_weights_sha256": train_data.difficulty_weights_sha256,
        }
        metadata.update(innovation_metadata)
        innovation_fields = tuple(innovation_metadata)
    run.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    saved = None
    if resume:
        source = run / "last.pt" if resume == "auto" else Path(resume)
        saved = torch.load(source, map_location="cpu", weights_only=True)
        if not config_matches(saved["metadata"]["config"], config):
            raise ValueError("Resume mismatch in config.")
        for field in ("role", "run_id", "config_stem", "experiment", "manifest_sha256",
                      "lithobench_commit", "amp", "stage2_grid", *innovation_fields):
            if field not in saved["metadata"] or saved["metadata"][field] != metadata[field]:
                raise ValueError(f"Resume mismatch in {field}.")
        model.load_state_dict(saved["model"])
        history = saved["history"]
        best = saved["best_validation"]
        # Recover the best member of the resumed history even when restarting an older epoch.
        if saved["stage"] == 2:
            best_record = min((record for record in history if record["stage"] == 2),
                              key=lambda record: record["validation"]["loss"])
            best_checkpoint = saved if saved["is_best"] else torch.load(
                source.parent / f"stage2_epoch{best_record['epoch']:03}.pt",
                map_location="cpu", weights_only=True)
            if best_checkpoint["metadata"] != saved["metadata"] or not best_checkpoint["is_best"]:
                raise ValueError("Unable to recover the best Stage 2 checkpoint.")
            best_path = run / "best.pt"
            existing = (torch.load(best_path, map_location="cpu", weights_only=True)
                        if best_path.is_file() else None)
            if (existing is None or existing["epoch"] != best_checkpoint["epoch"]
                    or existing["metadata"] != best_checkpoint["metadata"]
                    or existing["history"] != best_checkpoint["history"]):
                atomic_save(best_checkpoint, best_path)
    (run / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    write_history(run, history)
    for stage, epochs in enumerate(duration, start=1):
        if saved and saved["stage"] > stage:
            continue
        start_epoch = saved["epoch"] + 1 if saved and saved["stage"] == stage else 1
        if start_epoch > epochs:
            continue
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        schedule = settings["stage2"]["scheduler"]
        scheduler = (torch.optim.lr_scheduler.StepLR(optimizer, schedule["step_size"], gamma=schedule["gamma"])
                     if stage == 2 else None)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        if start_epoch > 1:
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            if scheduler is not None:
                scheduler.load_state_dict(saved["scheduler"])
        for epoch in range(start_epoch, epochs + 1):
            seed = config["seed"] + stage * 100000 + epoch
            freeze_seed(seed, device)
            sampler_rng.manual_seed(seed)
            # Match the previous shuffle sequence, which drew the DataLoader base seed first.
            torch.empty((), dtype=torch.int64).random_(generator=sampler_rng)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            lr = optimizer.param_groups[0]["lr"]
            started = perf_counter()
            measured = _epoch(model, loader, device, stage, physics, optimizer=optimizer,
                              scaler=scaler, accumulation=loading["grad_accum_steps"])
            train_wall_s = perf_counter() - started
            started = perf_counter()
            validation = _epoch(model, val, device, stage, physics)
            validation_wall_s = perf_counter() - started
            if scheduler is not None:
                scheduler.step()
            is_best = stage == 2 and validation["loss"] < best
            if is_best:
                best = validation["loss"]
            record = {
                "stage": stage, "epoch": epoch, "lr": lr, "train": measured,
                "dataloader": loading,
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                "validation": validation, "train_wall_s": train_wall_s, "validation_wall_s": validation_wall_s,
                "cuda_peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                              if device.type == "cuda" else None),
            }
            history.append(record)
            checkpoint = {
                "metadata": metadata, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "scaler": scaler.state_dict(), "stage": stage, "epoch": epoch,
                "best_validation": best, "is_best": is_best, "history": history,
            }
            atomic_save(checkpoint, run / f"stage{stage}_epoch{epoch:03}.pt")
            atomic_save(checkpoint, run / "last.pt")
            if is_best:
                atomic_save(checkpoint, run / "best.pt")
            write_history(run, history)
            print(json.dumps(record), flush=True)
    print(f"Training finished: {run}", flush=True)
    return run / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", choices=ALL_EXPERIMENTS)
    parser.add_argument("--run-id", default="default")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", nargs="?", const="auto")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--grad-accum-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    overrides = {"micro_batch_size": args.micro_batch_size, "grad_accum_steps": args.grad_accum_steps,
                 "num_workers": args.num_workers}
    try:
        loader_settings(config["training"], **overrides)
    except ValueError as exc:
        parser.error(str(exc))
    paths = resolve_paths(config)
    experiment = args.experiment or config["experiment"]
    run = run_directory(paths, args.config.stem, experiment, args.run_id, args.smoke)
    run.mkdir(parents=True, exist_ok=True)
    lock_path = run / ".training.lock"
    if os.environ.get("OPTICO_COLAB_DRIVE"):
        # Drive FUSE does not reliably provide POSIX locks across Colab runtimes.
        name = hashlib.sha256(str(run).encode()).hexdigest()
        lock_path = Path(gettempdir()) / f"optico-{name}.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Training already owns this run: {run}")
        train(config, paths, args.config.stem, experiment, run, smoke=args.smoke,
              resume=args.resume, device=args.device, amp_override=args.amp, **overrides)


if __name__ == "__main__":
    main()
