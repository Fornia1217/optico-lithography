"""Factorial objective, training-only artifacts, and incremental exports."""

from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.evaluator import INTEGER_META, INTEGER_METRICS, STRING_META, main as evaluate_cli, write_metrics
from src.evaluation.lithosim_wrapper import LithoSim
from src.evaluation.pack_results import package
from src.models.baselines import build_model, trainable_parameters
from src.project_config import (
    DEFAULT_OPTICO_PLUS, DIFFICULTY_EXPERIMENTS, EDGE_TV_EXPERIMENTS, INNOVATION_EXPERIMENTS,
    config_matches, experiment_role, load_config,
)
from src.spark_jobs.difficulty_weights import WEIGHTS_AUDIT, WEIGHTS_CSV
from src.spark_jobs.layout_features import SOURCE_FIELDS, file_sha256
from src.training.data import training_datasets
from src.training.losses import EdgeTVLoss, PhysicsLoss, TVLoss, build_edge_tv_weight_map
from src.training.trainer import _epoch


job = importlib.import_module("src.spark_jobs.01b_train_difficulty_weights")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("reduction", ["mean", "none"])
def test_edge_tv_unit_weights_equal_tv(reduction):
    torch.manual_seed(9)
    mask = torch.randn(3, 1, 29, 35, requires_grad=True)
    guide = torch.rand_like(mask, requires_grad=True)
    edge = EdgeTVLoss(flat_weight=1, edge_weight=1, corner_weight=1)
    plain_loss = TVLoss()(mask, reduction=reduction)
    edge_loss = edge(mask, guide, reduction=reduction)
    assert torch.equal(plain_loss, edge_loss)
    if reduction == "none":
        assert edge_loss.shape == (3,)
    plain_grad = torch.autograd.grad(plain_loss.sum(), mask)[0]
    edge_grad = torch.autograd.grad(edge_loss.sum(), mask)[0]
    assert torch.equal(plain_grad, edge_grad)


def test_edge_tv_weights_follow_regions_and_midpoints():
    guide = torch.zeros(2, 1, 48, 48)
    guide[0, 0, 12:36, 12:36] = 1
    guide[1, 0, 12:20, 12:20] = 1
    guide[1, 0, 20:28, 20:28] = 1
    guide.requires_grad_()
    weights = build_edge_tv_weight_map(guide)
    corner, edge, flat = (weights[0, 0, y, x].item() for y, x in [(12, 12), (24, 12), (4, 4)])
    assert [corner, edge, flat] == pytest.approx([0.10, 0.30, 1.10])
    assert corner < edge < flat
    zero_radius = build_edge_tv_weight_map(guide, edge_radius=0, corner_radius=0)
    torch.testing.assert_close(zero_radius[1, 0, 19:21, 19:21], torch.full((2, 2), 0.10))
    # Constant guides above the threshold have corners only at the padded exterior.
    torch.testing.assert_close(build_edge_tv_weight_map(torch.ones(1, 1, 8, 8), corner_radius=0)[0, 0, 0, 0],
                               torch.tensor(0.10))
    mask = torch.rand_like(guide, requires_grad=True)
    loss = EdgeTVLoss()(mask, guide, reduction="none")
    midpoint_y = (weights[..., 1:, :] + weights[..., :-1, :]) / 2
    midpoint_x = (weights[..., :, 1:] + weights[..., :, :-1]) / 2
    expected = ((mask.diff(dim=-2).abs() * midpoint_y).mean(dim=(1, 2, 3))
                + (mask.diff(dim=-1).abs() * midpoint_x).mean(dim=(1, 2, 3)))
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    loss.mean().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(mask.grad).all()
    assert torch.count_nonzero(mask.grad) and guide.grad is None and not weights.requires_grad


class LinearSimulator:
    def nominal(self, mask):
        return mask * 0.5


@pytest.mark.parametrize("n", [4, 8])
def test_weighted_physics_accumulation(n):
    incoming = torch.tensor([[[[0.25, 0.50], [0.75, 1.0]]]]).repeat(n, 1, 1, 1)
    incoming[1::2] *= 0.5
    target = torch.zeros_like(incoming)
    weights = torch.tensor([0.5, 0.75, 1.25, 1.5]).repeat(n // 4)
    criterion = PhysicsLoss(LinearSimulator(), (2, 2), 0.125, simulation_batch_size=3)
    mask = 0.5 * incoming
    mse = (0.5 * mask - target).square().flatten(1).mean(dim=1)
    tv = TVLoss()(mask, reduction="none")
    expected = ((mse + 0.125 * tv) * weights).mean(), mse.mean(), tv.mean()
    for actual, reference in zip(criterion(mask, target, sample_weights=weights), expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    dataset = TensorDataset(incoming, target, target, weights)
    updates = []
    for micro in (1, 2, 4) if n == 4 else (1, 2, 4, 8):
        model = nn.Conv2d(1, 1, 1, bias=False)
        nn.init.constant_(model.weight, 0.5)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
        loader = DataLoader(dataset, batch_size=micro)
        stats = _epoch(model, loader, torch.device("cpu"), 2, criterion, optimizer=optimizer,
                       scaler=torch.amp.GradScaler("cuda", enabled=False), accumulation=n // micro)
        assert stats["updates"] == 1
        assert stats["loss"] == expected[0].item()
        updates.append(model.weight.detach().clone())
    assert updates[0].item() != 0.5
    assert all(torch.equal(updates[0], update) for update in updates)

    val = _epoch(model, DataLoader(dataset, batch_size=n), torch.device("cpu"), 2, criterion)
    assert val["loss"] == criterion(model(incoming), target)[0].item()


@pytest.mark.parametrize("weights", [[0, 1], [float("nan"), 1], [1, float("inf")], [-1, 1], [[1], [1]]])
def test_invalid_sample_weights(weights):
    criterion = PhysicsLoss(LinearSimulator(), (2, 2), 0)
    tensors = torch.zeros(2, 1, 2, 2)
    with pytest.raises(ValueError, match="weights"):
        criterion(tensors, tensors, sample_weights=torch.tensor(weights))


def synthetic_manifests(root, config):
    def row(sample_id, split):
        return dict.fromkeys(SOURCE_FIELDS, "") | {
            "sample_id": sample_id, "dataset": config["data"]["dataset"], "split": split,
            "asset_kind": "cloud", "expected_sha256": sample_id * 64,
        }

    root.mkdir(parents=True)
    train = [row(str(i), "train") for i in range(5)]
    validation = [row("v", "validation")]
    catalog = train + validation + [row("t", "test"), row("o", "ood")]
    for split, members in (("train", train), ("validation", validation)):
        pd.DataFrame(members).to_csv(root / f"{split}_manifest.csv", index=False)
    catalog = pd.DataFrame(catalog).assign(
        corner_density=[0.00, 0.01, 0.01, 0.11, 0.31, 8.0, 9.0, 10.0],
        pattern_density=[0.01, 0.03, 0.02, 0.04, 0.04, 8.0, 9.0, 10.0],
        error="",
    )
    catalog["sha256"] = catalog["expected_sha256"]
    audit = {
        "passed": True,
        "counts": {"train": len(train)},
        "training_manifest_sha256": {
            path.name: file_sha256(path) for path in root.glob("*_manifest.csv")
        },
        "split_rules": {"seed": config["seed"], "dataset": config["data"]["dataset"],
                        "train_fraction": config["data"]["train_fraction"],
                        "validation_fraction": config["data"]["validation_fraction_of_upstream_train"]},
    }
    (root / "split_audit.json").write_text(json.dumps(audit))
    return catalog


@pytest.fixture(scope="module")
def spark_session():
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.master("local[2]").appName("OptiCoPlusTests").getOrCreate()
    yield spark
    spark.stop()


@pytest.mark.parametrize("extension", ["parquet", "csv"])
def test_difficulty_backends_and_persisted_training_inputs(tmp_path, spark_session, extension):
    config = load_config()
    source = tmp_path / "manifests/metal_256_full"
    catalog = synthetic_manifests(source, config)
    getattr(catalog, f"to_{extension}")(source / f"layout_features.{extension}", index=False)
    reports = [job.generate(source, output, config, backend, spark=spark_session)
               for output, backend in [(source, "spark"), (tmp_path / "pandas", "pandas")]]
    left, right = (pd.read_csv(output / WEIGHTS_CSV, dtype={"sample_id": str})
                   for output in (source, tmp_path / "pandas"))
    assert left["sample_id"].tolist() == list("01234")
    assert left["split"].tolist() == ["train"] * 5
    assert left["corner_rank"].tolist() == [0, 0.25, 0.25, 0.75, 1]
    assert left["pattern_rank"].tolist() == [0, 0.5, 0.25, 0.75, 0.75]
    pd.testing.assert_series_equal(left["difficulty_quartile"], right["difficulty_quartile"])
    numeric = left.select_dtypes("number").columns
    assert (left[numeric] - right[numeric]).abs().max().max() < 1e-12
    assert all(abs(report["weight_mean"] - 1.0) < 1e-12 for report in reports)
    assert left["sample_weight"].mean() == pytest.approx(1.0, abs=1e-14)
    # Formal training must still work when the mixed-split feature catalog is unavailable.
    (source / f"layout_features.{extension}").unlink()
    paths = {"manifest_dir": source.parent, "data_root": tmp_path}
    train, val, signature = training_datasets(config, paths, source.name, use_difficulty_weights=True)
    assert train.difficulty_weights == pytest.approx(dict(zip(left["sample_id"], left["sample_weight"])))
    assert val.difficulty_weights is None
    assert train.difficulty_weights_sha256 == reports[0]["weights_sha256"]
    assert signature["train_manifest.csv"] == reports[0]["train_manifest_sha256"]
    with (source / WEIGHTS_CSV).open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="audit"):
        training_datasets(config, paths, source.name, use_difficulty_weights=True)


@pytest.mark.parametrize("bad_split", ["validation", "test", "ood"])
def test_reject_a_heldout_id_labeled_as_train(tmp_path, bad_split):
    source = tmp_path / "input"
    config = load_config()
    catalog = synthetic_manifests(source, config)
    catalog.loc[catalog["split"].eq(bad_split), "split"] = "train"
    catalog.to_parquet(source / "layout_features.parquet", index=False)
    with pytest.raises(ValueError, match="training IDs"):
        job.generate(source, tmp_path / "weights", config, "pandas")
    assert not (tmp_path / "weights").exists()


def test_spark_rejects_duplicate_ids_and_audit_requires_true_and_matching_sha(tmp_path, spark_session):
    source = tmp_path / "input"
    config = load_config()
    catalog = synthetic_manifests(source, config)
    duplicated = catalog.iloc[[0]].assign(split="ood")
    pd.concat([catalog, duplicated]).to_parquet(source / "layout_features.parquet", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        job.generate(source, tmp_path / "weights", config, "spark", spark=spark_session)
    audit_path = source / "split_audit.json"
    audit = json.loads(audit_path.read_text())
    audit_path.write_text(json.dumps(audit | {"passed": 1}))
    with pytest.raises(ValueError, match="passing audit"):
        job.generate(source, tmp_path / "weights", config, "pandas")
    audit_path.write_text(json.dumps(audit))
    with (source / "train_manifest.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="SHA-256"):
        job.generate(source, tmp_path / "weights", config, "pandas")


def test_config_matches_legacy_and_rejects_divergent_hyperparameters():
    current = load_config()
    assert current["optico_plus"] == DEFAULT_OPTICO_PLUS
    assert load_config(Path("configs/metal_256_subset.yaml"))["optico_plus"] == DEFAULT_OPTICO_PLUS
    recorded = deepcopy(current)
    del recorded["optico_plus"]
    del recorded["training"]["num_workers"]
    assert config_matches(recorded, current)
    edited = deepcopy(current)
    edited["optico_plus"]["edge_tv"]["edge_radius"] += 1
    assert not config_matches(recorded, edited)
    assert not config_matches(current, edited)
    assert config_matches(edited, edited)


@pytest.mark.parametrize("experiment", INNOVATION_EXPERIMENTS)
def test_innovation_model_size_and_stage2_gradients(experiment):
    torch.manual_seed(42)
    config = load_config()
    model = build_model(config, experiment)
    base = build_model(config, "E2")
    assert type(model) is type(base)
    assert trainable_parameters(model) == trainable_parameters(base) == 1_034_209
    assert {name: value.shape for name, value in model.state_dict().items()} == {
        name: value.shape for name, value in base.state_dict().items()
    }
    layouts = torch.rand((2, 1, 256, 256), requires_grad=True)
    edge = experiment in EDGE_TV_EXPERIMENTS
    criterion = PhysicsLoss(LithoSim(config, device=torch.device("cpu")), (128, 128),
                            0.001 if edge else 0, tv_mode="edge_adaptive" if edge else "uniform",
                            simulation_batch_size=1)
    weights = torch.tensor([0.75, 1.25]) if experiment in DIFFICULTY_EXPERIMENTS else None
    truth = (layouts > 0.55).float()
    loss, *_ = criterion(model(layouts.detach()), truth, guide=layouts, sample_weights=weights)
    loss.backward()
    assert layouts.grad is None
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad), name


def metrics_fixture(stem, run_id, experiment):
    return dict.fromkeys(STRING_META, "toy") | dict.fromkeys(
        (*INTEGER_META, *INTEGER_METRICS, *(f"pp_{name}" for name in INTEGER_METRICS)), 0,
    ) | {"config_stem": stem, "run_id": run_id, "experiment": experiment}


def test_incremental_package_selects_metrics_and_audit(tmp_path):
    stem, run_id, experiment = "metal_256_full", "increment", "E2_C"
    base = tmp_path / "artifact-root"
    manifest = base / "manifests" / stem
    run = base / "runs/formal" / stem / run_id
    evaluation = base / "evaluations" / stem / run_id
    (run / experiment).mkdir(parents=True)
    manifest.mkdir(parents=True)
    for name in ("layout_features.parquet", "split_audit.json", "train_manifest.csv",
                 "validation_manifest.csv", WEIGHTS_AUDIT, WEIGHTS_CSV):
        (manifest / name).touch()
    for name in ("cloud_run.log", "nvidia_smi_memory.csv", "nvidia_gpu_inventory.csv", "nvidia_smi_peak_mib.json"):
        (run / name).touch()
    for name in ("best.pt", "training.jsonl", "metadata.json", "train.log", "evaluate.log"):
        (run / experiment / name).touch()
    row = metrics_fixture(stem, run_id, experiment)
    write_metrics([row], evaluation / experiment)
    (evaluation / experiment / "evaluation_metadata.json").write_text('{"representatives": []}')
    write_metrics([row, row | {"experiment": "E0"}], evaluation)
    paths = {"artifacts_root": base, "run_dir": base / "runs", "manifest_dir": base / "manifests"}
    bundle = tmp_path / "incremental.tar.gz"
    package(paths, stem, run_id, bundle, [experiment], no_clobber=True)
    digest = file_sha256(bundle)
    with pytest.raises(FileExistsError):
        package(paths, stem, run_id, bundle, [experiment], no_clobber=True)
    assert file_sha256(bundle) == digest
    with tarfile.open(bundle) as archive:
        names = archive.getnames()
        assert any(name.endswith(WEIGHTS_CSV) for name in names)
        assert any(name.endswith(WEIGHTS_AUDIT) for name in names)
        assert not any("E0" in name for name in names)
        aggregate = f"optico_artifacts/evaluations/{stem}/{run_id}/per_sample_metrics.csv"
        assert pd.read_csv(archive.extractfile(aggregate))["experiment"].tolist() == [experiment]


def test_cross_run_combine_preserves_provenance_and_checks_sample_coverage(tmp_path, monkeypatch):
    stem = "metal_256_full"
    baseline_root, innovation_root = tmp_path / "baseline", tmp_path / "innovation"
    baseline = baseline_root / "evaluations" / stem / "autodl_full" / "E2"
    innovation = innovation_root / "evaluations" / stem / "optico_plus" / "E2_C"
    base_row = metrics_fixture(stem, "autodl_full", "E2")
    innovation_row = metrics_fixture(stem, "optico_plus", "E2_C")
    for directory, row in ((baseline, base_row), (innovation, innovation_row)):
        write_metrics([row], directory)
        (directory / "evaluation_metadata.json").write_text("{}")
    original = file_sha256(baseline / "per_sample_metrics.parquet")
    output = tmp_path / "combined"
    monkeypatch.setenv("OPTICO_ARTIFACTS_ROOT", str(innovation_root))
    monkeypatch.setattr(sys, "argv", [
        "evaluator", "--run-id", "optico_plus", "--baseline-run-id", "autodl_full",
        "--baseline-artifacts-root", str(baseline_root), "--combine-output", str(output),
        "--combine", "E2", "E2_C",
    ])
    evaluate_cli()
    combined = pd.read_parquet(output / "per_sample_metrics.parquet")
    assert combined["run_id"].tolist() == ["autodl_full", "optico_plus"]
    assert combined["experiment"].tolist() == ["E2", "E2_C"]
    assert file_sha256(baseline / "per_sample_metrics.parquet") == original
    write_metrics([innovation_row | {"sample_id": "another"}], innovation)
    with pytest.raises(ValueError, match="different sample keys"):
        evaluate_cli()


def test_zero_tv_weighted_logs_zero_and_smoke_role_isolation():
    mask = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]], [[[1.0, 0.0], [0.0, 1.0]]]])
    target = torch.zeros_like(mask)
    criterion = PhysicsLoss(LinearSimulator(), (2, 2), 0.0)
    _, _, tv = criterion(mask, target, sample_weights=torch.tensor([0.75, 1.25]))
    assert tv.item() == 0.0
    for exp in INNOVATION_EXPERIMENTS:
        assert experiment_role(exp, smoke=False) == "project_innovation"
        assert experiment_role(exp, smoke=True) == "engineering_smoke"
