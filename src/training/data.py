"""Load frozen Phase 1 manifests without mixing development and blind sets."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.project_config import DEFAULT_OPTICO_PLUS
from src.spark_jobs.difficulty_weights import WEIGHTS_AUDIT, WEIGHTS_CSV, pandas_weights, validate_hyperparameters
from src.spark_jobs.layout_features import SOURCE_FIELDS, count_corners, file_sha256, rasterize_glp
from src.training.losses import resize


def manifest_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not set(SOURCE_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid Phase 1 schema: {path}")
        return list(reader)


def scoped_path(root, name):
    path = (root / name).resolve()
    if not name or Path(name).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Expected relative artifact path under {root}: {name}")
    return path


def load_layout(path, expected_hash=None, *, binary=True):
    path = Path(path)
    if path.suffix.lower() == ".glp":
        if expected_hash and file_sha256(path) != expected_hash:
            raise ValueError(f"Layout hash changed: {path}")
        return torch.from_numpy(rasterize_glp(path)).float()[None]
    raw = path.read_bytes()
    if expected_hash and hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"Layout hash changed: {path}")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode {path}")
    tensor = torch.from_numpy(np.ascontiguousarray(image[..., 0])).float()[None] / 255
    return (tensor > 0.5).float() if binary else tensor


def model_input(image, config):
    data = config["data"]
    source, size = tuple(data["source_size"]), tuple(data["input_size"])
    # The archive grid is brought to the documented 1024 working grid first.
    tensor = image[None]
    method = "area" if all(a >= b for a, b in zip(image.shape[-2:], source)) else "nearest"
    tensor = resize(tensor, source, method)
    return resize(tensor, size, "area")[0]


def native_layout(image):
    return resize(image[None], (2048, 2048), "nearest")[0]


def smoke_rows(root):
    rows = manifest_rows(root / "manifest.csv")
    if any(row["asset_kind"] != "smoke" or row["split"] != "smoke" for row in rows):
        raise ValueError("Smoke manifest contains a formal dataset record.")
    iccad = [row for row in rows if row["dataset"] == "ICCAD2013"]
    std = [row for row in rows if row["dataset"] == "StdMetal"]
    if len(iccad) < 4 or not std:
        raise ValueError("Smoke manifest needs four ICCAD2013 and one StdMetal specimens.")
    return {
        "train": [row | {"split": "smoke_train"} for row in iccad[:2]],
        "validation": [iccad[2] | {"split": "smoke_validation"}],
        "evaluation": [iccad[3] | {"split": "smoke_id"}, std[0] | {"split": "smoke_ood"}],
    }


def _load_difficulty_weights(directory, rows, train_sha, params):
    audit = json.loads((directory / WEIGHTS_AUDIT).read_text(encoding="utf-8"))
    raw = (directory / WEIGHTS_CSV).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (audit.get("train_manifest_sha256") != train_sha or audit.get("weights_sha256") != digest
            or audit.get("hyperparameters") != params or audit.get("train_count") != len(rows)):
        raise ValueError("Difficulty weights audit does not match the frozen training inputs.")
    table = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    weights = {}
    for row in table:
        sample_id = row["sample_id"]
        weight = float(row["sample_weight"])
        if row["split"] != "train" or not sample_id or sample_id in weights:
            raise ValueError(f"Invalid, duplicate or non-training ID in difficulty weights: {sample_id!r}")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid difficulty weight for {sample_id!r}.")
        weights[sample_id] = weight
    if weights.keys() != {row["sample_id"] for row in rows} or len(weights) != len(rows):
        raise ValueError("Difficulty weight IDs differ from the frozen train manifest.")
    if not math.isclose(math.fsum(weights.values()) / len(weights), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Difficulty weights must have training-pool mean 1.")
    return weights, digest


def _smoke_difficulty_weights(root, rows, params):
    import pandas as pd

    features = []
    for row in rows:
        image = load_layout(scoped_path(root, row["layout_path"]), row["expected_sha256"])
        mask = image[0].numpy().astype(np.uint8)
        features.append({
            "sample_id": row["sample_id"], "split": row["split"],
            "corner_density": count_corners(np.pad(mask, 1)) / mask.size,
            "pattern_density": float(mask.mean()),
        })
    weighted = pandas_weights(pd.DataFrame(features), params)
    weights = dict(zip(weighted["sample_id"], weighted["sample_weight"]))
    digest = hashlib.sha256(json.dumps(weights, sort_keys=True).encode("utf-8")).hexdigest()
    return weights, digest


class TrainLayouts(Dataset):
    def __init__(self, rows, root, config, *, smoke=False, use_difficulty_weights=False,
                 manifest_dir=None, train_manifest_sha256=None):
        if not rows:
            raise ValueError("Empty training or validation manifest.")
        self.rows, self.root, self.config, self.smoke = rows, root, config, smoke
        self.difficulty_weights = self.difficulty_weights_sha256 = None
        if use_difficulty_weights:
            split = "smoke_train" if smoke else "train"
            if any(row["split"] != split for row in rows):
                raise ValueError("Difficulty weights are only allowed on training layouts.")
            params = config.get("optico_plus", DEFAULT_OPTICO_PLUS)["difficulty_weights"]
            validate_hyperparameters(params)
            if smoke:
                weights, digest = _smoke_difficulty_weights(root, rows, params)
            else:
                weights, digest = _load_difficulty_weights(manifest_dir, rows, train_manifest_sha256, params)
            self.difficulty_weights, self.difficulty_weights_sha256 = weights, digest

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        target = load_layout(scoped_path(self.root, row["layout_path"]), row["expected_sha256"])
        incoming = model_input(target, self.config)
        if self.smoke:
            # Smoke GLP files contain no reference mask. Use a named deterministic fixture.
            reference = torch.nn.functional.max_pool2d(incoming[None], 3, stride=1, padding=1)[0]
        else:
            reference = model_input(load_layout(scoped_path(self.root, row["reference_mask_path"]),
                                                binary=False), self.config)
        layout = incoming, reference, native_layout(target).to(torch.uint8)
        if self.difficulty_weights is not None:
            return (*layout, self.difficulty_weights[row["sample_id"]])
        return layout


def training_datasets(config, paths, config_stem, *, smoke=False, use_difficulty_weights=False):
    manifest = None
    if smoke:
        root = paths["data_root"] / "smoke"
        rows = smoke_rows(root)
        train, validation = rows["train"], rows["validation"]
        signature = {"smoke_manifest": file_sha256(root / "manifest.csv")}
    else:
        root = paths["data_root"]
        manifest = paths["manifest_dir"] / config_stem
        signature = {
            f"{split}_manifest.csv": file_sha256(manifest / f"{split}_manifest.csv")
            for split in ("train", "validation")
        }
        audit = json.loads((manifest / "split_audit.json").read_text(encoding="utf-8"))
        rules = {"seed": config["seed"], "dataset": config["data"]["dataset"],
                 "train_fraction": config["data"]["train_fraction"],
                 "validation_fraction": config["data"]["validation_fraction_of_upstream_train"]}
        if (not audit["passed"] or (use_difficulty_weights and audit["passed"] is not True)
                or signature != audit["training_manifest_sha256"]
                or rules != audit["split_rules"]):
            raise ValueError("Training requires the audited, frozen Phase 1 manifests.")
        train, validation = (manifest_rows(manifest / name) for name in signature)
        for split, rows in (("train", train), ("validation", validation)):
            if any(row["split"] != split or row["asset_kind"] != "cloud" or
                   row["dataset"] != config["data"]["dataset"] or not row["expected_sha256"]
                   for row in rows):
                raise ValueError(f"Unexpected data or split in the {split} manifest.")
        if {row["sample_id"] for row in train} & {row["sample_id"] for row in validation}:
            raise ValueError("Training and validation contains shared IDs.")
    return (TrainLayouts(train, root, config, smoke=smoke, use_difficulty_weights=use_difficulty_weights,
                         manifest_dir=manifest, train_manifest_sha256=signature.get("train_manifest.csv")),
            TrainLayouts(validation, root, config, smoke=smoke), signature)
