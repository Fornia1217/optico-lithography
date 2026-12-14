"""Audit extracted LithoBench assets and prepare deterministic data manifests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from functools import partial
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import cv2
import pyarrow as pa
from pyarrow import csv as arrow_csv, parquet as pq
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_config import (
    AUTODL_DISK, DEFAULT_CONFIG, load_config, require_autodl_storage, resolve_paths,
)
from src.spark_jobs.layout_features import (
    FEATURE_FIELDS, FEATURE_VERSION, SOURCE_FIELDS, file_sha256, inspect_layout,
)


def find_payload(root):
    prefixes = (root, root / "payload")
    candidates = [prefix / suffix for prefix in prefixes
                  for suffix in ("", "work", "lithodata", "lithodata/work")]
    matches = [path for path in candidates if (path / "MetalSet").is_dir()]
    if len(matches) != 1:
        raise ValueError(f"Expected one extracted MetalSet under {root}, found {matches}")
    return matches[0]


def split_members(ids, upstream_train_fraction, val_fraction, train_fraction, seed):
    ids = sorted(ids)
    boundary = round(len(ids) * upstream_train_fraction)
    pool, test = ids[:boundary], ids[boundary:]
    random.Random(seed).shuffle(pool)
    validation_size = max(1, round(len(pool) * val_fraction))
    validation, train = pool[:validation_size], pool[validation_size:]
    if not train or not test:
        raise ValueError("Expected nonempty train, validation and upstream test splits.")
    selected_size = max(1, round(len(train) * train_fraction))
    selected = set(train[:selected_size])
    return {key: "validation" for key in validation} | {
        key: "train" if key in selected else "train_unused" for key in train
    } | {key: "test" for key in test}


def packaged_layouts(root, payload, dataset, config):
    folder = payload / dataset
    files = {}
    for key, suffix in (("glp", ".glp"), ("target", ".png"), ("pixelILT", ".png")):
        paths = sorted((folder / key).glob(f"*{suffix}"))
        files[key] = {path.stem: path.relative_to(root).as_posix() for path in paths}
    union = set().union(*(set(group) for group in files.values()))
    ids = set.intersection(*(set(group) for group in files.values())) if union else set()
    if not ids:
        raise ValueError(f"{dataset} contains no matched glp/target/pixelILT triples.")
    if ids != union:
        missing = {key: len(union - set(group)) for key, group in files.items()}
        print(
            f"[DataAudit] {dataset}: using intersection of {len(ids)} matched triples "
            f"(dropped {len(union - ids)} unpaired; missing={missing}).",
            file=sys.stderr,
        )
    splits = split_members(
        ids, 0.9, config["data"]["validation_fraction_of_upstream_train"],
        config["data"]["train_fraction"], config["seed"],
    )
    for name in sorted(ids):
        yield {
            "sample_id": f"{dataset}/{name}", "dataset": dataset,
            "split": splits[name], "asset_kind": "cloud", "layout_path": files["target"][name],
            "glp_path": files["glp"][name], "reference_mask_path": files["pixelILT"][name],
        }


def benchmark_layouts(repo):
    for dataset, split in (("ICCAD2013", "benchmark_test"), ("StdMetal", "ood"), ("StdContact", "ood")):
        paths = sorted((repo / "benchmark" / dataset).glob("*.glp"))
        if not paths:
            raise FileNotFoundError(f"Missing upstream {dataset} benchmark in {repo}")
        for path in paths:
            relative = path.relative_to(repo).as_posix()
            yield {
                "sample_id": f"{dataset}/{path.stem}", "dataset": dataset, "split": split,
                "asset_kind": "cloud", "layout_path": relative, "glp_path": relative,
            }


def worker(task):
    root, row = task
    return row | inspect_layout(root, row) | {"feature_version": FEATURE_VERSION}


def write_catalog(rows, output, config):
    fields = SOURCE_FIELDS + FEATURE_FIELDS + ("feature_version",)
    output.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    invalid = [row for row in rows if row["error"]]
    with TemporaryDirectory(prefix=".prepare-", dir=output) as stage:
        stage = Path(stage)
        if invalid:
            _write_csv(stage / "invalid.csv", fields, invalid)
            (stage / "invalid.csv").replace(output / "layout_features_invalid.csv")
            raise ValueError(f"Layout validation failed for {len(invalid)} rows.")
        if len(rows) != len({row["sample_id"] for row in rows}):
            raise ValueError("Catalog has duplicate sample IDs.")

        dataset = config["data"]["dataset"]
        holdout = set()
        for row in rows:
            if row["split"] in ("test", "ood", "benchmark_test"):
                holdout.update(_hashes(row))

        excluded = []
        validation = []
        for row in rows:
            if row["dataset"] == dataset and row["split"] == "validation":
                if holdout.intersection(_hashes(row)):
                    excluded.append(row["sample_id"])
                    row["split"] = "validation_excluded_duplicate"
                else:
                    validation.append(row)

        protected = holdout | {value for row in validation for value in _hashes(row)}
        train = []
        for row in rows:
            if row["dataset"] == dataset and row["split"] == "train":
                if protected.intersection(_hashes(row)):
                    excluded.append(row["sample_id"])
                    row["split"] = "train_excluded_duplicate"
                else:
                    train.append(row)

        if not train or not validation:
            raise ValueError("The audited train or validation split is empty after excluding duplicates.")
        catalog = stage / "layout_features.csv"
        _write_csv(catalog, fields, rows)
        train_manifest = stage / "train_manifest.csv"
        validation_manifest = stage / "validation_manifest.csv"
        for path, members in ((train_manifest, train), (validation_manifest, validation)):
            _write_csv(path, SOURCE_FIELDS, (row | {"expected_sha256": row["sha256"]} for row in members))

        integer = {"height", "width", "connected_components"}
        real = {"pattern_density", "perimeter_ratio", "corner_density"}
        types = {key: pa.int64() if key in integer else pa.float64() if key in real else pa.string()
                 for key in fields}
        table = arrow_csv.read_csv(catalog, convert_options=arrow_csv.ConvertOptions(column_types=types, strings_can_be_null=True))
        pq.write_table(table, stage / "layout_features.parquet", compression="snappy")
        counts = {"all": len(rows), "train": len(train), "validation": len(validation),
                  "excluded_cross_split": len(excluded)}
        (stage / "split_audit.json").write_text(json.dumps({
            "passed": True, "counts": counts, "excluded_sample_ids": excluded,
            "catalog_sha256": file_sha256(catalog),
            "split_rules": {"seed": config["seed"], "dataset": dataset,
                            "train_fraction": config["data"]["train_fraction"],
                            "validation_fraction": config["data"]["validation_fraction_of_upstream_train"]},
            "training_manifest_sha256": {path.name: file_sha256(path)
                                        for path in (train_manifest, validation_manifest)},
        }, indent=2) + "\n")
        for filename in ("layout_features.csv", "layout_features.parquet", "train_manifest.csv",
                         "validation_manifest.csv", "split_audit.json"):
            (stage / filename).replace(output / filename)
    return counts


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _hashes(row):
    return (("file", row["sha256"]), ("geometry", row["geometry_sha256"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = load_config(args.config)
    paths = resolve_paths(config)
    root, repo = paths["data_root"], paths["lithobench_root"]
    payload = find_payload(root)
    target_dataset = config["data"]["dataset"]
    datasets = [target_dataset] if (payload / target_dataset).is_dir() else []
    if not datasets:
        raise FileNotFoundError(f"Configured dataset {target_dataset} not found under {payload}")
    tasks = [(root, row) for name in datasets for row in packaged_layouts(root, payload, name, config)]
    tasks.extend((repo, row) for row in benchmark_layouts(repo))
    # Distinct directories retain manifests for both templates when each is run.
    output = paths["manifest_dir"] / args.config.stem
    if AUTODL_DISK.is_dir():
        require_autodl_storage(output)
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=partial(cv2.setNumThreads, 1)) as pool:
        results = list(tqdm(pool.map(worker, tasks, chunksize=16), total=len(tasks), desc="Extracting layouts"))
        counts = write_catalog(results, output, config)
    print(f"{counts} -> {output}")


if __name__ == "__main__":
    main()
