"""Generate audited difficulty weights from the frozen training split."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.project_config import DEFAULT_CONFIG, DEFAULT_OPTICO_PLUS, load_config, resolve_paths
from src.spark_jobs.difficulty_weights import (
    CUTS, DENSITIES, FORMULA, OUTPUT_FIELDS, QUARTILES, RANKS, WEIGHTS_AUDIT, WEIGHTS_CSV,
    pandas_weights, validate_hyperparameters,
)
from src.spark_jobs.layout_features import file_sha256


IDENTITY = ("sample_id", "split", "dataset", "asset_kind", "sha256", "error")


def audited_training_manifest(directory, dataset):
    raw = (directory / "train_manifest.csv").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    audit = json.loads((directory / "split_audit.json").read_text(encoding="utf-8"))
    if audit.get("passed") is not True or audit.get("training_manifest_sha256", {}).get("train_manifest.csv") != digest:
        raise ValueError("Difficulty weights require a passing audit and matching train manifest SHA-256.")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))
    members = {}
    for row in rows:
        sample_id = row["sample_id"]
        if (not sample_id or sample_id in members or row["split"] != "train" or row["dataset"] != dataset
                or row["asset_kind"] != "cloud" or not row["expected_sha256"]):
            raise ValueError(f"Invalid, duplicate or non-training ID in train manifest: {sample_id!r}")
        members[sample_id] = row["expected_sha256"]
    if not members or len(members) != audit.get("counts", {}).get("train", len(members)):
        raise ValueError("Invalid audited train count.")
    return members, digest


def validate_membership(catalog, train, members, dataset):
    # Non-training partitions are legitimate catalog inputs. No audited training ID may appear in one.
    if (catalog["sample_id"].isna().any() or catalog["sample_id"].eq("").any()
            or catalog["sample_id"].duplicated().any()):
        raise ValueError("Invalid or duplicate sample ID in the feature catalog.")
    if set(train["sample_id"]) != members.keys():
        raise ValueError("Feature catalog training IDs differ from the audited training manifest.")
    invalid = (
        train["dataset"].fillna("").ne(dataset) | train["asset_kind"].fillna("").ne("cloud")
        | train["error"].fillna("").ne("") | train["sha256"].fillna("").ne(train["sample_id"].map(members))
    )
    if invalid.any():
        raise ValueError("Feature identity, layout hash or extraction status differs from the audited training manifest.")
    densities = train.loc[:, list(DENSITIES)].apply(pd.to_numeric, errors="raise")
    values = densities.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Training densities must be finite and nonnegative.")
    return densities


def pandas_backend(path, members, dataset, params):
    if path.suffix == ".parquet":
        catalog = pd.read_parquet(path, columns=["sample_id"])
        train = pd.read_parquet(path, columns=[*IDENTITY, *DENSITIES], filters=[("split", "==", "train")])
    else:
        catalog_rows = pd.read_csv(path, usecols=[*IDENTITY, *DENSITIES], dtype=str, keep_default_na=False)
        catalog = catalog_rows.loc[:, ["sample_id"]]
        train = catalog_rows.loc[catalog_rows["split"].eq("train")].copy()
    train[list(DENSITIES)] = validate_membership(catalog, train, members, dataset)
    return pandas_weights(train, params)


def spark_backend(path, members, dataset, params, spark):
    from pyspark.sql import Window, functions as F

    catalog = (spark.read.parquet(str(path)) if path.suffix == ".parquet"
               else spark.read.option("header", True).csv(str(path)))
    train = catalog.where(F.col("split") == "train").select(*IDENTITY, *DENSITIES)
    validate_membership(
        pd.DataFrame(catalog.select("sample_id").collect(), columns=["sample_id"]),
        pd.DataFrame(train.collect(), columns=[*IDENTITY, *DENSITIES]), members, dataset,
    )
    for density, rank in zip(DENSITIES, RANKS):
        train = train.withColumn(density, F.col(density).cast("double"))
        train = train.withColumn(rank, F.percent_rank().over(Window.orderBy(F.col(density).asc())))
    score = params["corner_weight"] * F.col("corner_rank") + params["pattern_weight"] * F.col("pattern_rank")
    raw = params["w_min"] + (params["w_max"] - params["w_min"]) * F.pow(score, params["gamma"])
    quartile = (F.when(score <= CUTS[0], QUARTILES[0]).when(score <= CUTS[1], QUARTILES[1])
                .when(score <= CUTS[2], QUARTILES[2]).otherwise(QUARTILES[3]))
    ranked = train.withColumn("_raw", raw)
    weight_mean = ranked.agg(F.avg("_raw").alias("_raw_mean"))
    result = (ranked.crossJoin(weight_mean).withColumn("difficulty_score", score)
              .withColumn("difficulty_quartile", quartile)
              .withColumn("sample_weight", F.col("_raw") / F.col("_raw_mean"))
              .select(*OUTPUT_FIELDS).orderBy("sample_id"))
    return pd.DataFrame(result.collect(), columns=OUTPUT_FIELDS)


def generate(directory, output, config, backend, *, spark=None):
    params = config.get("optico_plus", DEFAULT_OPTICO_PLUS)["difficulty_weights"]
    validate_hyperparameters(params)
    dataset = config["data"]["dataset"]
    members, train_sha = audited_training_manifest(directory, dataset)
    catalog = directory / "layout_features.parquet"
    if not catalog.is_file():
        catalog = directory / "layout_features.csv"
    if backend == "spark":
        weights = spark_backend(catalog, members, dataset, params, spark)
    elif backend == "pandas":
        weights = pandas_backend(catalog, members, dataset, params)
    else:
        raise ValueError(f"Unknown difficulty weights backend: {backend!r}")

    weight_mean = float(weights["sample_weight"].mean())
    if abs(weight_mean - 1) >= 1e-12 or not np.isfinite(weights["sample_weight"]).all():
        raise ValueError("Difficulty weights must be finite and have training-pool mean 1.")
    summary = {}
    for quartile in QUARTILES:
        group = weights.loc[weights["difficulty_quartile"].eq(quartile), "sample_weight"]
        summary[quartile] = {
            "count": len(group), "weight_mean": float(group.mean()) if len(group) else None,
            "weight_min": float(group.min()) if len(group) else None,
            "weight_max": float(group.max()) if len(group) else None,
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".difficulty_weights.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with TemporaryDirectory(prefix=".difficulty-", dir=output) as temporary:
            stage = Path(temporary)
            weights.to_csv(stage / WEIGHTS_CSV, index=False, float_format="%.17g")
            report = {
                "backend": backend, "formula": FORMULA, "hyperparameters": params, "train_count": len(weights),
                "train_manifest_sha256": train_sha, "weights_sha256": file_sha256(stage / WEIGHTS_CSV),
                "weight_mean": weight_mean, "weight_min": float(weights["sample_weight"].min()),
                "weight_max": float(weights["sample_weight"].max()), "quartile_summary": summary,
            }
            (stage / WEIGHTS_AUDIT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            (stage / WEIGHTS_CSV).replace(output / WEIGHTS_CSV)
            (stage / WEIGHTS_AUDIT).replace(output / WEIGHTS_AUDIT)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest-dir", type=Path, help="Frozen manifest directory or its parent.")
    parser.add_argument("--output-dir", type=Path, help="Write weights outside the input directory.")
    parser.add_argument("--backend", choices=("spark", "pandas"), default="spark")
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.manifest_dir if args.manifest_dir is not None else resolve_paths(config)["manifest_dir"]
    directory = (root if args.manifest_dir and (root / "train_manifest.csv").is_file()
                 else root / args.config.stem).resolve()
    output = args.output_dir.resolve() if args.output_dir else directory
    spark = None
    try:
        if args.backend == "spark":
            from pyspark.sql import SparkSession

            spark = SparkSession.builder.master("local[2]").appName("OptiCoTrainDifficulty").getOrCreate()
        report = generate(directory, output, config, args.backend, spark=spark)
    finally:
        if spark is not None:
            spark.stop()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
