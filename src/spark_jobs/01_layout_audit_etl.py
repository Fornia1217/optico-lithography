"""Audit local benchmark GLPs or a cloud feature CSV with real local PySpark."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_config import DEFAULT_CONFIG, load_config, resolve_paths
from src.spark_jobs.layout_features import (
    FEATURE_FIELDS, FEATURE_VERSION, SOURCE_FIELDS, inspect_layout,
)

FEATURE_TYPES = (
    StringType(), StringType(), IntegerType(), IntegerType(),
    DoubleType(), DoubleType(), DoubleType(), IntegerType(), StringType(),
)
FEATURE_SCHEMA = StructType([StructField(name, kind) for name, kind in zip(FEATURE_FIELDS, FEATURE_TYPES)])
SOURCE_SCHEMA = StructType([StructField(name, StringType()) for name in SOURCE_FIELDS])
CLOUD_SCHEMA = StructType(
    SOURCE_SCHEMA.fields + FEATURE_SCHEMA.fields + [StructField("feature_version", StringType())]
)


def local_features(frame, root):
    @F.udf(returnType=FEATURE_SCHEMA)
    def inspect(record):
        import cv2
        cv2.setNumThreads(1)
        return inspect_layout(root, record.asDict())

    return frame.withColumn("features", inspect(F.struct(*SOURCE_FIELDS))).select(
        "*", "features.*"
    ).drop("features").withColumn("feature_version", F.lit(FEATURE_VERSION))


def audit(frame, source):
    source_kind = "smoke" if source == "smoke" else "cloud"
    sha = r"^[0-9a-f]{64}$"
    bad = (
        F.col("error").isNotNull()
        | F.col("sample_id").isNull() | F.col("dataset").isNull() | F.col("split").isNull()
        | F.col("layout_path").isNull()
        | F.col("asset_kind").isNull() | (F.col("asset_kind") != source_kind)
        | F.col("feature_version").isNull() | (F.col("feature_version") != FEATURE_VERSION)
        | ~F.coalesce(F.col("sha256").rlike(sha), F.lit(False))
        | ~F.coalesce(F.col("geometry_sha256").rlike(sha), F.lit(False))
        | (F.col("expected_sha256").isNotNull() & (F.col("expected_sha256") != F.col("sha256")))
        | (F.col("height") <= 0) | (F.col("width") <= 0)
        | ~F.col("pattern_density").between(0.0, 1.0)
        | ~F.col("perimeter_ratio").between(0.0, 4.0) | ~F.col("corner_density").between(0.0, 4.0)
        | (F.col("connected_components") < 0)
    )
    checked = frame.withColumn("integrity_ok", ~F.coalesce(bad, F.lit(True))).cache()
    integrity = checked.agg(
        F.count("*").alias("rows"),
        F.count_if(~F.col("integrity_ok")).alias("invalid_rows"),
        F.countDistinct("sample_id").alias("unique_sample_ids"),
    ).first().asDict()
    partitions = checked.groupBy("dataset", "split").count().orderBy("dataset", "split").collect()
    duplicate_info = {}
    for field in ("sha256", "geometry_sha256"):
        groups = (checked.where(F.col("integrity_ok")).groupBy(field)
                  .agg(F.count("*").alias("rows"), F.countDistinct("dataset", "split").alias("partitions"))
                  .where(F.col("rows") > 1))
        duplicate_info[field] = groups.agg(
            F.count("*").alias("duplicate_groups"),
            F.coalesce(F.sum(F.col("rows") - 1), F.lit(0)).alias("duplicate_rows"),
            F.count_if(F.col("partitions") > 1).alias("cross_partition_groups"),
        ).first().asDict()
    integrity["duplicate_sample_ids"] = integrity["rows"] - integrity["unique_sample_ids"]
    report = {
        "source_mode": source,
        "feature_version": FEATURE_VERSION,
        "integrity": integrity,
        "partitions": [row.asDict() for row in partitions],
        "duplicates": duplicate_info,
    }
    if integrity["invalid_rows"]:
        report["invalid_examples"] = [row.asDict() for row in checked.where(~F.col("integrity_ok"))
                                      .select("sample_id", "layout_path", "error").limit(20).collect()]
    return checked, report


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".audit-", dir=path.parent) as stage:
        temporary = Path(stage) / path.name
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)


def write_catalog(frame, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".catalog-", dir=destination.parent) as stage:
        new, old = Path(stage) / "new", Path(stage) / "previous"
        frame.repartition("dataset", "split").write.partitionBy("dataset", "split").parquet(str(new))
        if destination.exists():
            destination.rename(old)
        try:
            new.rename(destination)
        except OSError:
            if old.exists():
                old.rename(destination)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cloud-features", type=Path, help="Cloud layout_features.csv or .parquet copied to this Mac.")
    args = parser.parse_args()
    paths = resolve_paths(load_config(args.config))
    smoke = paths["data_root"] / "smoke"
    artifacts = paths["artifacts_root"]
    manifest = args.cloud_features.resolve() if args.cloud_features else smoke / "manifest.csv"
    if not manifest.is_file():
        parser.error(f"Input manifest does not exist: {manifest}")

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (SparkSession.builder.master("local[*]").appName("OptiCoLayoutAudit")
             .config("spark.sql.shuffle.partitions", "10")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    try:
        schema = CLOUD_SCHEMA if args.cloud_features else SOURCE_SCHEMA
        if args.cloud_features and manifest.suffix.lower() == ".parquet":
            data = spark.read.parquet(str(manifest))
            frame = data.select(*(F.col(field.name).cast(field.dataType).alias(field.name)
                                  for field in schema))
        else:
            frame = spark.read.csv(str(manifest), header=True, schema=schema,
                                   mode="FAILFAST", enforceSchema=False)
        if not args.cloud_features:
            frame = local_features(frame.repartition(min(10, spark.sparkContext.defaultParallelism)), str(smoke))
        features, report = audit(frame, "cloud_features" if args.cloud_features else "smoke")
        report.update(spark_version=spark.version, spark_master=spark.sparkContext.master)
        summary = report["integrity"]
        report_path = artifacts / "audit" / "layout_audit.json"
        if not summary["rows"] or summary["invalid_rows"] or summary["duplicate_sample_ids"]:
            write_report(report_path.with_name("layout_audit_failed.json"), report)
            raise ValueError(f"Layout integrity audit failed: {summary}")
        destination = artifacts / "parquet" / "layout_catalog"
        artifacts.mkdir(parents=True, exist_ok=True)
        with (artifacts / ".layout_audit.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            write_catalog(features, destination)
            write_report(report_path, report)
        print(f"Spark {spark.version} ({spark.sparkContext.master}): {summary['rows']} rows")
        print(f"Parquet: {destination}\nAudit: {report_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
