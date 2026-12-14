"""PySpark yield proxy, complexity bucketing, Pareto & badcase analytics."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from pyspark.sql import SparkSession, Window, functions as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_config import DEFAULT_CONFIG, load_config, resolve_paths

COMPLEXITY_DIMS = ("corner_density", "pattern_density", "connected_components")
BUCKET_LABELS = {1: "Q1_Low", 2: "Q2_Medium", 3: "Q3_High", 4: "Q4_Extreme"}
EXPERIMENTS_ORDER = ("E0", "E1", "E2", "E3", "E4")


def _write_table(frame, parquet_dir, csv_path):
    """Persist a Spark DataFrame to Parquet (directory) and single-file CSV."""
    parquet_dir.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".spark-pq-", dir=parquet_dir.parent) as stage:
        staged = Path(stage) / "out"
        frame.coalesce(1).write.mode("overwrite").parquet(str(staged))
        old = Path(stage) / "prev"
        if parquet_dir.exists():
            parquet_dir.rename(old)
        try:
            staged.rename(parquet_dir)
        except OSError:
            if old.exists():
                old.rename(parquet_dir)
            raise

    # Export clean single CSV via pandas collected from Spark (small aggregated/wide tables).
    pdf = frame.toPandas()
    with TemporaryDirectory(prefix=".spark-csv-", dir=csv_path.parent) as stage:
        tmp_csv = Path(stage) / csv_path.name
        pdf.to_csv(tmp_csv, index=False)
        tmp_csv.replace(csv_path)


def verify_cross_split_isolation(layout_df):
    """Verify zero file-hash or geometry-hash overlap between active train/val and holdout."""
    active_train = layout_df.where(F.col("split") == "train")
    active_val = layout_df.where(F.col("split") == "validation")
    holdout = layout_df.where(F.col("split").isin("test", "ood", "benchmark_test"))

    checks = {}
    for field in ("sha256", "geometry_sha256"):
        train_h = active_train.select(field).distinct()
        val_h = active_val.select(field).distinct()
        holdout_h = holdout.select(field).distinct()
        checks[field] = {
            "train_vs_holdout_overlap": train_h.intersect(holdout_h).count(),
            "val_vs_holdout_overlap": val_h.intersect(holdout_h).count(),
            "train_vs_val_overlap": train_h.intersect(val_h).count(),
        }
    passed = all(
        count == 0
        for field_checks in checks.values()
        for count in field_checks.values()
    )
    return {"passed": passed, "checks": checks}


def build_dataset_feature_summary(layout_df):
    """Aggregate geometric feature quantiles per dataset and split."""
    return (
        layout_df.groupBy("dataset", "split")
        .agg(
            F.count("*").alias("sample_count"),
            F.avg("pattern_density").alias("pattern_density_mean"),
            F.stddev("pattern_density").alias("pattern_density_std"),
            F.expr("percentile_approx(pattern_density, 0.25)").alias("pattern_density_p25"),
            F.expr("percentile_approx(pattern_density, 0.50)").alias("pattern_density_p50"),
            F.expr("percentile_approx(pattern_density, 0.75)").alias("pattern_density_p75"),
            F.expr("percentile_approx(pattern_density, 0.95)").alias("pattern_density_p95"),
            F.avg("perimeter_ratio").alias("perimeter_ratio_mean"),
            F.expr("percentile_approx(perimeter_ratio, 0.50)").alias("perimeter_ratio_p50"),
            F.expr("percentile_approx(perimeter_ratio, 0.95)").alias("perimeter_ratio_p95"),
            F.avg("corner_density").alias("corner_density_mean"),
            F.expr("percentile_approx(corner_density, 0.25)").alias("corner_density_p25"),
            F.expr("percentile_approx(corner_density, 0.50)").alias("corner_density_p50"),
            F.expr("percentile_approx(corner_density, 0.75)").alias("corner_density_p75"),
            F.expr("percentile_approx(corner_density, 0.95)").alias("corner_density_p95"),
            F.max("corner_density").alias("corner_density_max"),
            F.avg("connected_components").alias("connected_components_mean"),
            F.expr("percentile_approx(connected_components, 0.50)").alias("connected_components_p50"),
            F.expr("percentile_approx(connected_components, 0.95)").alias("connected_components_p95"),
            F.max("connected_components").alias("connected_components_max"),
        )
        .orderBy("dataset", "split")
    )


def build_model_dataset_summary(joined_df):
    """Aggregate core lithography metrics, EPE=0 yield proxy, postprocessing & latency."""
    base = (
        joined_df.groupBy("dataset", "experiment", "result_role")
        .agg(
            F.count("*").alias("sample_count"),
            F.avg("l2").alias("l2_mean"),
            F.expr("percentile_approx(l2, 0.50)").alias("l2_median"),
            F.expr("percentile_approx(l2, 0.95)").alias("l2_p95"),
            F.avg("pvb").alias("pvb_mean"),
            F.expr("percentile_approx(pvb, 0.50)").alias("pvb_median"),
            F.expr("percentile_approx(pvb, 0.95)").alias("pvb_p95"),
            F.avg("epe_in").alias("epe_in_mean"),
            F.avg("epe_out").alias("epe_out_mean"),
            F.avg("epe_total").alias("epe_mean"),
            F.expr("percentile_approx(epe_total, 0.50)").alias("epe_median"),
            F.expr("percentile_approx(epe_total, 0.95)").alias("epe_p95"),
            F.max("epe_total").alias("epe_max"),
            F.sum(F.when(F.col("epe_total") == 0, 1).otherwise(0)).alias("zero_epe_count"),
            F.avg(F.when(F.col("epe_total") == 0, 1.0).otherwise(0.0)).alias("zero_epe_yield_proxy"),
            F.avg("shot_count").alias("shot_mean"),
            F.expr("percentile_approx(shot_count, 0.50)").alias("shot_median"),
            F.expr("percentile_approx(shot_count, 0.95)").alias("shot_p95"),
            F.avg("pp_l2").alias("pp_l2_mean"),
            F.avg("pp_pvb").alias("pp_pvb_mean"),
            F.avg("pp_epe_total").alias("pp_epe_mean"),
            F.avg("pp_shot_count").alias("pp_shot_mean"),
            F.avg("delta_epe").alias("delta_epe_mean"),
            F.avg("delta_shot").alias("delta_shot_mean"),
            F.avg("inference_ms").alias("inference_ms_mean"),
            F.expr("percentile_approx(inference_ms, 0.50)").alias("inference_ms_median"),
            F.expr("percentile_approx(inference_ms, 0.95)").alias("inference_ms_p95"),
        )
    )

    e0_ref = base.where(F.col("experiment") == "E0").select(
        "dataset",
        F.col("l2_mean").alias("_e0_l2"),
        F.col("pvb_mean").alias("_e0_pvb"),
        F.col("epe_mean").alias("_e0_epe"),
        F.col("shot_mean").alias("_e0_shot"),
        F.col("zero_epe_yield_proxy").alias("_e0_yield"),
    )
    e2_ref = base.where(F.col("experiment") == "E2").select(
        "dataset",
        F.col("l2_mean").alias("_e2_l2"),
        F.col("pvb_mean").alias("_e2_pvb"),
        F.col("epe_mean").alias("_e2_epe"),
        F.col("shot_mean").alias("_e2_shot"),
    )

    enriched = (
        base.join(e0_ref, on="dataset", how="left")
        .join(e2_ref, on="dataset", how="left")
        .withColumn(
            "l2_vs_e0_pct",
            F.when(F.col("_e0_l2") > 0, (F.col("l2_mean") - F.col("_e0_l2")) / F.col("_e0_l2") * 100.0),
        )
        .withColumn(
            "epe_vs_e0_pct",
            F.when(F.col("_e0_epe") > 0, (F.col("epe_mean") - F.col("_e0_epe")) / F.col("_e0_epe") * 100.0),
        )
        .withColumn(
            "yield_gain_vs_e0_pp",
            (F.col("zero_epe_yield_proxy") - F.col("_e0_yield")) * 100.0,
        )
        .withColumn(
            "shot_vs_e2_pct",
            F.when(F.col("_e2_shot") > 0, (F.col("shot_mean") - F.col("_e2_shot")) / F.col("_e2_shot") * 100.0),
        )
        .withColumn(
            "l2_vs_e2_pct",
            F.when(F.col("_e2_l2") > 0, (F.col("l2_mean") - F.col("_e2_l2")) / F.col("_e2_l2") * 100.0),
        )
        .withColumn(
            "pvb_vs_e2_pct",
            F.when(F.col("_e2_pvb") > 0, (F.col("pvb_mean") - F.col("_e2_pvb")) / F.col("_e2_pvb") * 100.0),
        )
        .withColumn(
            "delta_shot_pct",
            F.when(F.col("shot_mean") > 0, F.col("delta_shot_mean") / F.col("shot_mean") * 100.0),
        )
        .drop("_e0_l2", "_e0_pvb", "_e0_epe", "_e0_shot", "_e0_yield", "_e2_l2", "_e2_pvb", "_e2_epe", "_e2_shot")
        .orderBy("dataset", "experiment")
    )
    return enriched


def build_complexity_buckets(joined_df, dimensions=COMPLEXITY_DIMS):
    """Bucket unique evaluated samples into NTILE(4) complexity quartiles per dataset."""
    unique_samples = (
        joined_df.select(
            "sample_id", "dataset",
            "corner_density", "pattern_density", "perimeter_ratio", "connected_components",
        )
        .distinct()
    )

    label_expr = (
        F.when(F.col("bucket_rank") == 1, F.lit(BUCKET_LABELS[1]))
        .when(F.col("bucket_rank") == 2, F.lit(BUCKET_LABELS[2]))
        .when(F.col("bucket_rank") == 3, F.lit(BUCKET_LABELS[3]))
        .otherwise(F.lit(BUCKET_LABELS[4]))
    )

    frames = []
    for dim in dimensions:
        window = Window.partitionBy("dataset").orderBy(F.col(dim).asc(), F.col("sample_id").asc())
        bucketed = (
            unique_samples.withColumn("bucket_rank", F.ntile(4).over(window))
            .withColumn("bucket_label", label_expr)
            .select("sample_id", "dataset", "bucket_rank", "bucket_label", F.col(dim).alias("_feature_val"))
        )
        agg = (
            joined_df.join(bucketed, on=["sample_id", "dataset"], how="inner")
            .groupBy("dataset", "bucket_rank", "bucket_label", "experiment")
            .agg(
                F.count("*").alias("sample_count"),
                F.min("_feature_val").alias("feature_min"),
                F.max("_feature_val").alias("feature_max"),
                F.avg("_feature_val").alias("feature_mean"),
                F.avg("l2").alias("l2_mean"),
                F.avg("pvb").alias("pvb_mean"),
                F.avg("epe_total").alias("epe_mean"),
                F.expr("percentile_approx(epe_total, 0.50)").alias("epe_median"),
                F.expr("percentile_approx(epe_total, 0.95)").alias("epe_p95"),
                F.avg(F.when(F.col("epe_total") == 0, 1.0).otherwise(0.0)).alias("zero_epe_yield_proxy"),
                F.avg(F.when(F.col("epe_total") > 0, 1.0).otherwise(0.0)).alias("epe_violation_rate"),
                F.avg("shot_count").alias("shot_mean"),
            )
            .withColumn("complexity_dim", F.lit(dim))
            .select(
                "complexity_dim", "dataset", "bucket_rank", "bucket_label", "experiment",
                "sample_count", "feature_min", "feature_max", "feature_mean",
                "l2_mean", "pvb_mean", "epe_mean", "epe_median", "epe_p95",
                "zero_epe_yield_proxy", "epe_violation_rate", "shot_mean",
            )
        )
        frames.append(agg)

    result = frames[0]
    for extra in frames[1:]:
        result = result.unionByName(extra)
    return result.orderBy("complexity_dim", "dataset", "bucket_rank", "experiment")


def build_pareto_tradeoff(summary_df):
    """Quantify EPE/L2 vs Shot Count Pareto frontier and e-beam write-time savings proxy."""
    raw = summary_df.select(
        "dataset", "experiment", "result_role",
        F.lit("raw").alias("variant"),
        F.col("l2_mean").alias("l2_mean"),
        F.col("pvb_mean").alias("pvb_mean"),
        F.col("epe_mean").alias("epe_mean"),
        F.col("shot_mean").alias("shot_mean"),
        "zero_epe_yield_proxy",
    )
    post = summary_df.select(
        "dataset", "experiment", "result_role",
        F.lit("postprocessed_3x3").alias("variant"),
        F.col("pp_l2_mean").alias("l2_mean"),
        F.col("pp_pvb_mean").alias("pvb_mean"),
        F.col("pp_epe_mean").alias("epe_mean"),
        F.col("pp_shot_mean").alias("shot_mean"),
        "zero_epe_yield_proxy",
    )
    combined = raw.unionByName(post)

    e1_ref = raw.where(F.col("experiment") == "E1").select(
        "dataset", F.col("shot_mean").alias("_e1_shot"),
    )
    e2_ref = raw.where(F.col("experiment") == "E2").select(
        "dataset", F.col("shot_mean").alias("_e2_shot"), F.col("epe_mean").alias("_e2_epe"),
    )

    # Identify non-dominated Pareto frontier on raw models in (epe_mean, shot_mean) space.
    raw_a = raw.alias("a")
    raw_b = raw.alias("b")
    dominated = (
        raw_a.join(
            raw_b,
            (F.col("a.dataset") == F.col("b.dataset"))
            & (F.col("b.epe_mean") <= F.col("a.epe_mean"))
            & (F.col("b.shot_mean") <= F.col("a.shot_mean"))
            & ((F.col("b.epe_mean") < F.col("a.epe_mean")) | (F.col("b.shot_mean") < F.col("a.shot_mean"))),
            how="inner",
        )
        .select(F.col("a.dataset").alias("dataset"), F.col("a.experiment").alias("experiment"))
        .distinct()
        .withColumn("_is_dominated", F.lit(True))
    )

    return (
        combined.join(e1_ref, on="dataset", how="left")
        .join(e2_ref, on="dataset", how="left")
        .join(dominated, on=["dataset", "experiment"], how="left")
        .withColumn(
            "ebeam_time_saving_vs_e2_pct",
            F.when(F.col("_e2_shot") > 0, (F.col("_e2_shot") - F.col("shot_mean")) / F.col("_e2_shot") * 100.0),
        )
        .withColumn(
            "ebeam_time_saving_vs_e1_pct",
            F.when(F.col("_e1_shot") > 0, (F.col("_e1_shot") - F.col("shot_mean")) / F.col("_e1_shot") * 100.0),
        )
        .withColumn("epe_delta_vs_e2", F.col("epe_mean") - F.col("_e2_epe"))
        .withColumn(
            "is_raw_epe_shot_pareto",
            F.when(F.col("variant") == "raw", ~F.coalesce(F.col("_is_dominated"), F.lit(False)))
            .otherwise(F.lit(False)),
        )
        .drop("_e1_shot", "_e2_shot", "_e2_epe", "_is_dominated")
        .orderBy("dataset", "variant", "experiment")
    )


def build_id_ood_generalization(summary_df):
    """Compare in-distribution (MetalSet) vs out-of-distribution (StdMetal) per experiment."""
    id_df = summary_df.where(F.col("dataset") == "MetalSet").select(
        "experiment", "result_role",
        F.col("l2_mean").alias("id_l2_mean"),
        F.col("pvb_mean").alias("id_pvb_mean"),
        F.col("epe_mean").alias("id_epe_mean"),
        F.col("zero_epe_yield_proxy").alias("id_yield_proxy"),
        F.col("shot_mean").alias("id_shot_mean"),
    )
    ood_df = summary_df.where(F.col("dataset") == "StdMetal").select(
        "experiment",
        F.col("l2_mean").alias("ood_l2_mean"),
        F.col("pvb_mean").alias("ood_pvb_mean"),
        F.col("epe_mean").alias("ood_epe_mean"),
        F.col("zero_epe_yield_proxy").alias("ood_yield_proxy"),
        F.col("shot_mean").alias("ood_shot_mean"),
    )
    return (
        id_df.join(ood_df, on="experiment", how="inner")
        .withColumn("l2_ood_shift_pct", (F.col("ood_l2_mean") - F.col("id_l2_mean")) / F.col("id_l2_mean") * 100.0)
        .withColumn("pvb_ood_shift_pct", (F.col("ood_pvb_mean") - F.col("id_pvb_mean")) / F.col("id_pvb_mean") * 100.0)
        .withColumn("epe_ood_shift", F.col("ood_epe_mean") - F.col("id_epe_mean"))
        .withColumn("yield_proxy_ood_shift_pp", (F.col("ood_yield_proxy") - F.col("id_yield_proxy")) * 100.0)
        .withColumn("shot_ood_shift_pct", (F.col("ood_shot_mean") - F.col("id_shot_mean")) / F.col("id_shot_mean") * 100.0)
        .orderBy("experiment")
    )


def build_sample_comparison_wide(joined_df, experiments=None):
    """Pivot per-sample metrics across experiments and attach geometric complexity buckets."""
    if experiments is None:
        present = {row["experiment"] for row in joined_df.select("experiment").distinct().collect()}
        experiments = [exp for exp in EXPERIMENTS_ORDER if exp in present]

    unique_meta = (
        joined_df.select(
            "sample_id", "dataset", "split",
            "pattern_density", "perimeter_ratio", "corner_density", "connected_components",
        )
        .distinct()
    )
    corner_win = Window.partitionBy("dataset").orderBy(F.col("corner_density").asc(), F.col("sample_id").asc())
    unique_meta = unique_meta.withColumn("corner_quartile", F.ntile(4).over(corner_win)).withColumn(
        "corner_bucket",
        F.when(F.col("corner_quartile") == 1, F.lit(BUCKET_LABELS[1]))
        .when(F.col("corner_quartile") == 2, F.lit(BUCKET_LABELS[2]))
        .when(F.col("corner_quartile") == 3, F.lit(BUCKET_LABELS[3]))
        .otherwise(F.lit(BUCKET_LABELS[4])),
    )

    agg_exprs = []
    for exp in experiments:
        prefix = exp.lower()
        cond = F.col("experiment") == exp
        agg_exprs.extend([
            F.max(F.when(cond, F.col("l2"))).alias(f"{prefix}_l2"),
            F.max(F.when(cond, F.col("pvb"))).alias(f"{prefix}_pvb"),
            F.max(F.when(cond, F.col("epe_total"))).alias(f"{prefix}_epe"),
            F.max(F.when(cond, F.col("epe_in"))).alias(f"{prefix}_epe_in"),
            F.max(F.when(cond, F.col("epe_out"))).alias(f"{prefix}_epe_out"),
            F.max(F.when(cond, F.col("shot_count"))).alias(f"{prefix}_shot"),
            F.max(F.when(cond, F.col("inference_ms"))).alias(f"{prefix}_ms"),
        ])

    pivoted = joined_df.groupBy("sample_id", "dataset").agg(*agg_exprs)
    wide = unique_meta.join(pivoted, on=["sample_id", "dataset"], how="inner")

    if "E0" in experiments and "E3" in experiments:
        wide = wide.withColumn("epe_repair_e0_to_e3", F.col("e0_epe") - F.col("e3_epe")).withColumn(
            "l2_reduction_e0_to_e3", F.col("e0_l2") - F.col("e3_l2")
        )
    if "E2" in experiments and "E3" in experiments:
        wide = wide.withColumn("shot_reduction_e2_to_e3", F.col("e2_shot") - F.col("e3_shot")).withColumn(
            "shot_reduction_e2_to_e3_pct",
            F.when(F.col("e2_shot") > 0, (F.col("e2_shot") - F.col("e3_shot")) / F.col("e2_shot") * 100.0),
        )
    return wide.orderBy("dataset", "sample_id")


def mine_badcases_and_repairs(wide_df):
    """Mine Top-10 OOD repair wins, Top-5 OOD hardest residual badcases, and shot wins."""
    outputs = {}
    cols = set(wide_df.columns)
    if {"e0_epe", "e3_epe", "e0_l2", "e3_l2"}.issubset(cols):
        outputs["ood_top_repairs"] = (
            wide_df.where((F.col("dataset") == "StdMetal") & (F.col("e0_epe") > 0) & (F.col("e3_epe") < F.col("e0_epe")))
            .orderBy(
                F.when(F.col("e3_epe") == 0, 1).otherwise(0).desc(),
                F.col("epe_repair_e0_to_e3").desc(),
                F.col("l2_reduction_e0_to_e3").desc(),
                F.col("sample_id").asc(),
            )
            .limit(15)
        )
        outputs["ood_top_badcases"] = (
            wide_df.where((F.col("dataset") == "StdMetal") & (F.col("e3_epe") > 0))
            .orderBy(F.col("e3_epe").desc(), F.col("e3_l2").desc(), F.col("sample_id").asc())
            .limit(10)
        )
        outputs["id_top_repairs"] = (
            wide_df.where((F.col("dataset") == "MetalSet") & (F.col("e0_epe") > 0) & (F.col("e3_epe") < F.col("e0_epe")))
            .orderBy(
                F.when(F.col("e3_epe") == 0, 1).otherwise(0).desc(),
                F.col("epe_repair_e0_to_e3").desc(),
                F.col("l2_reduction_e0_to_e3").desc(),
                F.col("sample_id").asc(),
            )
            .limit(15)
        )
        outputs["id_top_badcases"] = (
            wide_df.where((F.col("dataset") == "MetalSet") & (F.col("e3_epe") > 0))
            .orderBy(F.col("e3_epe").desc(), F.col("e3_l2").desc(), F.col("sample_id").asc())
            .limit(10)
        )
    if {"e2_shot", "e3_shot", "e2_epe", "e3_epe"}.issubset(cols):
        outputs["shot_reduction_wins"] = (
            wide_df.where(F.col("e3_epe") <= F.col("e2_epe"))
            .orderBy(F.col("shot_reduction_e2_to_e3").desc(), F.col("sample_id").asc())
            .limit(15)
        )
    return outputs


def index_figures(eval_dir, artifacts_root):
    """Scan saved representative figures and map them back to sample_id and experiment."""
    pattern = re.compile(r"^\d+_(id|ood|benchmark_test)_(.+)\.png$")
    records = []
    if not eval_dir.is_dir():
        return records
    for exp_dir in sorted(eval_dir.iterdir()):
        if not exp_dir.is_dir() or not exp_dir.name.startswith("E"):
            continue
        fig_dir = exp_dir / "figures"
        if not fig_dir.is_dir():
            continue
        for png in sorted(fig_dir.glob("*.png")):
            rel = png.relative_to(artifacts_root).as_posix()
            if png.name == "op_phase.png":
                records.append({
                    "experiment": exp_dir.name,
                    "kind": "op_phase",
                    "sample_id": None,
                    "dataset": None,
                    "filename": png.name,
                    "relative_path": rel,
                })
                continue
            match = pattern.match(png.name)
            if not match:
                continue
            tag, stem = match.groups()
            dataset = "MetalSet" if tag == "id" else "StdMetal" if tag == "ood" else "ICCAD2013"
            records.append({
                "experiment": exp_dir.name,
                "kind": "sample_panel",
                "sample_id": f"{dataset}/{stem}",
                "dataset": dataset,
                "filename": png.name,
                "relative_path": rel,
            })
    return records


def collect_training_history(run_dir):
    """Collect epoch-level training logs and metadata across experiments."""
    rows = []
    meta_summary = {}
    if not run_dir.is_dir():
        return rows, meta_summary
    for exp_dir in sorted(run_dir.iterdir()):
        if not exp_dir.is_dir() or not exp_dir.name.startswith("E"):
            continue
        exp = exp_dir.name
        meta_path = exp_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_summary[exp] = {
                "role": meta.get("role"),
                "trainable_parameters": meta.get("trainable_parameters"),
                "train_samples": meta.get("train_samples"),
                "validation_samples": meta.get("validation_samples"),
                "stage_epochs": meta.get("stage_epochs"),
                "stage2_lambda_tv": meta.get("stage2_lambda_tv"),
                "amp": meta.get("amp"),
                "dataloader": meta.get("dataloader"),
                "lithobench_commit": meta.get("lithobench_commit"),
            }
        log_path = exp_dir / "training.jsonl"
        if not log_path.is_file():
            continue
        global_epoch = 0
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            global_epoch += 1
            rows.append({
                "experiment": exp,
                "global_epoch": global_epoch,
                "stage": rec["stage"],
                "epoch": rec["epoch"],
                "lr": rec["lr"],
                "train_loss": rec["train"]["loss"],
                "train_mse": rec["train"]["mse"],
                "train_tv": rec["train"]["tv"],
                "train_samples": rec["train"]["samples"],
                "train_updates": rec["train"]["updates"],
                "val_loss": rec["validation"]["loss"],
                "val_mse": rec["validation"]["mse"],
                "val_tv": rec["validation"]["tv"],
                "val_samples": rec["validation"]["samples"],
                "train_wall_s": rec["train_wall_s"],
                "validation_wall_s": rec["validation_wall_s"],
                "cuda_peak_allocated_mib": rec["cuda_peak_allocated_bytes"] / (1024 * 1024),
                "device_name": rec.get("device_name"),
            })
    return rows, meta_summary


def run_analytics_pipeline(spark, layout_df, metrics_df):
    """Execute the full Spark analytics DAG and return all output DataFrames + audit dict."""
    leakage_audit = verify_cross_split_isolation(layout_df)
    feature_summary = build_dataset_feature_summary(layout_df)

    layout_slim = layout_df.select(
        "sample_id",
        "sha256",
        "geometry_sha256",
        "pattern_density",
        "perimeter_ratio",
        "corner_density",
        "connected_components",
    )
    joined = metrics_df.join(layout_slim, on="sample_id", how="inner").cache()
    metrics_rows = metrics_df.count()
    joined_rows = joined.count()
    if joined_rows != metrics_rows:
        raise ValueError(f"Join mismatch: metrics has {metrics_rows} rows, joined has {joined_rows} rows.")

    model_summary = build_model_dataset_summary(joined)
    complexity_buckets = build_complexity_buckets(joined)
    pareto_tradeoff = build_pareto_tradeoff(model_summary)
    id_ood_gen = build_id_ood_generalization(model_summary)
    sample_wide = build_sample_comparison_wide(joined)
    mined = mine_badcases_and_repairs(sample_wide)

    tables = {
        "dataset_feature_summary": feature_summary,
        "model_dataset_summary": model_summary,
        "complexity_buckets": complexity_buckets,
        "pareto_tradeoff": pareto_tradeoff,
        "id_ood_generalization": id_ood_gen,
        "sample_comparison_wide": sample_wide,
        **mined,
    }
    stats = {
        "layout_catalog_rows": layout_df.count(),
        "metrics_rows": metrics_rows,
        "joined_rows": joined_rows,
        "leakage_audit": leakage_audit,
    }
    return tables, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/metal_256_subset.yaml"))
    parser.add_argument("--run-id", default="autodl_subset")
    parser.add_argument("--artifacts-root", type=Path, help="Override artifacts root directory.")
    parser.add_argument("--output-dir", type=Path, help="Override analytics output directory.")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = resolve_paths(config)
    artifacts = args.artifacts_root.resolve() if args.artifacts_root else paths["artifacts_root"]
    config_stem = args.config.stem

    catalog_dir = artifacts / "parquet" / "layout_catalog"
    eval_dir = artifacts / "evaluations" / config_stem / args.run_id
    metrics_parquet = eval_dir / "per_sample_metrics.parquet"
    run_dir = artifacts / "runs" / "formal" / config_stem / args.run_id
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else artifacts / "analytics" / config_stem / args.run_id
    )

    if not catalog_dir.is_dir():
        raise FileNotFoundError(
            f"Missing Spark layout_catalog Parquet at {catalog_dir}. "
            "Run src/spark_jobs/01_layout_audit_etl.py first."
        )
    if not metrics_parquet.is_file():
        raise FileNotFoundError(f"Missing per_sample_metrics.parquet at {metrics_parquet}")

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[*]")
        .appName("OptiCoYieldAndShotAnalytics")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        layout_df = spark.read.parquet(str(catalog_dir))
        metrics_df = spark.read.parquet(str(metrics_parquet))
        tables, stats = run_analytics_pipeline(spark, layout_df, metrics_df)

        output_dir.mkdir(parents=True, exist_ok=True)
        exported_files = {}
        for name, frame in tables.items():
            pq_path = output_dir / "parquet" / name
            csv_path = output_dir / f"{name}.csv"
            _write_table(frame, pq_path, csv_path)
            exported_files[name] = {
                "parquet": pq_path.relative_to(artifacts).as_posix() if pq_path.is_relative_to(artifacts) else str(pq_path),
                "csv": csv_path.relative_to(artifacts).as_posix() if csv_path.is_relative_to(artifacts) else str(csv_path),
                "rows": frame.count(),
            }

        # Export figures index and training history for dashboard & deliverables.
        import pandas as pd

        fig_records = index_figures(eval_dir, artifacts)
        pd.DataFrame(fig_records).to_csv(output_dir / "figures_index.csv", index=False)

        train_rows, meta_summary = collect_training_history(run_dir)
        pd.DataFrame(train_rows).to_csv(output_dir / "training_history.csv", index=False)

        peak_path = run_dir / "nvidia_smi_peak_mib.json"
        peak_mib = json.loads(peak_path.read_text(encoding="utf-8")) if peak_path.is_file() else {}
        split_audit_path = artifacts / "manifests" / config_stem / "split_audit.json"
        split_audit = json.loads(split_audit_path.read_text(encoding="utf-8")) if split_audit_path.is_file() else {}

        summary_payload = {
            "spark_version": spark.version,
            "spark_master": spark.sparkContext.master,
            "config_stem": config_stem,
            "run_id": args.run_id,
            "inputs": {
                "layout_catalog": catalog_dir.relative_to(artifacts).as_posix() if catalog_dir.is_relative_to(artifacts) else str(catalog_dir),
                "per_sample_metrics": metrics_parquet.relative_to(artifacts).as_posix() if metrics_parquet.is_relative_to(artifacts) else str(metrics_parquet),
            },
            "stats": stats,
            "split_audit_counts": split_audit.get("counts"),
            "nvidia_smi_peak_mib": peak_mib,
            "experiments_metadata": meta_summary,
            "figures_indexed": len(fig_records),
            "yield_proxy_definition": "zero_epe_yield_proxy = fraction of samples with epe_total == 0 (simulation proxy, not fab wafer yield)",
            "ebeam_time_saving_definition": "linear proxy proportional to 256x256 native adaptive-boxes Shot Count reduction",
            "tables": exported_files,
        }
        (output_dir / "analytics_summary.json").write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"Spark {spark.version} ({spark.sparkContext.master}) analytics complete: "
            f"{stats['layout_catalog_rows']} layouts, {stats['joined_rows']} joined evaluations -> {output_dir}"
        )
        print(f"Cross-split leakage check passed: {stats['leakage_audit']['passed']}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
