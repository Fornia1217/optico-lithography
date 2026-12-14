"""Package an explicit allowlist of cloud results for a single run."""

import argparse
import json
from pathlib import Path
import os
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

import pandas as pd

from src.evaluation.evaluator import read_completed_metrics, write_metrics
from src.project_config import (
    ALL_EXPERIMENTS, AUTODL_DISK, BASE_EXPERIMENTS, DEFAULT_CONFIG, load_config, require_autodl_storage, resolve_paths,
)
from src.spark_jobs.difficulty_weights import WEIGHTS_AUDIT, WEIGHTS_CSV
from src.training.trainer import run_directory


def package(paths, config_stem, run_id, output, experiments=None, *, no_clobber=False):
    root = paths["artifacts_root"]
    evaluation = root / "evaluations" / config_stem / run_id
    run = run_directory(paths, config_stem, "E3", run_id, False).parent
    manifest = paths["manifest_dir"] / config_stem
    explicit_subset = experiments is not None
    if experiments is None:
        experiments = list(BASE_EXPERIMENTS[:-1])
        if (evaluation / "E4" / "evaluation_metadata.json").is_file():
            experiments.append("E4")
    if (not experiments or len(set(experiments)) != len(experiments)
            or not set(experiments) <= set(ALL_EXPERIMENTS)):
        raise ValueError("Select a nonempty list of distinct known experiments.")
    members = [manifest / name for name in (
        "layout_features.parquet", "split_audit.json", "train_manifest.csv", "validation_manifest.csv"
    )]
    if any((manifest / name).exists() for name in (WEIGHTS_CSV, WEIGHTS_AUDIT)):
        members.extend(manifest / name for name in (WEIGHTS_CSV, WEIGHTS_AUDIT))
    members.extend(run / name for name in (
        "cloud_run.log", "nvidia_smi_memory.csv", "nvidia_gpu_inventory.csv", "nvidia_smi_peak_mib.json",
    ))
    aggregate = [evaluation / f"per_sample_metrics.{ext}" for ext in ("parquet", "csv")]
    if not explicit_subset:
        members.extend(aggregate)
    for experiment in experiments:
        directory = evaluation / experiment
        members.extend(run / experiment / name for name in (
            "best.pt", "training.jsonl", "metadata.json", "train.log", "evaluate.log",
        ))
        members.extend(directory / name for name in (
            "per_sample_metrics.parquet", "per_sample_metrics.csv", "evaluation_metadata.json",
        ))
        metadata = json.loads((directory / "evaluation_metadata.json").read_text())
        figures = directory / "figures"
        members.extend(figures / row["file"] for row in metadata["representatives"][:30])
        op = figures / "op_phase.png"
        if op.is_file():
            members.append(op)
    for path in members:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Expected a result file inside the artifact root: {path}")
    if AUTODL_DISK.is_dir():
        require_autodl_storage(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".cloud-results-", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with TemporaryDirectory(prefix=".cloud-metrics-", dir=output.parent) as staging:
            with tarfile.open(temporary, "w:gz", compresslevel=4) as archive:
                for path in members:
                    archive.add(path, arcname=str(Path("optico_artifacts") / path.relative_to(root)), recursive=False)
                if explicit_subset:
                    selected = [read_completed_metrics(evaluation / experiment, experiment, config_stem, run_id)
                                for experiment in experiments]
                    write_metrics(pd.concat(selected, ignore_index=True), Path(staging))
                    for path in aggregate:
                        archive.add(Path(staging) / path.name,
                                    arcname=str(Path("optico_artifacts") / path.relative_to(root)), recursive=False)
            count = len(members) + (len(aggregate) if explicit_subset else 0)
            with tarfile.open(temporary, "r:gz") as archive:
                if len(archive.getmembers()) != count:
                    raise ValueError("Bundle verification failed.")
        if no_clobber:
            os.link(temporary, output)
        else:
            temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified {count} result files in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-id", default="default")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experiments", nargs="+", choices=ALL_EXPERIMENTS)
    parser.add_argument("--no-clobber", action="store_true", help="Require a new bundle filename.")
    args = parser.parse_args()
    package(resolve_paths(load_config(args.config)), args.config.stem, args.run_id,
            args.output.absolute(), args.experiments, no_clobber=args.no_clobber)


if __name__ == "__main__":
    main()
