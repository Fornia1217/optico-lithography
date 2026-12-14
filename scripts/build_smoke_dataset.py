"""Copy a fixed sample of public benchmark GLPs for engineering checks only."""

import argparse
import csv
from pathlib import Path
import random
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.project_config import DEFAULT_CONFIG, load_config, resolve_paths
from src.spark_jobs.layout_features import SOURCE_FIELDS, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    paths = resolve_paths(config)
    benchmark = paths["lithobench_root"] / "benchmark"
    rng = random.Random(config["seed"])
    root = paths["data_root"] / "smoke"
    rows = []
    for dataset in ("ICCAD2013", "StdMetal"):
        files = sorted((benchmark / dataset).glob("*.glp"))
        if len(files) < 10:
            raise FileNotFoundError(f"Expected at least 10 benchmark GLPs in {benchmark / dataset}")
        selected = files[:10] if dataset == "ICCAD2013" else sorted(rng.sample(files, 10))
        for source in selected:
            destination = root / dataset / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            relative_path = destination.relative_to(root).as_posix()
            rows.append({
                "sample_id": f"{dataset}/{source.stem}",
                "dataset": dataset,
                "split": "smoke",
                "asset_kind": "smoke",
                "layout_path": relative_path,
                "glp_path": relative_path,
                "expected_sha256": file_sha256(source),
            })
    temporary = root / ".manifest.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SOURCE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(root / "manifest.csv")
    print(f"Wrote {len(rows)} development-only GLPs and {root / 'manifest.csv'}")


if __name__ == "__main__":
    main()
