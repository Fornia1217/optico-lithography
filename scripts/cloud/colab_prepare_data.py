"""Stage LithoBench on Colab SSD and reuse verified Drive manifests."""

import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from src.project_config import load_config, resolve_paths
from src.spark_jobs.layout_features import file_sha256


def copy_archive(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def prepare(config_path, workers, cache_archive):
    config = load_config(config_path)
    paths = resolve_paths(config, use_autodl=False)
    root = paths["data_root"]
    cache = Path(os.environ["OPTICO_COLAB_CACHE"])
    cloud_scripts = Path(__file__).resolve().parent
    find_payload = runpy.run_path(str(cloud_scripts / "01_prepare_data.py"))["find_payload"]
    archive = root / "lithodata.tar.gz"
    try:
        payload = find_payload(root)
    except ValueError:
        if not archive.is_file():
            if cache.is_file():
                print(f"Restoring archive from Drive cache: {cache}", flush=True)
                copy_archive(cache, archive)
            else:
                staging = root / ".download"
                staging.mkdir(parents=True, exist_ok=True)
                partial = staging / archive.name
                subprocess.run([
                    sys.executable, "-m", "gdown", "--continue",
                    "https://drive.google.com/uc?id=1MzYiRRxi8Eu2L6WHCfZ1DtRnjVNOl4vu",
                    "-O", str(partial),
                ], check=True)
                partial.replace(archive)
        subprocess.run([sys.executable, str(cloud_scripts / "extract_archive.py"), str(archive)],
                       check=True)
        payload = find_payload(root)
    print(f"Extracted layouts on Colab VM: {payload}", flush=True)
    digest_file = root / "lithodata.sha256"
    digest = digest_file.read_text().split()[0] if digest_file.is_file() else None
    if digest and cache_archive and archive.is_file() and not cache.is_file():
        copy_archive(archive, cache)
        print(f"Cached verified archive in Drive: {cache}", flush=True)

    directory = paths["manifest_dir"] / config_path.stem
    stamp_path = directory / "colab_data.json"
    audit_path = directory / "split_audit.json"
    parquet_path = directory / "layout_features.parquet"
    expected = {
        "archive_sha256": digest,
        "prepare_source_sha256": file_sha256(cloud_scripts / "01_prepare_data.py"),
        "geometry_source_sha256": file_sha256(PROJECT / "src/spark_jobs/layout_features.py"),
        "lithobench_commit": subprocess.check_output(
            ["git", "-C", str(paths["lithobench_root"]), "rev-parse", "HEAD"], text=True
        ).strip(),
        "split_rules": {"seed": config["seed"], "dataset": config["data"]["dataset"],
                        "train_fraction": config["data"]["train_fraction"],
                        "validation_fraction": config["data"]["validation_fraction_of_upstream_train"]},
    }
    if digest and stamp_path.is_file() and audit_path.is_file() and parquet_path.is_file():
        stamp = json.loads(stamp_path.read_text())
        if stamp == expected | {"audit_sha256": file_sha256(audit_path),
                                "parquet_sha256": file_sha256(parquet_path)}:
            audit = json.loads(audit_path.read_text())
            files = audit["training_manifest_sha256"] | {"layout_features.csv": audit["catalog_sha256"]}
            if (audit["passed"] and all((directory / name).is_file() and file_sha256(directory / name) == checksum
                            for name, checksum in files.items())):
                print(f"Using verified Drive manifests: {directory}", flush=True)
                return
    subprocess.run([
        sys.executable, str(cloud_scripts / "01_prepare_data.py"),
        "--config", str(config_path), "--workers", str(workers),
    ], check=True)
    temporary = stamp_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(expected | {"audit_sha256": file_sha256(audit_path),
                                                "parquet_sha256": file_sha256(parquet_path)},
                                    indent=2) + "\n")
    temporary.replace(stamp_path)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), int(sys.argv[2]), bool(int(sys.argv[3])))
