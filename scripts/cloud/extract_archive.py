"""Validate and publish an official tar.gz on the AutoDL data disk."""

import hashlib
import os
from pathlib import Path
import runpy
import sys
import tarfile
from tempfile import TemporaryDirectory


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(archive):
    root = archive.parent
    destination = root / "payload"
    if destination.exists():
        raise FileExistsError(f"Invalid or incomplete payload already exists: {destination}")
    digest = sha256(archive)
    expected = os.environ.get("LITHOBENCH_ARCHIVE_SHA256")
    if expected and digest != expected.lower():
        raise ValueError(f"LithoBench archive SHA-256 mismatch: {digest}")

    import gzip

    find_payload = runpy.run_path(str(Path(__file__).with_name("01_prepare_data.py")))["find_payload"]
    with TemporaryDirectory(prefix=".extract-", dir=root) as temporary:
        stage = Path(temporary)
        with gzip.open(archive, "rb") as compressed:
            with tarfile.open(fileobj=compressed, mode="r|") as tar:
                for member in tar:
                    candidate = (stage / member.name).resolve()
                    if not candidate.is_relative_to(stage) or not (member.isfile() or member.isdir()):
                        raise ValueError(f"Unexpected tar entry: {member.name}")
                    if hasattr(tarfile, "data_filter"):
                        tar.extract(member, stage, set_attrs=False, filter="data")
                    else:
                        tar.extract(member, stage, set_attrs=False)
                # Consume the gzip footer to verify its CRC and archive integrity.
                while compressed.read(1024 * 1024):
                    pass
        payload = find_payload(stage)
        metal = payload / "MetalSet"
        if any(not (metal / name).is_dir() for name in ("glp", "target", "pixelILT")):
            raise ValueError("The archive does not contain the official MetalSet asset directories.")
        # Move the extracted tree atomically within the data mount.
        installed = stage / ".verified"
        installed.mkdir()
        for path in stage.iterdir():
            if path != installed:
                path.rename(installed / path.name)
        installed.rename(destination)
    (root / "lithodata.sha256").write_text(f"{digest}  {archive.name}\n")
    print(f"Verified archive CRC and dataset directories. SHA-256 {digest}")


if __name__ == "__main__":
    extract(Path(sys.argv[1]).resolve())
