"""Shared layout feature definitions for Spark and cloud preprocessing."""

import hashlib
from pathlib import Path

import cv2
import numpy as np


SOURCE_FIELDS = (
    "sample_id", "dataset", "split", "asset_kind", "layout_path",
    "glp_path", "reference_mask_path", "expected_sha256",
)
FEATURE_FIELDS = (
    "sha256", "geometry_sha256", "height", "width", "pattern_density",
    "perimeter_ratio", "corner_density", "connected_components", "error",
)
FEATURE_VERSION = "binary-raster-v1"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rasterize_glp(path, size=2048):
    """Rasterize LithoBench RECT/PGON records on a centered benchmark grid."""
    contours = []
    saw_end = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        record = fields[0]
        if record == "RECT":
            x, y, w, h = map(int, fields[3:])
            if w <= 0 or h <= 0:
                raise ValueError("Invalid GLP rectangle dimensions")
            contours.append([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        elif record == "PGON":
            vertices = list(map(int, fields[3:]))
            if len(vertices) < 6 or len(vertices) % 2:
                raise ValueError("Invalid GLP polygon coordinates")
            contours.append(list(zip(vertices[::2], vertices[1::2])))
        elif record == "ENDMSG":
            saw_end = True
    if not contours or not saw_end:
        raise ValueError("GLP must contain geometry and an ENDMSG record")
    lo_x, lo_y = map(min, zip(*(point for contour in contours for point in contour)))
    hi_x, hi_y = map(max, zip(*(point for contour in contours for point in contour)))
    if hi_x - lo_x >= size or hi_y - lo_y >= size:
        raise ValueError(f"GLP geometry exceeds the {size}×{size} benchmark canvas")
    shift = np.array([(size - (hi_x - lo_x)) // 2 - lo_x,
                      (size - (hi_y - lo_y)) // 2 - lo_y], dtype=np.int64)
    mask = np.zeros((size, size), dtype=np.uint8)
    for contour in contours:
        cv2.fillPoly(mask, [(np.asarray(contour) + shift).astype(np.int32)], color=1)
    return mask


def _read_png(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"OpenCV could not decode {path.name}")
    if image.ndim == 3:
        image = image[..., 0]  # LithoBench uses the first channel for layout PNGs.
    return image


def count_corners(padded):
    """Count vertices in 2×2 windows of a zero-padded binary raster."""
    a, b, c, d = (padded[:-1, :-1], padded[:-1, 1:], padded[1:, :-1], padded[1:, 1:])
    population = a + b + c + d
    diagonal = ((a & d) | (b & c)) & (population == 2)
    corners = int(np.count_nonzero((population == 1) | (population == 3)))
    corners += 2 * int(np.count_nonzero(diagonal))
    return corners


def inspect_layout(root, row):
    """Validate declared assets and compute features from the layout raster."""
    root = Path(root).resolve()
    values = dict.fromkeys(FEATURE_FIELDS)
    try:
        local = {}
        for field in ("layout_path", "glp_path", "reference_mask_path"):
            if row.get(field):
                relative_path = Path(row[field])
                path = (root / relative_path).resolve()
                if relative_path.is_absolute() or not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f"Missing or out-of-root {field}: {relative_path}")
                local[field] = path
        layout = local["layout_path"]
        values["sha256"] = file_sha256(layout)
        if row.get("expected_sha256") and values["sha256"] != row["expected_sha256"]:
            raise ValueError("Layout SHA-256 differs from the manifest")
        if "reference_mask_path" in local:
            reference = _read_png(local["reference_mask_path"])
        if layout.suffix.lower() == ".glp":
            mask = rasterize_glp(layout)
        elif layout.suffix.lower() == ".png":
            source = _read_png(layout)
            if "reference_mask_path" in local and source.shape != reference.shape:
                raise ValueError("Target and reference mask dimensions differ")
            mask = (source > 127).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported layout format: {layout.suffix}")
        if "glp_path" in local and local["glp_path"] != layout:
            # Read the paired layout to detect truncated or malformed source records.
            glp_text = local["glp_path"].read_text(encoding="utf-8")
            if not any(line.lstrip().startswith(("RECT ", "PGON ")) for line in glp_text.splitlines()):
                raise ValueError("Paired GLP contains no geometry")
            if not any(line.strip() == "ENDMSG" for line in glp_text.splitlines()):
                raise ValueError("Paired GLP is missing ENDMSG")

        height, width = mask.shape
        area = int(mask.sum())
        padded = np.pad(mask, 1)
        perimeter = (np.count_nonzero(np.diff(padded, axis=0))
                     + np.count_nonzero(np.diff(padded, axis=1)))
        corners = count_corners(padded)
        components, _ = cv2.connectedComponents(mask, connectivity=8)
        digest = hashlib.sha256(f"{height}x{width}:".encode())
        digest.update(mask.tobytes())
        values.update(
            geometry_sha256=digest.hexdigest(),
            height=int(height), width=int(width), pattern_density=float(area / mask.size),
            perimeter_ratio=float(perimeter / area) if area else 0.0,
            corner_density=float(corners / mask.size), connected_components=int(components - 1),
        )
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        values["error"] = str(exc)
    return values
