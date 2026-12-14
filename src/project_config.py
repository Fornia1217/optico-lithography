"""Resolve relocatable data and artifact paths for project entry points."""

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "metal_256_full.yaml"
AUTODL_DISK = Path("/root/autodl-tmp")

BASE_EXPERIMENTS = ("E0", "E1", "E2", "E3", "E4")
INNOVATION_EXPERIMENTS = ("E2_C", "E2_EdgeTV", "E2_C_EdgeTV")
ALL_EXPERIMENTS = BASE_EXPERIMENTS + INNOVATION_EXPERIMENTS
DIFFICULTY_EXPERIMENTS = ("E2_C", "E2_C_EdgeTV")
EDGE_TV_EXPERIMENTS = ("E2_EdgeTV", "E2_C_EdgeTV")
DEFAULT_OPTICO_PLUS = {
    "edge_tv": {
        "flat_weight": 1.10, "edge_weight": 0.30, "corner_weight": 0.10,
        "edge_radius": 2, "corner_radius": 3,
    },
    "difficulty_weights": {
        "corner_weight": 0.7, "pattern_weight": 0.3, "w_min": 0.75, "w_max": 1.75, "gamma": 1.5,
    },
}


def experiment_role(experiment, smoke):
    if smoke:
        return "engineering_smoke"
    if experiment in INNOVATION_EXPERIMENTS:
        return "project_innovation"
    return "external_baseline" if experiment == "E0" else "project_reproduction"


def load_config(path=DEFAULT_CONFIG):
    """Read a template and validate its effective training batch size."""
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    config["training"].setdefault("num_workers", 0)
    loader_settings(config["training"])
    return config


def loader_settings(training, **overrides):
    """Resolve runtime DataLoader settings without mutating the experiment template."""
    values = {key: training.get(key, 0) if overrides.get(key) is None else overrides[key]
              for key in ("micro_batch_size", "grad_accum_steps", "num_workers")}
    for key, minimum in (("micro_batch_size", 1), ("grad_accum_steps", 1), ("num_workers", 0)):
        if type(values[key]) is not int or values[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
    batch = training["batch_size"]
    if type(batch) is not int or batch < 1:
        raise ValueError("batch_size must be a positive integer.")
    if values["micro_batch_size"] * values["grad_accum_steps"] != batch:
        raise ValueError("batch_size must equal micro_batch_size * grad_accum_steps.")
    return values


def config_matches(recorded, current):
    """Accept older checkpoints when the added settings use their defaults."""
    normalized = recorded | {"training": {"num_workers": 0} | recorded["training"]}
    if "optico_plus" not in normalized and current.get("optico_plus") == DEFAULT_OPTICO_PLUS:
        normalized["optico_plus"] = DEFAULT_OPTICO_PLUS
    return normalized == current


def colab_batch_profile(total_bytes):
    gib = 1024 ** 3
    micro_batch_size = 8 if total_bytes >= 36 * gib else 4 if total_bytes >= 20 * gib else 2
    return micro_batch_size, 8 // micro_batch_size, 4


def project_path(value):
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve()


def resolve_paths(config, *, use_autodl=None):
    paths = config["paths"]
    use_autodl = AUTODL_DISK.is_dir() if use_autodl is None else use_autodl
    roots = {}
    for key, disk_name in (
        ("data_root", "lithobench_data"),
        ("artifacts_root", "optico_artifacts"),
    ):
        env_name = paths[f"{key}_env"]
        default = AUTODL_DISK / disk_name if use_autodl else paths[key]
        root = project_path(os.environ.get(env_name) or default)
        if use_autodl:
            require_autodl_storage(root)
        roots[key] = root
    artifacts = roots["artifacts_root"]
    descendants = {key: (artifacts / paths[key]).resolve() for key in ("manifest_dir", "run_dir")}
    if any(not path.is_relative_to(artifacts) for path in descendants.values()):
        raise ValueError("Manifest and run directories must be within the artifacts root.")
    return {"lithobench_root": project_path(paths["lithobench_root"]), **roots, **descendants}


def require_autodl_storage(path):
    """Reject paths on the root filesystem on AutoDL."""
    probe = Path(path).resolve()
    while not probe.exists():
        probe = probe.parent
    if probe.stat().st_dev == Path("/").stat().st_dev:
        raise ValueError(f"AutoDL storage path must be on a mounted data disk: {path}")
