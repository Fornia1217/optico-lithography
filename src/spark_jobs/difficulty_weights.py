"""Training difficulty formula and artifact schema shared by the job and smoke fixtures."""

import math

WEIGHTS_CSV = "train_difficulty_weights.csv"
WEIGHTS_AUDIT = "train_difficulty_weights_audit.json"
DENSITIES = ("corner_density", "pattern_density")
RANKS = ("corner_rank", "pattern_rank")
QUARTILES = ("Q1_Low", "Q2_Medium", "Q3_High", "Q4_Extreme")
CUTS = (0.25, 0.50, 0.75)
OUTPUT_FIELDS = (
    "sample_id", "split", *DENSITIES, *RANKS, "difficulty_score", "difficulty_quartile", "sample_weight",
)
FORMULA = {
    "rank": "(min_rank - 1) / max(n - 1, 1)",
    "difficulty_score": "corner_weight * corner_rank + pattern_weight * pattern_rank",
    "raw_weight": "w_min + (w_max - w_min) * difficulty_score ** gamma",
    "sample_weight": "raw_weight / mean(raw_weight)",
    "quartile": "right-closed intervals of difficulty_score at 0.25, 0.50, 0.75",
}


def validate_hyperparameters(params):
    if not all(type(value) in (int, float) and math.isfinite(value) for value in params.values()):
        raise ValueError("Difficulty hyperparameters must be finite numbers.")
    corner, pattern = params["corner_weight"], params["pattern_weight"]
    if (min(corner, pattern) < 0 or not math.isclose(corner + pattern, 1.0, abs_tol=1e-12, rel_tol=0)
            or not 0 < params["w_min"] <= params["w_max"] or params["gamma"] <= 0):
        raise ValueError("Invalid difficulty rank mixture, weight bounds or gamma.")


def pandas_weights(train, params):
    """Compute ranks on an already isolated, validated training frame."""
    import pandas as pd

    result = train.loc[:, ["sample_id", "split", *DENSITIES]].copy()
    for density, rank in zip(DENSITIES, RANKS):
        result[rank] = result[density].rank(method="min").sub(1).div(max(len(result) - 1, 1))
    score = params["corner_weight"] * result["corner_rank"] + params["pattern_weight"] * result["pattern_rank"]
    raw = params["w_min"] + (params["w_max"] - params["w_min"]) * score.pow(params["gamma"])
    result["difficulty_score"] = score
    result["difficulty_quartile"] = pd.cut(score, (-math.inf, *CUTS, math.inf), labels=QUARTILES).astype(str)
    result["sample_weight"] = raw / raw.mean()
    return result.loc[:, list(OUTPUT_FIELDS)].sort_values("sample_id", ignore_index=True)
