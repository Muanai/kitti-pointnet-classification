import re
from typing import List, Dict, Any

DATA_SPARSITY_LEVELS = [
    {"id": "d1024", "num_points": 1024, "sparsity_ratio": 0.0, "label": "Baseline 1024 pts"},
    {"id": "d512", "num_points": 512, "sparsity_ratio": 0.50, "label": "Degraded 512 pts"},
    {"id": "d256", "num_points": 256, "sparsity_ratio": 0.75, "label": "Degraded 256 pts"},
    {"id": "d128", "num_points": 128, "sparsity_ratio": 0.875, "label": "Degraded 128 pts"},
]

MODEL_SPARSITY_LEVELS = [
    {"id": "m100", "remaining_ratio": 1.0, "prune_ratio": 0.0, "label": "Dense (100% weights)"},
    {"id": "m80", "remaining_ratio": 0.8, "prune_ratio": 0.2, "label": "Pruned (80% remaining)"},
    {"id": "m50", "remaining_ratio": 0.5, "prune_ratio": 0.5, "label": "Pruned (50% remaining)"},
    {"id": "m20", "remaining_ratio": 0.2, "prune_ratio": 0.8, "label": "Pruned (20% remaining)"},
]

EXPERIMENT_SEEDS = [42, 1337, 2026]


def format_run_id(num_points: int, remaining_ratio: float, seed: int) -> str:
    """
    Generate readable and consistent run identifier string.
    Pattern: data{N}_model{M}_seed{S} (e.g. data512_model50_seed42).
    """
    model_pct = int(round(remaining_ratio * 100))
    return f"data{num_points}_model{model_pct}_seed{seed}"


def parse_run_id(run_id: str) -> Dict[str, Any]:
    """
    Parse a run identifier back into its constituent parameters.
    """
    pattern = r"^data(\d+)_model(\d+)_seed(\d+)$"
    match = re.match(pattern, run_id)
    if not match:
        raise ValueError(f"Invalid run_id format: {run_id}. Expected pattern: data{{N}}_model{{M}}_seed{{S}}")

    num_points = int(match.group(1))
    model_pct = int(match.group(2))
    seed = int(match.group(3))

    return {
        "num_points": num_points,
        "remaining_ratio": round(model_pct / 100.0, 4),
        "prune_ratio": round(1.0 - (model_pct / 100.0), 4),
        "seed": seed,
    }


def generate_factorial_runs() -> List[Dict[str, Any]]:
    """
    Generate all 48 combinations of the 4x4 factorial matrix across 3 seeds.
    Returns:
        List of dictionaries with run specifications.
    """
    runs = []
    condition_counter = 1

    for data_item in DATA_SPARSITY_LEVELS:
        for model_item in MODEL_SPARSITY_LEVELS:
            cond_code = f"C{condition_counter:02d}"
            condition_counter += 1

            for seed in EXPERIMENT_SEEDS:
                run_id = format_run_id(
                    num_points=data_item["num_points"],
                    remaining_ratio=model_item["remaining_ratio"],
                    seed=seed,
                )
                runs.append({
                    "run_id": run_id,
                    "condition_code": cond_code,
                    "num_points": data_item["num_points"],
                    "data_sparsity_ratio": data_item["sparsity_ratio"],
                    "remaining_ratio": model_item["remaining_ratio"],
                    "prune_ratio": model_item["prune_ratio"],
                    "seed": seed,
                    "group": "baseline" if (data_item["num_points"] == 1024 and model_item["remaining_ratio"] == 1.0)
                             else ("data-sparsity" if model_item["remaining_ratio"] == 1.0
                             else ("model-sparsity" if data_item["num_points"] == 1024
                             else "double-sparsity")),
                })

    return runs
