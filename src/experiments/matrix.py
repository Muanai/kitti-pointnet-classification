import re
from typing import List, Dict, Any

# Information-based LiDAR data sparsity levels
DATA_SPARSITY_LEVELS = [
    {"id": "d100", "sampling_ratio": 1.0, "sparsity_ratio": 0.0, "num_points": 1024, "label": "D0: 100% points (Dense)"},
    {"id": "d50", "sampling_ratio": 0.5, "sparsity_ratio": 0.50, "num_points": 512, "label": "D1: 50% points"},
    {"id": "d25", "sampling_ratio": 0.25, "sparsity_ratio": 0.75, "num_points": 256, "label": "D2: 25% points"},
    {"id": "d12", "sampling_ratio": 0.125, "sparsity_ratio": 0.875, "num_points": 128, "label": "D3: 12.5% points"},
]

# True progressive Iterative Magnitude Pruning rounds
IMP_ROUNDS = [
    {"round_idx": 0, "id": "m100", "remaining_ratio": 1.0, "prune_from_remaining": 0.0, "label": "Round 0: Dense (100% active)"},
    {"round_idx": 1, "id": "m80", "remaining_ratio": 0.8, "prune_from_remaining": 0.20, "label": "Round 1: 80% active (prune 20.0%)"},
    {"round_idx": 2, "id": "m50", "remaining_ratio": 0.5, "prune_from_remaining": 0.375, "label": "Round 2: 50% active (prune 37.5%)"},
    {"round_idx": 3, "id": "m20", "remaining_ratio": 0.2, "prune_from_remaining": 0.60, "label": "Round 3: 20% active (prune 60.0%)"},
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


def generate_imp_trajectories() -> List[Dict[str, Any]]:
    """
    Generate the 12 progressive IMP trajectories (4 Data Sparsity levels x 3 Seeds).
    Each trajectory contains 4 sequential rounds (Round 0 to Round 3), totaling 48 cycles.
    """
    trajectories = []
    traj_idx = 1

    for data_item in DATA_SPARSITY_LEVELS:
        for seed in EXPERIMENT_SEEDS:
            traj_id = f"traj_{data_item['id']}_seed{seed}"
            rounds = []

            for r_info in IMP_ROUNDS:
                run_id = f"{data_item['id']}_{r_info['id']}_seed{seed}"
                rounds.append({
                    "round_idx": r_info["round_idx"],
                    "round_id": r_info["id"],
                    "run_id": run_id,
                    "remaining_ratio": r_info["remaining_ratio"],
                    "prune_from_remaining": r_info["prune_from_remaining"],
                    "label": r_info["label"],
                })

            trajectories.append({
                "trajectory_idx": traj_idx,
                "trajectory_id": traj_id,
                "data_id": data_item["id"],
                "sampling_ratio": data_item["sampling_ratio"],
                "data_sparsity_ratio": data_item["sparsity_ratio"],
                "num_points": data_item["num_points"],
                "seed": seed,
                "rounds": rounds,
            })
            traj_idx += 1

    return trajectories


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
                    "sampling_ratio": data_item.get("sampling_ratio", 1.0),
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
