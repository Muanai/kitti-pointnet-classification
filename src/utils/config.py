import os
import copy
from typing import Dict, Any

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


def load_yaml_config(path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        if _HAS_YAML:
            return yaml.safe_load(f) or {}
        else:
            # Fallback simple parser for basic key-value YAML when PyYAML is not present
            content = f.read()
            import json
            try:
                return json.loads(content)
            except Exception:
                pass
            res = {}
            curr = None
            for raw_line in content.splitlines():
                line = raw_line.rstrip()
                if not line or line.strip().startswith("#"):
                    continue
                if not line.startswith(" ") and ":" in line:
                    k, v = line.split(":", 1)
                    k, v = k.strip(), v.strip()
                    if not v:
                        curr = k
                        res[curr] = {}
                    else:
                        curr = None
                        res[k] = int(v) if v.isdigit() else v
                elif (line.startswith("  ") or line.startswith("\t")) and curr and ":" in line:
                    k, v = line.split(":", 1)
                    k, v = k.strip(), v.strip()
                    res[curr][k] = int(v) if v.isdigit() else v
            return res


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge an override dictionary into a base configuration dictionary.
    Does not mutate base or override dictionaries.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def get_experiment_config(
    num_points: int = 1024,
    remaining_ratio: float = 1.0,
    seed: int = 42,
    config_dir: str = "configs"
) -> Dict[str, Any]:
    """
    Assemble the complete experiment configuration by merging data, model,
    training, and pruning configurations with condition-specific overrides.
    """
    data_cfg = load_yaml_config(os.path.join(config_dir, "data.yaml"))
    model_cfg = load_yaml_config(os.path.join(config_dir, "model.yaml"))
    train_cfg = load_yaml_config(os.path.join(config_dir, "training.yaml"))
    prune_cfg = load_yaml_config(os.path.join(config_dir, "pruning.yaml"))

    # Base merged configuration
    merged = {}
    for cfg in [data_cfg, model_cfg, train_cfg, prune_cfg]:
        merged = merge_configs(merged, cfg)

    # Apply overrides for this factorial run
    overrides = {
        "data": {
            "num_points": num_points
        },
        "pruning": {
            "remaining_ratio": remaining_ratio,
            "prune_ratio": round(1.0 - remaining_ratio, 4)
        },
        "training": {
            "seed": seed
        }
    }

    final_cfg = merge_configs(merged, overrides)
    return final_cfg
