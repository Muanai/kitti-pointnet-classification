import os
import tempfile
from pointnet_thesis.utils.config import load_yaml_config, merge_configs, get_experiment_config


def test_load_and_merge_configs():
    with tempfile.TemporaryDirectory() as tmp_dir:
        base_file = os.path.join(tmp_dir, "base.yaml")
        override_file = os.path.join(tmp_dir, "override.yaml")

        with open(base_file, "w", encoding="utf-8") as f:
            f.write("data:\n  num_points: 1024\n  batch_size: 32\n")
        with open(override_file, "w", encoding="utf-8") as f:
            f.write("data:\n  num_points: 512\n")

        base = load_yaml_config(base_file)
        override = load_yaml_config(override_file)
        merged = merge_configs(base, override)

        assert merged["data"]["num_points"] == 512
        assert merged["data"]["batch_size"] == 32


def test_get_experiment_config_structure():
    # If configs/ directory exists, test loading default configs
    if os.path.exists("configs/experiments.yaml"):
        cfg = get_experiment_config(num_points=512, remaining_ratio=0.5, seed=42)
        assert cfg["data"]["num_points"] == 512
        assert cfg["pruning"]["remaining_ratio"] == 0.5
        assert cfg["training"]["seed"] == 42
