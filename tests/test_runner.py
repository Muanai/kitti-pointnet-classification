import os
import tempfile
from pointnet_thesis.experiments.runner import run_single_condition, run_factorial_suite


def test_runner_dry_run_execution():
    with tempfile.TemporaryDirectory() as tmp_dir:
        run_spec = {
            "run_id": "data128_model100_seed42",
            "condition_code": "C01",
            "num_points": 128,
            "data_sparsity_ratio": 0.875,
            "remaining_ratio": 1.0,
            "prune_ratio": 0.0,
            "seed": 42,
            "group": "baseline",
            "dry_run": True,
        }

        result = run_single_condition(
            run_spec=run_spec,
            output_root=tmp_dir,
            device_str="cpu",
            resume=True,
        )

        assert result["status"] == "COMPLETED"
        assert "macro_f1" in result
        assert "accuracy" in result

        # Test checkpoint recovery: running second time should detect completion and skip
        result_resumed = run_single_condition(
            run_spec=run_spec,
            output_root=tmp_dir,
            device_str="cpu",
            resume=True,
        )
        assert result_resumed.get("recovered", False) is True
