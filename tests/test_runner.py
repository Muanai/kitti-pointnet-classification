import os
import unittest
import tempfile
from experiments.matrix import generate_imp_trajectories
from experiments.runner import run_single_condition, run_imp_trajectory, run_all_imp_trajectories


class TestRunner(unittest.TestCase):

    def test_runner_dry_run_execution(self):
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

            self.assertEqual(result["status"], "COMPLETED")
            self.assertIn("macro_f1", result)
            self.assertIn("accuracy", result)

            # Test checkpoint recovery: running second time should detect completion and skip
            result_resumed = run_single_condition(
                run_spec=run_spec,
                output_root=tmp_dir,
                device_str="cpu",
                resume=True,
            )
            self.assertTrue(result_resumed.get("recovered", False))

    def test_imp_trajectory_dry_run_execution(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            trajs = generate_imp_trajectories()
            traj0 = trajs[0]
            traj0["dry_run"] = True

            results = run_imp_trajectory(
                trajectory_spec=traj0,
                output_root=tmp_dir,
                device_str="cpu",
                resume=True,
                dry_run=True,
            )

            # 4 rounds executed in order
            self.assertEqual(len(results), 4)
            for r_res in results:
                self.assertEqual(r_res["status"], "COMPLETED")
                self.assertIn("macro_f1", r_res)
                self.assertIn("loss", r_res)

            # Master results.csv created
            csv_path = os.path.join(tmp_dir, "results.csv")
            self.assertTrue(os.path.exists(csv_path))


if __name__ == "__main__":
    unittest.main()
