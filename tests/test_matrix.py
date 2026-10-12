import unittest
from experiments.matrix import (
    generate_factorial_runs,
    generate_imp_trajectories,
    format_run_id,
    parse_run_id,
    DATA_SPARSITY_LEVELS,
    MODEL_SPARSITY_LEVELS,
    EXPERIMENT_SEEDS,
)


class TestMatrix(unittest.TestCase):

    def test_factorial_matrix_total_runs(self):
        runs = generate_factorial_runs()
        self.assertEqual(len(runs), 48)
        run_ids = [r["run_id"] for r in runs]
        self.assertEqual(len(set(run_ids)), 48)

    def test_run_id_formatting_and_parsing(self):
        run_id_100 = format_run_id(num_points=100, remaining_ratio=1.0, seed=42)
        self.assertEqual(run_id_100, "data100_model100_seed42")

        parsed_100 = parse_run_id(run_id_100)
        self.assertEqual(parsed_100["num_points"], 100)
        self.assertEqual(parsed_100["remaining_ratio"], 1.0)
        self.assertEqual(parsed_100["seed"], 42)

    def test_generate_imp_trajectories_structure(self):
        trajectories = generate_imp_trajectories()
        # 4 data conditions (100%, 50%, 25%, 12.5%) x 3 seeds = 12 trajectories
        self.assertEqual(len(trajectories), 12)

        for traj in trajectories:
            self.assertIn("trajectory_id", traj)
            self.assertIn("data_sparsity_ratio", traj)
            self.assertIn("seed", traj)
            self.assertEqual(len(traj["rounds"]), 4)  # 4 rounds: M0, M1, M2, M3

            # Round 0: Dense M0 = 100% remaining
            self.assertEqual(traj["rounds"][0]["round_idx"], 0)
            self.assertAlmostEqual(traj["rounds"][0]["remaining_ratio"], 1.0)
            self.assertAlmostEqual(traj["rounds"][0]["prune_from_remaining"], 0.0)

            # Round 1: M1 = 80% remaining (prune 20%)
            self.assertEqual(traj["rounds"][1]["round_idx"], 1)
            self.assertAlmostEqual(traj["rounds"][1]["remaining_ratio"], 0.8)
            self.assertAlmostEqual(traj["rounds"][1]["prune_from_remaining"], 0.20)

            # Round 2: M2 = 50% remaining (prune 37.5% from 0.8)
            self.assertEqual(traj["rounds"][2]["round_idx"], 2)
            self.assertAlmostEqual(traj["rounds"][2]["remaining_ratio"], 0.5)
            self.assertAlmostEqual(traj["rounds"][2]["prune_from_remaining"], 0.375)

            # Round 3: M3 = 20% remaining (prune 60.0% from 0.5)
            self.assertEqual(traj["rounds"][3]["round_idx"], 3)
            self.assertAlmostEqual(traj["rounds"][3]["remaining_ratio"], 0.2)
            self.assertAlmostEqual(traj["rounds"][3]["prune_from_remaining"], 0.60)


if __name__ == "__main__":
    unittest.main()
