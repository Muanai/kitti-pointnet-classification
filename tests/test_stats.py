import unittest
from evaluation.stats import compute_two_way_anova, compute_tukey_hsd, compute_tost_equivalence


class TestStats(unittest.TestCase):

    def test_two_way_anova_degrees_of_freedom_and_keys(self):
        records = []
        for N in [1024, 512, 256, 128]:
            for M in [100, 80, 50, 20]:
                for seed in [42, 1337, 2026]:
                    val = 0.85 - (1.0 - N / 1024) * 0.15 - (1.0 - M / 100) * 0.10 + (seed % 10) * 0.001
                    records.append({
                        "data_sparsity": str(N),
                        "model_sparsity": str(M),
                        "macro_f1": val,
                    })

        anova = compute_two_way_anova(records, target_metric="macro_f1")

        self.assertIn("data_sparsity", anova)
        self.assertIn("model_sparsity", anova)
        self.assertIn("interaction", anova)
        self.assertIn("error", anova)
        self.assertIn("total", anova)

        self.assertEqual(anova["data_sparsity"]["df"], 3)
        self.assertEqual(anova["model_sparsity"]["df"], 3)
        self.assertEqual(anova["interaction"]["df"], 9)
        self.assertEqual(anova["error"]["df"], 32)
        self.assertEqual(anova["total"]["df"], 47)

        self.assertGreater(anova["data_sparsity"]["f_stat"], 0)
        self.assertTrue(0.0 <= anova["data_sparsity"]["p_value"] <= 1.0)

    def test_tukey_hsd_pairwise(self):
        records = []
        for N in [1024, 512, 256, 128]:
            for M in [100, 80, 50, 20]:
                for seed in [42, 1337, 2026]:
                    records.append({
                        "data_sparsity": str(N),
                        "model_sparsity": str(M),
                        "macro_f1": float(N) / 1024.0,
                    })

        tukey = compute_tukey_hsd(records, factor="data_sparsity", target_metric="macro_f1")
        self.assertIn("comparisons", tukey)
        self.assertEqual(len(tukey["comparisons"]), 6)

    def test_tost_equivalence(self):
        # Two identical conditions within delta = 0.01 margin
        base_vals = [0.850, 0.852, 0.851]
        test_vals_close = [0.851, 0.853, 0.850]
        res_close = compute_tost_equivalence(base_vals, test_vals_close, delta=0.01)
        self.assertIn("equivalent", res_close)
        self.assertTrue(res_close["equivalent"])
        self.assertLess(res_close["p_value_tost"], 0.05)

        # Condition with large drop (> delta = 0.01) -> not equivalent
        test_vals_far = [0.750, 0.748, 0.752]
        res_far = compute_tost_equivalence(base_vals, test_vals_far, delta=0.01)
        self.assertFalse(res_far["equivalent"])


if __name__ == "__main__":
    unittest.main()
