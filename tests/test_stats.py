import numpy as np
from pointnet_thesis.evaluation.stats import compute_two_way_anova, compute_tukey_hsd


def test_two_way_anova_degrees_of_freedom_and_keys():
    # Construct synthetic 4x4 matrix with 3 seeds = 48 records
    records = []
    for N in [1024, 512, 256, 128]:
        for M in [100, 80, 50, 20]:
            for seed in [42, 1337, 2026]:
                # Realistic degrading Macro F1
                val = 0.85 - (1.0 - N / 1024) * 0.15 - (1.0 - M / 100) * 0.10 + (seed % 10) * 0.001
                records.append({
                    "data_sparsity": str(N),
                    "model_sparsity": str(M),
                    "macro_f1": val,
                })

    anova = compute_two_way_anova(records, target_metric="macro_f1")

    assert "data_sparsity" in anova
    assert "model_sparsity" in anova
    assert "interaction" in anova
    assert "error" in anova
    assert "total" in anova

    assert anova["data_sparsity"]["df"] == 3
    assert anova["model_sparsity"]["df"] == 3
    assert anova["interaction"]["df"] == 9
    assert anova["error"]["df"] == 32
    assert anova["total"]["df"] == 47

    # F-statistics and p-values must be valid numbers
    assert anova["data_sparsity"]["f_stat"] > 0
    assert 0.0 <= anova["data_sparsity"]["p_value"] <= 1.0


def test_tukey_hsd_pairwise():
    records = []
    for N in [1024, 512, 256, 128]:
        for M in [100, 80, 50, 20]:
            for seed in [42, 1337, 2026]:
                records.append({
                    "data_sparsity": str(N),
                    "model_sparsity": str(M),
                    "macro_f1": float(N) / 1024.0,  # Clear difference between N
                })

    tukey = compute_tukey_hsd(records, factor="data_sparsity", target_metric="macro_f1")
    assert "comparisons" in tukey
    assert len(tukey["comparisons"]) == 6  # 4 choose 2 = 6 pairwise comparisons
