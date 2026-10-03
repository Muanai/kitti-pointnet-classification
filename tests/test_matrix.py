from pointnet_thesis.experiments.matrix import (
    generate_factorial_runs,
    format_run_id,
    parse_run_id,
    DATA_SPARSITY_LEVELS,
    MODEL_SPARSITY_LEVELS,
    EXPERIMENT_SEEDS,
)


def test_factorial_matrix_total_runs():
    runs = generate_factorial_runs()
    # 4 data levels * 4 model levels * 3 seeds = 48 runs
    assert len(runs) == 48

    # Verify all combinations are unique
    run_ids = [r["run_id"] for r in runs]
    assert len(set(run_ids)) == 48


def test_run_id_formatting_and_parsing():
    # Test N=1024, M=1.0 (dense), seed=42
    run_id_100 = format_run_id(num_points=1024, remaining_ratio=1.0, seed=42)
    assert run_id_100 == "data1024_model100_seed42"

    parsed_100 = parse_run_id(run_id_100)
    assert parsed_100["num_points"] == 1024
    assert parsed_100["remaining_ratio"] == 1.0
    assert parsed_100["seed"] == 42

    # Test N=512, M=0.5, seed=1337
    run_id_50 = format_run_id(num_points=512, remaining_ratio=0.5, seed=1337)
    assert run_id_50 == "data512_model50_seed1337"

    parsed_50 = parse_run_id(run_id_50)
    assert parsed_50["num_points"] == 512
    assert parsed_50["remaining_ratio"] == 0.5
    assert parsed_50["seed"] == 1337

    # Test N=128, M=0.2, seed=2026
    run_id_20 = format_run_id(num_points=128, remaining_ratio=0.2, seed=2026)
    assert run_id_20 == "data128_model20_seed2026"
