import os
import json
import tempfile
from pointnet_thesis.experiments.manifest import ExperimentManifest, append_to_master_results


def test_manifest_lifecycle():
    with tempfile.TemporaryDirectory() as tmp_dir:
        manifest = ExperimentManifest(output_root=tmp_dir, run_id="data512_model50_seed42")
        assert not manifest.is_completed()

        cfg = {"data": {"num_points": 512}}
        metrics = {"macro_f1": 0.785, "accuracy": 0.84}
        metadata = {"status": "COMPLETED", "duration_sec": 45.2}

        manifest.save_run_artifacts(config=cfg, metrics=metrics, metadata=metadata)

        assert manifest.is_completed()
        assert os.path.exists(manifest.metrics_path)
        assert os.path.exists(manifest.metadata_path)
        assert os.path.exists(manifest.config_path)

        with open(manifest.metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert data["macro_f1"] == 0.785


def test_append_to_master_results_creates_csv():
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_file = os.path.join(tmp_dir, "results.csv")
        record = {
            "run_id": "data1024_model100_seed42",
            "condition_code": "C01",
            "num_points": 1024,
            "data_sparsity_ratio": 0.0,
            "remaining_ratio": 1.0,
            "prune_ratio": 0.0,
            "seed": 42,
            "accuracy": 0.89,
            "macro_f1": 0.86,
            "macro_precision": 0.85,
            "macro_recall": 0.87,
            "recall_car": 0.95,
            "recall_pedestrian": 0.81,
            "recall_cyclist": 0.82,
            "r_ped_to_cyc": 0.06,
            "r_cyc_to_ped": 0.07,
            "loss": 0.32,
            "duration_sec": 120.5,
        }

        # First append creates file with headers
        append_to_master_results(csv_file, record)
        assert os.path.exists(csv_file)

        with open(csv_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
            assert len(lines) == 2  # Header + 1 record
            assert "data1024_model100_seed42" in lines[1]
