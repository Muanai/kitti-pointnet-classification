import os
import json
import csv
from typing import Dict, Any, Optional

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


MASTER_RESULTS_COLUMNS = [
    "run_id",
    "condition_code",
    "num_points",
    "data_sparsity_ratio",
    "remaining_ratio",
    "prune_ratio",
    "seed",
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "recall_car",
    "recall_pedestrian",
    "recall_cyclist",
    "r_ped_to_cyc",
    "r_cyc_to_ped",
    "loss",
    "duration_sec",
]


class ExperimentManifest:
    """
    Manages filesystem artifacts for an isolated experiment condition:
    outputs/experiments/<run_id>/
      ├── config.yaml
      ├── metrics.json
      ├── metadata.json
      └── confusion_matrix.png (optional)
    """

    def __init__(self, output_root: str, run_id: str):
        self.output_root = output_root
        self.run_id = run_id
        self.run_dir = os.path.join(output_root, "experiments", run_id)

        self.config_path = os.path.join(self.run_dir, "config.yaml")
        self.metrics_path = os.path.join(self.run_dir, "metrics.json")
        self.metadata_path = os.path.join(self.run_dir, "metadata.json")
        self.cm_path = os.path.join(self.run_dir, "confusion_matrix.png")

    def is_completed(self) -> bool:
        """
        Check whether this experiment run was completed successfully.
        """
        if not os.path.exists(self.metadata_path) or not os.path.exists(self.metrics_path):
            return False

        try:
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("status") == "COMPLETED"
        except Exception:
            return False

    def save_run_artifacts(
        self,
        config: Dict[str, Any],
        metrics: Dict[str, Any],
        metadata: Dict[str, Any],
        confusion_matrix: Optional[Any] = None,
    ) -> None:
        """
        Write all experiment outputs to disk atomically.
        """
        os.makedirs(self.run_dir, exist_ok=True)

        # 1. Save config.yaml
        with open(self.config_path, "w", encoding="utf-8") as f:
            if _HAS_YAML:
                yaml.safe_dump(config, f, default_flow_style=False)
            else:
                json.dump(config, f, indent=2)

        # 2. Save metrics.json
        with open(self.metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        # 3. Save metadata.json
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        # 4. Optional confusion matrix visualization
        if confusion_matrix is not None:
            self._save_confusion_matrix_plot(confusion_matrix)

    def _save_confusion_matrix_plot(self, cm) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6, 5))
            cax = ax.matshow(cm, cmap="Blues")
            fig.colorbar(cax)

            classes = ["Car", "Pedestrian", "Cyclist"]
            ax.set_xticks(range(len(classes)))
            ax.set_yticks(range(len(classes)))
            ax.set_xticklabels(classes)
            ax.set_yticklabels(classes)

            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

            plt.title(f"Confusion Matrix - {self.run_id}", pad=15)
            plt.xlabel("Predicted Label")
            plt.ylabel("Ground Truth")
            plt.tight_layout()
            plt.savefig(self.cm_path, dpi=200)
            plt.close(fig)
        except Exception:
            pass


def append_to_master_results(results_csv_path: str, record: Dict[str, Any]) -> None:
    """
    Append a completed run record to the master outputs/results.csv file.
    Creates header if file does not exist.
    """
    parent_dir = os.path.dirname(results_csv_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    file_exists = os.path.exists(results_csv_path)

    with open(results_csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MASTER_RESULTS_COLUMNS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)
        f.flush()
