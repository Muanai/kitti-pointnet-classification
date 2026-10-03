from typing import Dict, Any, Optional

try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False


class WandbLogger:
    """
    Lightweight, fault-tolerant wrapper for Weights & Biases experiment logging.
    Operates in silent offline/no-op mode if wandb is not installed, unauthenticated,
    or explicitly disabled.
    """

    def __init__(
        self,
        project: str = "pointnet-thesis",
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        group: Optional[str] = None,
        tags: Optional[list] = None,
        enabled: bool = True,
    ):
        self.enabled = enabled and _HAS_WANDB
        self.run = None

        if self.enabled:
            try:
                self.run = wandb.init(
                    project=project,
                    name=run_name,
                    config=config,
                    group=group,
                    tags=tags,
                    reinit=True,
                )
            except Exception as e:
                # Fallback to disabled mode on authentication/network error
                print(f"[WandbLogger] Wandb initialization failed: {e}. Running in offline fallback mode.")
                self.enabled = False
                self.run = None

    @property
    def is_active(self) -> bool:
        return self.enabled and self.run is not None

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log key-value metrics for an epoch or step."""
        if self.is_active:
            try:
                wandb.log(metrics, step=step)
            except Exception:
                pass

    def log_summary(self, summary_metrics: Dict[str, Any]) -> None:
        """Store top-level summary metrics (e.g. final test macro F1)."""
        if self.is_active:
            try:
                for k, v in summary_metrics.items():
                    self.run.summary[k] = v
            except Exception:
                pass

    def finish(self) -> None:
        """Close the W&B run cleanly."""
        if self.is_active:
            try:
                self.run.finish()
            except Exception:
                pass
            self.run = None
