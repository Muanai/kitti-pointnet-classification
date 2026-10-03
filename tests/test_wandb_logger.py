from pointnet_thesis.utils.wandb_logger import WandbLogger


def test_wandb_logger_disabled_mode():
    logger = WandbLogger(
        project="pointnet-thesis",
        run_name="test_data1024_model100_seed42",
        config={"data": {"num_points": 1024}},
        group="baseline",
        enabled=False
    )
    assert not logger.is_active

    # Method calls should execute as no-ops without exceptions
    logger.log_metrics({"train_loss": 0.5, "val_f1": 0.8}, step=1)
    logger.log_summary({"final_macro_f1": 0.85})
    logger.finish()
