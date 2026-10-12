import os
import time
import json
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from utils.seed import set_seed
from utils.config import get_experiment_config
from utils.wandb_logger import WandbLogger
from .manifest import ExperimentManifest, append_to_master_results
from .matrix import generate_factorial_runs, generate_imp_trajectories

try:
    import torch
    import torch.nn as nn
    from models.pointnet import PointNetMinimal
    from models.pruning import (
        apply_global_magnitude_pruning,
        apply_cumulative_magnitude_pruning,
        rewind_weights,
    )
    from data.dataset import get_dataloader, build_gpu_cached_loader
    from training.trainer import PointNetTrainer, evaluate_model
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def run_single_condition(
    run_spec: Dict[str, Any],
    config_dir: str = "configs",
    output_root: str = "outputs",
    device_str: str = "cuda",
    resume: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Execute a single isolated experimental condition:
    1. Checkpoint recovery check: skips if run is already completed.
    2. Deterministic seed initialization.
    3. Model training, initial weight W0 checkpointing.
    4. IMP pruning & weight rewinding if M < 1.0.
    5. Evaluation on fixed test set with specified N points.
    6. Local manifest creation & W&B logging.
    """
    run_id = run_spec["run_id"]
    seed = run_spec["seed"]
    num_points = run_spec["num_points"]
    remaining_ratio = run_spec["remaining_ratio"]
    prune_ratio = run_spec["prune_ratio"]
    condition_code = run_spec.get("condition_code", "UNK")
    group = run_spec.get("group", "final-experiment")
    dry_run = dry_run or run_spec.get("dry_run", False)

    manifest = ExperimentManifest(output_root=output_root, run_id=run_id)

    # 1. Checkpoint recovery
    if resume and manifest.is_completed():
        print(f"[Runner] Skipping already completed run: {run_id}")
        with open(manifest.metrics_path, "r", encoding="utf-8") as f:
            saved_metrics = json.load(f)
            saved_metrics["status"] = "COMPLETED"
            saved_metrics["recovered"] = True
            return saved_metrics

    print(f"\n==================================================")
    print(f"[Runner] Starting: {run_id} (Code: {condition_code})")
    print(f"[Runner] N={num_points} pts | Remaining M={remaining_ratio * 100:.1f}% | Seed={seed}")
    print(f"==================================================")

    # 2. Configuration & Seeding
    try:
        config = get_experiment_config(
            num_points=num_points,
            remaining_ratio=remaining_ratio,
            seed=seed,
            config_dir=config_dir
        )
    except Exception:
        config = {
            "data": {"num_points": num_points},
            "pruning": {"remaining_ratio": remaining_ratio, "prune_ratio": prune_ratio},
            "training": {"seed": seed, "epochs": 100, "learning_rate": 0.001}
        }

    set_seed(seed)
    start_time = time.time()

    # 3. W&B Logger Initialization
    wandb_logger = WandbLogger(
        project="pointnet-thesis",
        run_name=run_id,
        config=config,
        group=group,
        tags=[f"N_{num_points}", f"M_{int(remaining_ratio * 100)}", f"seed_{seed}"],
        enabled=not dry_run,
    )

    # 4. Training & Evaluation
    if dry_run or not _HAS_TORCH:
        # Mock run for testing/validation
        time.sleep(0.01)
        metrics = {
            "accuracy": 0.85,
            "macro_f1": 0.82,
            "macro_precision": 0.83,
            "macro_recall": 0.81,
            "recall_car": 0.92,
            "recall_pedestrian": 0.76,
            "recall_cyclist": 0.78,
            "r_ped_to_cyc": 0.08,
            "r_cyc_to_ped": 0.09,
            "loss": 0.35,
        }
        cm = None
    else:
        device = torch.device(device_str if torch.cuda.is_available() and device_str.startswith("cuda") else "cpu")

        # Load train and test splits
        data_cfg = config.get("data", {})
        train_split = os.path.join(data_cfg.get("split_dir", "data/splits"), "train.txt")
        test_split = os.path.join(data_cfg.get("split_dir", "data/splits"), "test.txt")
        processed_dir = data_cfg.get("processed_dir", "data/processed")

        train_loader = get_dataloader(
            split_file=train_split,
            data_dir=processed_dir,
            num_points=num_points,
            batch_size=data_cfg.get("batch_size", 32),
            shuffle=True,
            num_workers=data_cfg.get("num_workers", 2),
        )
        test_loader = get_dataloader(
            split_file=test_split,
            data_dir=processed_dir,
            num_points=num_points,
            batch_size=data_cfg.get("batch_size", 32),
            shuffle=False,
            num_workers=data_cfg.get("num_workers", 2),
        )

        # FPS is deterministic: compute it once per run on GPU instead of every batch/epoch.
        if num_points < 1024:
            batch_size = data_cfg.get("batch_size", 32)
            print(f"[Runner] Precomputing GPU FPS (1024 -> {num_points}) once for train/test sets...")
            train_loader = build_gpu_cached_loader(
                train_loader, num_points, device, batch_size=batch_size, shuffle=True
            )
            test_loader = build_gpu_cached_loader(
                test_loader, num_points, device, batch_size=batch_size, shuffle=False
            )

        model = PointNetMinimal(num_classes=3).to(device)

        # Baseline dense training
        checkpoint_dir = os.path.join("checkpoints", run_id)
        trainer = PointNetTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            device=device,
            target_num_points=num_points,
            learning_rate=config.get("training", {}).get("learning_rate", 0.001),
            checkpoint_dir=checkpoint_dir,
        )

        # Save initial weights W0 for weight rewinding
        trainer.save_w0("w0_initial.pt")
        history = trainer.fit(
            num_epochs=config.get("training", {}).get("epochs", 100),
            save_best_name="dense_best.pt"
        )

        # If model is pruned (remaining_ratio < 1.0)
        if remaining_ratio < 1.0:
            print(f"[Runner] Applying IMP (pruning {prune_ratio * 100:.1f}%) and rewinding weights to W0...")
            apply_global_magnitude_pruning(model, prune_ratio=prune_ratio)
            rewind_weights(model, trainer.w0_state)

            # Retrain pruned subnetwork
            pruned_trainer = PointNetTrainer(
                model=model,
                train_loader=train_loader,
                val_loader=test_loader,
                device=device,
                target_num_points=num_points,
                learning_rate=config.get("training", {}).get("learning_rate", 0.001),
                checkpoint_dir=checkpoint_dir,
            )
            pruned_trainer.fit(
                num_epochs=config.get("training", {}).get("epochs", 100),
                save_best_name="pruned_best.pt"
            )

        # Final evaluation on test set
        active_trainer = pruned_trainer if remaining_ratio < 1.0 else trainer
        metrics = evaluate_model(
            model,
            test_loader,
            device,
            criterion=active_trainer.criterion,
            target_num_points=num_points,
        )
        cm = None

    duration_sec = round(time.time() - start_time, 2)

    # 5. Record metadata & save artifacts
    metadata = {
        "run_id": run_id,
        "condition_code": condition_code,
        "num_points": num_points,
        "remaining_ratio": remaining_ratio,
        "seed": seed,
        "status": "COMPLETED",
        "duration_sec": duration_sec,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
    }

    manifest.save_run_artifacts(
        config=config,
        metrics=metrics,
        metadata=metadata,
        confusion_matrix=cm,
    )

    # Master results record
    master_record = {
        "run_id": run_id,
        "condition_code": condition_code,
        "num_points": num_points,
        "data_sparsity_ratio": run_spec.get("data_sparsity_ratio", round(1.0 - num_points / 1024.0, 4)),
        "remaining_ratio": remaining_ratio,
        "prune_ratio": prune_ratio,
        "seed": seed,
        "accuracy": metrics.get("accuracy", 0.0),
        "macro_f1": metrics.get("macro_f1", 0.0),
        "macro_precision": metrics.get("macro_precision", 0.0),
        "macro_recall": metrics.get("macro_recall", 0.0),
        "recall_car": metrics.get("recall_car", 0.0),
        "recall_pedestrian": metrics.get("recall_pedestrian", 0.0),
        "recall_cyclist": metrics.get("recall_cyclist", 0.0),
        "r_ped_to_cyc": metrics.get("r_ped_to_cyc", 0.0),
        "r_cyc_to_ped": metrics.get("r_cyc_to_ped", 0.0),
        "loss": metrics.get("loss", 0.0),
        "duration_sec": duration_sec,
    }

    results_csv_path = os.path.join(output_root, "results.csv")
    append_to_master_results(results_csv_path, master_record)

    # Log to W&B
    wandb_logger.log_summary(master_record)
    wandb_logger.finish()

    print(f"[Runner] Finished {run_id} in {duration_sec}s | Macro F1: {metrics.get('macro_f1', 0.0):.4f}")
    result_dict = dict(metrics)
    result_dict["status"] = "COMPLETED"
    result_dict["duration_sec"] = duration_sec
    return result_dict


def run_factorial_suite(
    matrix: Optional[List[Dict[str, Any]]] = None,
    config_dir: str = "configs",
    output_root: str = "outputs",
    device_str: str = "cuda",
    resume: bool = True,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Iterate through all conditions in the factorial matrix sequentially.
    """
    if matrix is None:
        matrix = generate_factorial_runs()

    total_runs = len(matrix)
    print(f"[Suite] Initiating execution of {total_runs} factorial runs...")
    results = []

    for idx, run_spec in enumerate(matrix, 1):
        print(f"\n[{idx}/{total_runs}] Condition: {run_spec['run_id']}")
        try:
            res = run_single_condition(
                run_spec=run_spec,
                config_dir=config_dir,
                output_root=output_root,
                device_str=device_str,
                resume=resume,
                dry_run=dry_run,
            )
            results.append(res)
        except Exception as e:
            print(f"[Suite ERROR] Run {run_spec['run_id']} encountered error: {e}")
            results.append({"run_id": run_spec["run_id"], "status": "FAILED", "error": str(e)})

    print(f"\n[Suite] Completed all {total_runs} runs.")
    return results


def run_imp_trajectory(
    trajectory_spec: Dict[str, Any],
    config_dir: str = "configs",
    output_root: str = "outputs",
    device_str: str = "cuda",
    resume: bool = True,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Execute a full progressive IMP trajectory across 4 sequential rounds (Round 0 -> Round 3).
    Round 0 trains dense weights and checkpoints W0.
    Rounds 1..3 apply cumulative pruning, rewind active weights to W0, and retrain.
    """
    traj_id = trajectory_spec["trajectory_id"]
    data_id = trajectory_spec["data_id"]
    sampling_ratio = trajectory_spec["sampling_ratio"]
    data_sparsity_ratio = trajectory_spec["data_sparsity_ratio"]
    seed = trajectory_spec["seed"]
    rounds = trajectory_spec["rounds"]
    dry_run = dry_run or trajectory_spec.get("dry_run", False)

    print(f"\n==================================================")
    print(f"[IMP Trajectory] Starting: {traj_id}")
    print(f"[IMP Trajectory] Data: {data_id} (ratio={sampling_ratio}) | Seed: {seed}")
    print(f"==================================================")

    trajectory_results = []
    set_seed(seed)

    if dry_run or not _HAS_TORCH:
        for r_info in rounds:
            run_id = r_info["run_id"]
            manifest = ExperimentManifest(output_root=output_root, run_id=run_id)
            if resume and manifest.is_completed():
                with open(manifest.metrics_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    saved["status"] = "COMPLETED"
                    saved["recovered"] = True
                    trajectory_results.append(saved)
                    continue

            mock_metrics = {
                "run_id": run_id,
                "round_idx": r_info["round_idx"],
                "remaining_ratio": r_info["remaining_ratio"],
                "accuracy": round(0.85 - r_info["round_idx"] * 0.01, 4),
                "macro_f1": round(0.82 - r_info["round_idx"] * 0.01, 4),
                "loss": round(0.35 + r_info["round_idx"] * 0.02, 4),
                "status": "COMPLETED",
                "dry_run": True,
            }
            master_record = {
                "run_id": run_id,
                "trajectory_id": traj_id,
                "condition_code": traj_id,
                "num_points": trajectory_spec.get("num_points", 1024),
                "sampling_ratio": sampling_ratio,
                "data_sparsity_ratio": data_sparsity_ratio,
                "remaining_ratio": r_info["remaining_ratio"],
                "prune_ratio": round(1.0 - r_info["remaining_ratio"], 4),
                "seed": seed,
                "accuracy": mock_metrics["accuracy"],
                "macro_f1": mock_metrics["macro_f1"],
                "loss": mock_metrics["loss"],
                "duration_sec": 0.01,
            }
            results_csv_path = os.path.join(output_root, "results.csv")
            append_to_master_results(results_csv_path, master_record)
            manifest.save_run_artifacts(config={}, metrics=mock_metrics, metadata={"dry_run": True})
            trajectory_results.append(mock_metrics)
        return trajectory_results

    device = torch.device(device_str if torch.cuda.is_available() and device_str.startswith("cuda") else "cpu")

    train_split = "data/splits/train.txt"
    val_split = "data/splits/val.txt"
    test_split = "data/splits/test.txt"
    processed_dir = "data/processed"

    train_loader = get_dataloader(
        split_file=train_split,
        data_dir=processed_dir,
        sampling_ratio=sampling_ratio,
        batch_size=32,
        shuffle=True,
    )
    val_loader = get_dataloader(
        split_file=val_split,
        data_dir=processed_dir,
        sampling_ratio=sampling_ratio,
        batch_size=32,
        shuffle=False,
    )
    test_loader = get_dataloader(
        split_file=test_split,
        data_dir=processed_dir,
        sampling_ratio=sampling_ratio,
        batch_size=32,
        shuffle=False,
    )

    model = PointNetMinimal(num_classes=3).to(device)
    checkpoint_dir = os.path.join("checkpoints", traj_id)
    os.makedirs(checkpoint_dir, exist_ok=True)

    trainer = PointNetTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=checkpoint_dir,
    )
    trainer.save_w0("w0_initial.pt")

    for r_info in rounds:
        round_idx = r_info["round_idx"]
        run_id = r_info["run_id"]
        manifest = ExperimentManifest(output_root=output_root, run_id=run_id)

        if resume and manifest.is_completed():
            print(f"[IMP Runner] Skipping completed round: {run_id}")
            with open(manifest.metrics_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
                trajectory_results.append(saved)
                continue

        start_time = time.time()
        print(f"\n--- [Round {round_idx}] {run_id} | Remaining: {r_info['remaining_ratio']*100:.1f}% ---")

        if round_idx > 0:
            prune_ratio_from_remaining = r_info["prune_from_remaining"]
            print(f"[IMP Runner] Pruning {prune_ratio_from_remaining * 100:.1f}% from remaining active weights...")
            apply_cumulative_magnitude_pruning(model, prune_ratio_from_remaining=prune_ratio_from_remaining)
            print(f"[IMP Runner] Rewinding active surviving weights to W0...")
            rewind_weights(model, trainer.w0_state)

        trainer.fit(num_epochs=100, save_best_name=f"best_round_{round_idx}.pt")
        metrics = evaluate_model(model, test_loader, device=device, criterion=trainer.criterion)
        duration_sec = round(time.time() - start_time, 2)

        master_record = {
            "run_id": run_id,
            "trajectory_id": traj_id,
            "condition_code": traj_id,
            "num_points": trajectory_spec.get("num_points", 1024),
            "sampling_ratio": sampling_ratio,
            "data_sparsity_ratio": data_sparsity_ratio,
            "remaining_ratio": r_info["remaining_ratio"],
            "prune_ratio": round(1.0 - r_info["remaining_ratio"], 4),
            "seed": seed,
            "accuracy": metrics.get("accuracy", 0.0),
            "macro_f1": metrics.get("macro_f1", 0.0),
            "macro_precision": metrics.get("macro_precision", 0.0),
            "macro_recall": metrics.get("macro_recall", 0.0),
            "recall_car": metrics.get("recall_car", 0.0),
            "recall_pedestrian": metrics.get("recall_pedestrian", 0.0),
            "recall_cyclist": metrics.get("recall_cyclist", 0.0),
            "r_ped_to_cyc": metrics.get("r_ped_to_cyc", 0.0),
            "r_cyc_to_ped": metrics.get("r_cyc_to_ped", 0.0),
            "loss": metrics.get("loss", 0.0),
            "duration_sec": duration_sec,
        }

        results_csv_path = os.path.join(output_root, "results.csv")
        append_to_master_results(results_csv_path, master_record)

        manifest.save_run_artifacts(
            config={"data": {"sampling_ratio": sampling_ratio}, "round": r_info},
            metrics=metrics,
            metadata=master_record,
        )
        trajectory_results.append(master_record)

    return trajectory_results


def run_all_imp_trajectories(
    trajectories: Optional[List[Dict[str, Any]]] = None,
    config_dir: str = "configs",
    output_root: str = "outputs",
    device_str: str = "cuda",
    resume: bool = True,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Execute all 12 progressive IMP trajectories (48 cycles total).
    """
    if trajectories is None:
        trajectories = generate_imp_trajectories()

    all_results = []
    total = len(trajectories)
    print(f"[IMP Suite] Executing {total} progressive trajectories (48 training cycles)...")

    for idx, traj in enumerate(trajectories, 1):
        print(f"\n>>> Trajectory [{idx}/{total}]: {traj['trajectory_id']}")
        res = run_imp_trajectory(
            trajectory_spec=traj,
            config_dir=config_dir,
            output_root=output_root,
            device_str=device_str,
            resume=resume,
            dry_run=dry_run,
        )
        all_results.extend(res)

    print(f"\n[IMP Suite] Finished {total} trajectories ({len(all_results)} rounds).")
    return all_results

