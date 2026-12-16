# kitti-pointnet-classification

PointNet 3D object classification under double sparsity (LiDAR point cloud downsampling and iterative weight pruning) on the KITTI dataset (`Car`, `Pedestrian`, `Cyclist`).

## Overview

- **Model**: `PointNetMinimal` (`src/models/pointnet.py`), a PointNet classifier without T-Net spatial transformers.
- **Data Sparsity**: 1024, 512, 256, and 128 input points per object.
- **Model Sparsity**: Progressive global L1 unstructured Iterative Magnitude Pruning (IMP) with `W0` rewinding across 4 rounds (`100%`, `80%`, `50%`, and `20%` remaining weights on `Conv1d` and `Linear` layers).
- **Experiment Suite**: 12 IMP trajectories (4 data sparsity levels x 3 seeds: `42`, `1337`, `2026`), totaling 48 training cycles, evaluated with Two-Way ANOVA, Tukey HSD, and TOST equivalence tests.

## Repository Structure

```text
configs/       YAML configs (data, model, pruning, training, experiments)
data/presets/  Sample KITTI object point clouds (.npy) and presets.json
scripts/       CLI scripts for preprocessing, training, evaluation, and demo UI
src/           Core modules (data, models, training, experiments, evaluation, deployment, ui, utils)
tests/         Unit and integration tests (pytest)
```

## Setup

Requires Python `>=3.10`.

Using `uv`:

```bash
uv sync
```

Or with `pip`:

```bash
pip install -e ".[dev]"
```

## Usage

### 1. Prepare KITTI Dataset

Place the KITTI 3D object detection data (`label_2`, `velodyne`, `calib`) under `data/`, then extract object point clouds and generate scene-grouped train/val/test splits:

```bash
python scripts/prepare_dataset.py --data-dir data
```

### 2. Run Experiments

Run all 12 progressive IMP trajectories:

```bash
python scripts/run_experiment.py --device cuda
```

Or run a single trajectory / pipeline dry run:

```bash
python scripts/run_experiment.py --trajectory traj_d100_seed42 --dry-run
```

### 3. Statistical Evaluation

Generate the Two-Way ANOVA, Tukey HSD, and TOST report from `outputs/results.csv`:

```bash
python scripts/evaluate.py --results outputs/results.csv --output outputs/statistical_report.md
```

To run the full experiment suite followed by statistical evaluation:

```bash
bash scripts/run_all_experiments.sh
```

### 4. Launch 3D Evaluation Studio (Optional)

Build the checkpoint manifest and start the local FastAPI studio (requires `fastapi` and `uvicorn`):

```bash
python scripts/build_manifest.py
python scripts/run_demo.py
```

### 5. Run Tests

```bash
pytest
```
