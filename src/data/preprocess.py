"""
KITTI 3D Object Detection Dataset Preprocessing & Extraction Module.

Extracts isolated 3D object point clouds from official KITTI raw data:
- Calibration files (.txt)
- Velodyne LiDAR point clouds (.bin)
- 3D bounding box annotations (.txt)

Converts objects to canonical, centered 3D point clouds (.npy, N=1024),
and automatically creates stratified 80:20 train/test split manifests.
"""

import os
import glob
import argparse
from typing import Dict, List, Tuple, Optional
import numpy as np

from .split import create_stratified_split, create_scene_grouped_split


def resolve_kitti_paths(
    base_data_dir: str,
    label_dir: Optional[str] = None,
    velo_dir: Optional[str] = None,
    calib_dir: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Resolve and validate directory paths for KITTI labels, velodyne, and calib.
    Automatically detects the official KITTI 3-folder structure or flat fallback.
    """
    # 1. Check explicit custom paths
    if label_dir and velo_dir and calib_dir:
        if not os.path.isdir(label_dir):
            raise FileNotFoundError(f"Label directory not found: {label_dir}")
        if not os.path.isdir(velo_dir):
            raise FileNotFoundError(f"Velodyne directory not found: {velo_dir}")
        if not os.path.isdir(calib_dir):
            raise FileNotFoundError(f"Calib directory not found: {calib_dir}")
        return label_dir, velo_dir, calib_dir

    # 2. Check official 3-folder structure
    cand_label_official = os.path.join(base_data_dir, "data_object_label_2", "training", "label_2")
    cand_velo_official = os.path.join(base_data_dir, "data_object_velodyne", "training", "velodyne")
    cand_calib_official = os.path.join(base_data_dir, "data_object_calib", "training", "calib")

    if (
        os.path.isdir(cand_label_official)
        and os.path.isdir(cand_velo_official)
        and os.path.isdir(cand_calib_official)
    ):
        return cand_label_official, cand_velo_official, cand_calib_official

    # 3. Check training/ subfolder structure
    cand_label_train = os.path.join(base_data_dir, "training", "label_2")
    cand_velo_train = os.path.join(base_data_dir, "training", "velodyne")
    cand_calib_train = os.path.join(base_data_dir, "training", "calib")

    if (
        os.path.isdir(cand_label_train)
        and os.path.isdir(cand_velo_train)
        and os.path.isdir(cand_calib_train)
    ):
        return cand_label_train, cand_velo_train, cand_calib_train

    # 4. Check flat directory structure
    cand_label_flat = os.path.join(base_data_dir, "label_2")
    cand_velo_flat = os.path.join(base_data_dir, "velodyne")
    cand_calib_flat = os.path.join(base_data_dir, "calib")

    if (
        os.path.isdir(cand_label_flat)
        and os.path.isdir(cand_velo_flat)
        and os.path.isdir(cand_calib_flat)
    ):
        return cand_label_flat, cand_velo_flat, cand_calib_flat

    raise FileNotFoundError(
        f"Could not locate KITTI dataset structure under '{base_data_dir}'.\n"
        f"Expected either:\n"
        f"  1. Official structure: {cand_label_official}, {cand_velo_official}, {cand_calib_official}\n"
        f"  2. Merged training structure: {cand_label_train}, ...\n"
        f"  3. Flat structure: {cand_label_flat}, ...\n"
        f"Please verify data directory or supply explicit --label-dir, --velo-dir, and --calib-dir."
    )


def load_velodyne(bin_path: str) -> np.ndarray:
    """Load Velodyne binary point cloud (N, 4) with [x, y, z, intensity]."""
    scan = np.fromfile(bin_path, dtype=np.float32)
    return scan.reshape((-1, 4))


def parse_calib(calib_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse calibration file to get 4x4 Tr_velo_to_cam and 4x4 R0_rect."""
    with open(calib_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    calib = {}
    for line in lines:
        if line.strip():
            key, val = line.split(":", 1)
            calib[key.strip()] = np.array([float(x) for x in val.split()])
    Tr = np.eye(4, dtype=np.float32)
    Tr[:3, :4] = calib["Tr_velo_to_cam"].reshape(3, 4)
    R0 = np.eye(4, dtype=np.float32)
    R0[:3, :3] = calib["R0_rect"].reshape(3, 3)
    return Tr, R0


def parse_labels(label_path: str) -> List[Dict]:
    """Parse KITTI 3D bounding box label file, filtering out DontCare."""
    objects = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            d = line.split()
            if not d or d[0] == "DontCare":
                continue
            objects.append({
                "type": d[0],
                "h": float(d[8]),
                "w": float(d[9]),
                "l": float(d[10]),
                "t": np.array([float(d[11]), float(d[12]), float(d[13])], dtype=np.float32),
                "ry": float(d[14]),
            })
    return objects


def extract_object_points(
    points: np.ndarray,
    obj: dict,
    Tr: np.ndarray,
    R0: np.ndarray,
) -> np.ndarray:
    """
    Extract 3D points inside the annotated 3D bounding box,
    canonicalized and centered in the object-centric frame:
      - x: lateral (width w, in [-w/2, w/2])
      - y: vertical (height h, shifted to [-h/2, h/2])
      - z: longitudinal (length l, in [-l/2, l/2])
    """
    # 1. Project points from Velodyne coordinates to Rectified Camera coordinates
    pts_homo = np.hstack((points[:, :3], np.ones((points.shape[0], 1), dtype=np.float32)))
    pts_cam = np.dot(pts_homo, Tr.T)
    pts_rect = np.dot(pts_cam, R0.T)[:, :3]

    # 2. Translate by bottom-center t = [x, y, z]
    pts_centered = pts_rect - obj["t"]

    # 3. Rotate around Y-axis by -ry to align with object canonical heading
    cos_ry = np.cos(-obj["ry"])
    sin_ry = np.sin(-obj["ry"])
    R = np.array([
        [cos_ry, 0.0, sin_ry],
        [0.0, 1.0, 0.0],
        [-sin_ry, 0.0, cos_ry],
    ], dtype=np.float32)
    pts_local = np.dot(pts_centered, R.T)

    # 4. Filter points within 3D bounding box bounds:
    # Camera frame: x is lateral (width w), y is vertical (height h), z is longitudinal (length l).
    # Bottom face is at y=0, top face is at y=-h.
    w, h, l = obj["w"], obj["h"], obj["l"]
    mask = (
        (pts_local[:, 0] >= -w / 2.0) & (pts_local[:, 0] <= w / 2.0) &
        (pts_local[:, 1] >= -h) & (pts_local[:, 1] <= 0.0) &
        (pts_local[:, 2] >= -l / 2.0) & (pts_local[:, 2] <= l / 2.0)
    )

    extracted = pts_local[mask, :3].copy()
    if extracted.shape[0] > 0:
        # Shift Y so bounding box geometric center is at y = 0
        extracted[:, 1] += h / 2.0

    return extracted


def sample_points(points: np.ndarray, num_points: int = 1024) -> np.ndarray:
    """Resample extracted points to target num_points."""
    num_current = points.shape[0]
    if num_current == 0:
        return np.zeros((num_points, 3), dtype=np.float32)
    if num_current < num_points:
        indices = np.random.choice(num_current, num_points, replace=True)
    else:
        indices = np.random.choice(num_current, num_points, replace=False)
    return points[indices, :3].astype(np.float32)


def process_dataset(
    base_data_dir: str = "data",
    label_dir: Optional[str] = None,
    velo_dir: Optional[str] = None,
    calib_dir: Optional[str] = None,
    output_dir: str = "data/processed",
    split_dir: str = "data/splits",
    target_classes: Optional[List[str]] = None,
    min_points: int = 16,
    num_points: Optional[int] = None,
    train_count: int = 3712,
    val_count: int = 769,
    seed: int = 42,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    """
    Process raw KITTI dataset scenes, extract object point clouds,
    save them to output_dir with raw physical shape (N_raw, 3),
    and generate canonical scene-level split manifests (train/val/test).
    """
    if target_classes is None:
        target_classes = ["Car", "Pedestrian", "Cyclist"]

    # 1. Resolve dataset paths
    lbl_dir, vl_dir, clb_dir = resolve_kitti_paths(
        base_data_dir=base_data_dir,
        label_dir=label_dir,
        velo_dir=velo_dir,
        calib_dir=calib_dir,
    )
    print(f"[PrepareDataset] Resolved KITTI Directories:")
    print(f"  Labels:   {lbl_dir}")
    print(f"  Velodyne: {vl_dir}")
    print(f"  Calib:    {clb_dir}")

    for cls in target_classes:
        os.makedirs(os.path.join(output_dir, cls), exist_ok=True)

    # 2. Gather scene files
    label_files = sorted(glob.glob(os.path.join(lbl_dir, "*.txt")))
    if limit is not None and limit > 0:
        label_files = label_files[:limit]

    print(f"[PrepareDataset] Processing {len(label_files)} scene label files...")

    class_counts = {cls: 0 for cls in target_classes}
    skipped_sparse = 0

    for idx_scene, label_path in enumerate(label_files):
        base_name = os.path.splitext(os.path.basename(label_path))[0]
        velo_path = os.path.join(vl_dir, f"{base_name}.bin")
        calib_path = os.path.join(clb_dir, f"{base_name}.txt")

        if not os.path.exists(velo_path) or not os.path.exists(calib_path):
            continue

        points = load_velodyne(velo_path)
        Tr, R0 = parse_calib(calib_path)
        objects = parse_labels(label_path)

        for obj_idx, obj in enumerate(objects):
            cls_name = obj["type"]
            if cls_name not in target_classes:
                continue

            obj_points = extract_object_points(points, obj, Tr, R0)
            if obj_points.shape[0] < min_points:
                skipped_sparse += 1
                continue

            # Save raw point coordinates without artificial duplication
            if num_points is not None:
                saved_points = sample_points(obj_points, num_points=num_points)
            else:
                saved_points = obj_points[:, :3].astype(np.float32)

            out_filename = f"{base_name}_{obj_idx}.npy"
            out_filepath = os.path.join(output_dir, cls_name, out_filename)
            np.save(out_filepath, saved_points)
            class_counts[cls_name] += 1

        if (idx_scene + 1) % 500 == 0 or (idx_scene + 1) == len(label_files):
            print(f"  [{idx_scene + 1}/{len(label_files)}] Extracted objects: {class_counts}")

    print("\n[PrepareDataset] Extraction Summary:")
    for cls, count in class_counts.items():
        print(f"  - {cls}: {count} objects")
    print(f"  - Skipped sparse objects (< {min_points} pts): {skipped_sparse}")
    print(f"  - Output directory: {output_dir}")

    # 3. Create canonical scene-grouped train/val/test split
    total_extracted = sum(class_counts.values())
    if total_extracted > 0:
        print(f"\n[PrepareDataset] Creating canonical scene-grouped split in '{split_dir}'...")
        train_records, val_records, test_records = create_scene_grouped_split(
            data_dir=output_dir,
            output_dir=split_dir,
            train_count=train_count,
            val_count=val_count,
            seed=seed,
            classes=target_classes,
        )
        print(f"  - Training samples:   {len(train_records)}")
        print(f"  - Validation samples: {len(val_records)}")
        print(f"  - Testing samples:    {len(test_records)}")
        print(f"  - Splits saved in '{split_dir}': train.txt, val.txt, test.txt")
    else:
        print("[PrepareDataset WARNING] No objects were extracted. Split manifest not created.")

    return class_counts


def main():
    parser = argparse.ArgumentParser(description="KITTI 3D Object Point Cloud Extraction & Split Generator")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory containing KITTI folders")
    parser.add_argument("--label-dir", type=str, default=None, help="Explicit label_2 directory (optional)")
    parser.add_argument("--velo-dir", type=str, default=None, help="Explicit velodyne directory (optional)")
    parser.add_argument("--calib-dir", type=str, default=None, help="Explicit calib directory (optional)")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory for .npy object point clouds")
    parser.add_argument("--split-dir", type=str, default="data/splits", help="Output directory for train.txt / val.txt / test.txt")
    parser.add_argument("--min-points", type=int, default=16, help="Minimum points threshold to keep object bounding box (default: 16)")
    parser.add_argument("--num-points", type=int, default=None, help="Fixed point cloud resolution N if resampling desired (default: None, raw shape)")
    parser.add_argument("--train-count", type=int, default=3712, help="Number of train scenes (default: 3712)")
    parser.add_argument("--val-count", type=int, default=769, help="Number of val scenes (default: 769)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of scenes to process (for debugging/smoke test)")

    args = parser.parse_args()

    process_dataset(
        base_data_dir=args.data_dir,
        label_dir=args.label_dir,
        velo_dir=args.velo_dir,
        calib_dir=args.calib_dir,
        output_dir=args.output_dir,
        split_dir=args.split_dir,
        min_points=args.min_points,
        num_points=args.num_points,
        train_count=args.train_count,
        val_count=args.val_count,
        seed=args.seed,
        limit=args.limit,
    )

