"""
KITTI 3D Object Detection Dataset Extraction Script.
Extracts 3D object bounding boxes from raw Velodyne LiDAR (.bin), calibration (.txt),
and label files (.txt), converting them to centered unit-sphere point clouds (.npy).
"""

import os
import glob
import numpy as np


def load_velodyne(bin_path: str) -> np.ndarray:
    scan = np.fromfile(bin_path, dtype=np.float32)
    return scan.reshape((-1, 4))


def parse_calib(calib_path: str):
    with open(calib_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    calib = {}
    for line in lines:
        if line.strip():
            key, val = line.split(":", 1)
            calib[key.strip()] = np.array([float(x) for x in val.split()])
    Tr = np.eye(4)
    Tr[:3, :4] = calib["Tr_velo_to_cam"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = calib["R0_rect"].reshape(3, 3)
    return Tr, R0


def parse_labels(label_path: str):
    objects = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            d = line.split()
            if d[0] != "DontCare":
                objects.append({
                    "type": d[0],
                    "h": float(d[8]),
                    "w": float(d[9]),
                    "l": float(d[10]),
                    "t": np.array([float(d[11]), float(d[12]), float(d[13])]),
                    "ry": float(d[14]),
                })
    return objects


def extract_object_points(points: np.ndarray, obj: dict, Tr: np.ndarray, R0: np.ndarray) -> np.ndarray:
    pts_homo = np.hstack((points[:, :3], np.ones((points.shape[0], 1))))
    pts_cam = np.dot(pts_homo, Tr.T)
    pts_rect = np.dot(pts_cam, R0.T)[:, :3]
    pts_centered = pts_rect - obj["t"]
    cos_ry = np.cos(-obj["ry"])
    sin_ry = np.sin(-obj["ry"])
    R = np.array([
        [cos_ry, 0, sin_ry],
        [0, 1, 0],
        [-sin_ry, 0, cos_ry],
    ])
    pts_local = np.dot(pts_centered, R.T)
    l, h, w = obj["l"], obj["h"], obj["w"]
    mask = (
        (pts_local[:, 0] >= -l / 2) & (pts_local[:, 0] <= l / 2) &
        (pts_local[:, 1] >= -h) & (pts_local[:, 1] <= 0) &
        (pts_local[:, 2] >= -w / 2) & (pts_local[:, 2] <= w / 2)
    )
    return points[mask]


def sample_points(points: np.ndarray, num_points: int = 1024) -> np.ndarray:
    num_current = points.shape[0]
    if num_current == 0:
        return np.zeros((num_points, 3), dtype=np.float32)
    if num_current < num_points:
        indices = np.random.choice(num_current, num_points, replace=True)
    else:
        indices = np.random.choice(num_current, num_points, replace=False)
    return points[indices, :3]


def process_all_data(subset_dir: str, output_dir: str, target_classes: list):
    for cls in target_classes:
        os.makedirs(os.path.join(output_dir, cls), exist_ok=True)

    label_files = glob.glob(os.path.join(subset_dir, "label_2", "*.txt"))
    print(f"Processing {len(label_files)} scene label files...")

    for label_path in label_files:
        base_name = os.path.basename(label_path).replace(".txt", "")
        velo_path = os.path.join(subset_dir, "velodyne", f"{base_name}.bin")
        calib_path = os.path.join(subset_dir, "calib", f"{base_name}.txt")

        if not os.path.exists(velo_path) or not os.path.exists(calib_path):
            continue

        points = load_velodyne(velo_path)
        Tr, R0 = parse_calib(calib_path)
        objects = parse_labels(label_path)

        for idx, obj in enumerate(objects):
            if obj["type"] not in target_classes:
                continue

            obj_points = extract_object_points(points, obj, Tr, R0)
            sampled_points = sample_points(obj_points, 1024)

            out_name = f"{base_name}_{idx}.npy"
            out_path = os.path.join(output_dir, obj["type"], out_name)
            np.save(out_path, sampled_points)
    print("Dataset extraction completed. Saved to:", output_dir)


if __name__ == "__main__":
    target = ["Car", "Pedestrian", "Cyclist"]
    process_all_data("data/raw/kitti", "data/processed", target)
