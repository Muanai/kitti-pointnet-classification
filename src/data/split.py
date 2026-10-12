import os
import glob
import random
from typing import List, Tuple, Optional

DEFAULT_CLASSES = ["Car", "Pedestrian", "Cyclist"]


def create_stratified_split(
    data_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
    classes: Optional[List[str]] = None
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """
    Split object-level .npy files into deterministic, stratified train (80%)
    and test (20%) sets, preserving the natural class proportions.

    Args:
        data_dir: Root directory containing class subdirectories with .npy files.
        output_dir: Directory where train.txt and test.txt will be saved.
        train_ratio: Proportion of samples assigned to training set (default: 0.8).
        seed: Random seed for deterministic reproducibility.
        classes: List of class folder names. Defaults to ['Car', 'Pedestrian', 'Cyclist'].

    Returns:
        Tuple of (train_records, test_records), where each record is (relative_path, class_idx).
    """
    if classes is None:
        classes = DEFAULT_CLASSES

    rng = random.Random(seed)
    train_records: List[Tuple[str, int]] = []
    test_records: List[Tuple[str, int]] = []

    os.makedirs(output_dir, exist_ok=True)

    for class_idx, class_name in enumerate(classes):
        class_folder = os.path.join(data_dir, class_name)
        pattern = os.path.join(class_folder, "*.npy")
        files = glob.glob(pattern)
        files.sort()  # Sort to guarantee OS-agnostic ordering before shuffle

        rng.shuffle(files)

        num_train = int(len(files) * train_ratio)
        train_files = files[:num_train]
        test_files = files[num_train:]

        for f in train_files:
            rel_path = os.path.relpath(f, data_dir).replace("\\", "/")
            train_records.append((rel_path, class_idx))

        for f in test_files:
            rel_path = os.path.relpath(f, data_dir).replace("\\", "/")
            test_records.append((rel_path, class_idx))

    # Save to disk
    train_txt_path = os.path.join(output_dir, "train.txt")
    test_txt_path = os.path.join(output_dir, "test.txt")

    with open(train_txt_path, "w", encoding="utf-8") as f:
        for rel_path, class_idx in train_records:
            f.write(f"{rel_path},{class_idx}\n")

    with open(test_txt_path, "w", encoding="utf-8") as f:
        for rel_path, class_idx in test_records:
            f.write(f"{rel_path},{class_idx}\n")

    return train_records, test_records


def create_scene_grouped_split(
    data_dir: str,
    output_dir: str,
    train_count: int = 3712,
    val_count: int = 769,
    seed: int = 42,
    classes: Optional[List[str]] = None,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]], List[Tuple[str, int]]]:
    """
    Partition object-level .npy files by KITTI scene ID into canonical
    Train, Validation, and Test sets.

    Guarantees that all objects extracted from the same LiDAR scene/frame
    reside exclusively in one partition, eliminating spatial and temporal
    leakage across adjacent frames.

    Args:
        data_dir: Root directory containing class subdirectories with .npy files.
        output_dir: Directory where train.txt, val.txt, and test.txt will be saved.
        train_count: Number of unique scene IDs allocated to Train (default: 3712).
        val_count: Number of unique scene IDs allocated to Val (default: 769).
        seed: Random seed for deterministic reproducibility.
        classes: List of class folder names. Defaults to ['Car', 'Pedestrian', 'Cyclist'].

    Returns:
        Tuple of (train_records, val_records, test_records), each containing (relative_path, class_idx).
    """
    if classes is None:
        classes = DEFAULT_CLASSES

    os.makedirs(output_dir, exist_ok=True)

    # 1. Discover all object files and their originating scene IDs
    file_entries: List[Tuple[str, str, int]] = []  # (scene_id, rel_path, class_idx)
    all_scenes = set()

    for class_idx, class_name in enumerate(classes):
        class_folder = os.path.join(data_dir, class_name)
        pattern = os.path.join(class_folder, "*.npy")
        files = glob.glob(pattern)
        files.sort()

        for f in files:
            filename = os.path.basename(f)
            # Expect format: {scene_id}_{obj_idx}.npy, e.g., 000123_0.npy
            scene_id = filename.split("_")[0]
            all_scenes.add(scene_id)
            rel_path = os.path.relpath(f, data_dir).replace("\\", "/")
            file_entries.append((scene_id, rel_path, class_idx))

    # 2. Partition scene IDs deterministically
    sorted_scenes = sorted(list(all_scenes))
    rng = random.Random(seed)
    rng.shuffle(sorted_scenes)

    train_scenes = set(sorted_scenes[:train_count])
    val_scenes = set(sorted_scenes[train_count:train_count + val_count])
    test_scenes = set(sorted_scenes[train_count + val_count:])

    # 3. Allocate object records to respective partitions
    train_records: List[Tuple[str, int]] = []
    val_records: List[Tuple[str, int]] = []
    test_records: List[Tuple[str, int]] = []

    for scene_id, rel_path, class_idx in file_entries:
        if scene_id in train_scenes:
            train_records.append((rel_path, class_idx))
        elif scene_id in val_scenes:
            val_records.append((rel_path, class_idx))
        elif scene_id in test_scenes:
            test_records.append((rel_path, class_idx))

    # Sort deterministically
    train_records.sort(key=lambda x: x[0])
    val_records.sort(key=lambda x: x[0])
    test_records.sort(key=lambda x: x[0])

    # 4. Save manifest files
    manifests = [
        ("train.txt", train_records),
        ("val.txt", val_records),
        ("test.txt", test_records),
    ]

    for fname, records in manifests:
        out_path = os.path.join(output_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            for rel_path, class_idx in records:
                f.write(f"{rel_path},{class_idx}\n")

    return train_records, val_records, test_records


def load_split(split_file: str) -> List[Tuple[str, int]]:
    """
    Read a manifest split file and return list of (relative_path, class_idx).
    """
    records: List[Tuple[str, int]] = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) == 2:
                records.append((parts[0].strip(), int(parts[1].strip())))
    return records
