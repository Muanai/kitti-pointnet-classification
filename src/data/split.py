import os
import glob
import random
from typing import List, Tuple

DEFAULT_CLASSES = ["Car", "Pedestrian", "Cyclist"]


def create_stratified_split(
    data_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
    classes: List[str] = None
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
