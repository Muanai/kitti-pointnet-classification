import os
import tempfile
import numpy as np
from pointnet_thesis.data.split import create_stratified_split, load_split


def test_create_stratified_split():
    with tempfile.TemporaryDirectory() as tmp_dir:
        classes = ['Car', 'Pedestrian', 'Cyclist']
        counts = {'Car': 100, 'Pedestrian': 40, 'Cyclist': 20}
        for cls, count in counts.items():
            cls_path = os.path.join(tmp_dir, cls)
            os.makedirs(cls_path, exist_ok=True)
            for i in range(count):
                np.save(os.path.join(cls_path, f"{cls}_{i}.npy"), np.zeros((10, 3)))

        split_dir = os.path.join(tmp_dir, 'splits')
        train_files, test_files = create_stratified_split(
            data_dir=tmp_dir,
            output_dir=split_dir,
            train_ratio=0.8,
            seed=42
        )

        total_samples = sum(counts.values())  # 160
        assert len(train_files) == int(0.8 * total_samples)  # 128
        assert len(test_files) == int(0.2 * total_samples)   # 32

        train_txt = os.path.join(split_dir, 'train.txt')
        test_txt = os.path.join(split_dir, 'test.txt')
        assert os.path.exists(train_txt)
        assert os.path.exists(test_txt)

        # Verify load_split
        loaded_train = load_split(train_txt)
        assert len(loaded_train) == 128

        # Check stratification proportions in train set
        # Car: 100 * 0.8 = 80
        # Ped: 40 * 0.8 = 32
        # Cyc: 20 * 0.8 = 16
        labels = [lbl for _, lbl in loaded_train]
        assert labels.count(0) == 80
        assert labels.count(1) == 32
        assert labels.count(2) == 16
