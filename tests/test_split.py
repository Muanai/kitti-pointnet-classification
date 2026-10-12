import os
import unittest
import tempfile
import numpy as np
from data.split import create_stratified_split, load_split, create_scene_grouped_split


class TestSplit(unittest.TestCase):

    def test_create_stratified_split(self):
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
            self.assertEqual(len(train_files), int(0.8 * total_samples))  # 128
            self.assertEqual(len(test_files), int(0.2 * total_samples))   # 32

            train_txt = os.path.join(split_dir, 'train.txt')
            test_txt = os.path.join(split_dir, 'test.txt')
            self.assertTrue(os.path.exists(train_txt))
            self.assertTrue(os.path.exists(test_txt))

            # Verify load_split
            loaded_train = load_split(train_txt)
            self.assertEqual(len(loaded_train), 128)

            labels = [lbl for _, lbl in loaded_train]
            self.assertEqual(labels.count(0), 80)
            self.assertEqual(labels.count(1), 32)
            self.assertEqual(labels.count(2), 16)

    def test_create_scene_grouped_split_no_scene_leakage(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = os.path.join(tmp_dir, "processed")
            split_dir = os.path.join(tmp_dir, "splits")
            for cls in ["Car", "Pedestrian", "Cyclist"]:
                os.makedirs(os.path.join(data_dir, cls), exist_ok=True)
                # Create objects belonging to scenes 000000, 000001, ..., 000009
                for scene_idx in range(10):
                    for obj_idx in range(2):
                        p = os.path.join(data_dir, cls, f"{scene_idx:06d}_{obj_idx}.npy")
                        np.save(p, np.zeros((20, 3)))

            train, val, test = create_scene_grouped_split(
                data_dir=data_dir,
                output_dir=split_dir,
                train_count=6,
                val_count=2,
                seed=42,
            )

            def extract_scenes(records):
                return {os.path.basename(r[0]).split("_")[0] for r in records}

            train_scenes = extract_scenes(train)
            val_scenes = extract_scenes(val)
            test_scenes = extract_scenes(test)

            self.assertTrue(train_scenes.isdisjoint(val_scenes))
            self.assertTrue(train_scenes.isdisjoint(test_scenes))
            self.assertTrue(val_scenes.isdisjoint(test_scenes))
            self.assertTrue(os.path.exists(os.path.join(split_dir, "train.txt")))
            self.assertTrue(os.path.exists(os.path.join(split_dir, "val.txt")))
            self.assertTrue(os.path.exists(os.path.join(split_dir, "test.txt")))


if __name__ == "__main__":
    unittest.main()
