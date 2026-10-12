import os
import sys
import unittest
import tempfile
import numpy as np

# Ensure src directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from data.preprocess import (
    resolve_kitti_paths,
    parse_calib,
    parse_labels,
    extract_object_points,
    sample_points,
    process_dataset,
)


class TestPrepareDataset(unittest.TestCase):

    def test_resolve_kitti_paths_official_structure(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            label_dir = os.path.join(tmp_dir, "data_object_label_2", "training", "label_2")
            velo_dir = os.path.join(tmp_dir, "data_object_velodyne", "training", "velodyne")
            calib_dir = os.path.join(tmp_dir, "data_object_calib", "training", "calib")
            os.makedirs(label_dir)
            os.makedirs(velo_dir)
            os.makedirs(calib_dir)

            l, v, c = resolve_kitti_paths(tmp_dir)
            self.assertEqual(l, label_dir)
            self.assertEqual(v, velo_dir)
            self.assertEqual(c, calib_dir)

    def test_resolve_kitti_paths_flat_fallback(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            label_dir = os.path.join(tmp_dir, "label_2")
            velo_dir = os.path.join(tmp_dir, "velodyne")
            calib_dir = os.path.join(tmp_dir, "calib")
            os.makedirs(label_dir)
            os.makedirs(velo_dir)
            os.makedirs(calib_dir)

            l, v, c = resolve_kitti_paths(tmp_dir)
            self.assertEqual(l, label_dir)
            self.assertEqual(v, velo_dir)
            self.assertEqual(c, calib_dir)

    def test_resolve_kitti_paths_missing_raises_error(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(FileNotFoundError):
                resolve_kitti_paths(tmp_dir)

    def test_parse_calib_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Create mock calib
            calib_file = os.path.join(tmp_dir, "000000.txt")
            with open(calib_file, "w") as f:
                f.write("R0_rect: 1 0 0 0 1 0 0 0 1\n")
                f.write("Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n")

            Tr, R0 = parse_calib(calib_file)
            self.assertEqual(Tr.shape, (4, 4))
            self.assertEqual(R0.shape, (4, 4))
            self.assertTrue(np.allclose(Tr, np.eye(4)))
            self.assertTrue(np.allclose(R0, np.eye(4)))

            # Create mock label
            label_file = os.path.join(tmp_dir, "000000_lbl.txt")
            with open(label_file, "w") as f:
                f.write("Car 0.00 0 -1.57 500 150 600 200 1.6 1.8 4.2 0.0 1.0 10.0 0.0\n")
                f.write("DontCare -1 -1 -10 500 150 600 200 -1 -1 -1 -1000 -1000 -1000 -10\n")

            objects = parse_labels(label_file)
            self.assertEqual(len(objects), 1)
            car = objects[0]
            self.assertEqual(car["type"], "Car")
            self.assertEqual(car["h"], 1.6)
            self.assertEqual(car["w"], 1.8)
            self.assertEqual(car["l"], 4.2)
            self.assertTrue(np.allclose(car["t"], [0.0, 1.0, 10.0]))
            self.assertEqual(car["ry"], 0.0)

    def test_extract_object_points_bounding_box(self):
        # Identity transform (LiDAR frame == Camera frame)
        Tr = np.eye(4)
        R0 = np.eye(4)

        # Object at bottom center t = [0, 1.0, 10.0], h=2.0, w=2.0, l=4.0
        obj = {
            "type": "Car",
            "h": 2.0,
            "w": 2.0,
            "l": 4.0,
            "t": np.array([0.0, 1.0, 10.0]),
            "ry": 0.0,
        }

        # Points: one inside the box, one outside (too far x), one outside (too far y)
        pts = np.array([
            [0.0, 0.5, 10.0, 0.5],   # Inside (centered: x=0, y=-0.5, z=0)
            [2.5, 0.5, 10.0, 0.5],   # Outside x
            [0.0, 2.5, 10.0, 0.5],   # Outside y (y > 0 relative to bottom)
        ], dtype=np.float32)

        extracted = extract_object_points(pts, obj, Tr, R0)
        self.assertEqual(extracted.shape[0], 1)
        self.assertTrue(np.isclose(extracted[0, 0], 0.0))
        self.assertTrue(np.isclose(extracted[0, 1], 0.5))
        self.assertTrue(np.isclose(extracted[0, 2], 0.0))

    def test_sample_points(self):
        # Few points (< 1024) -> sample with replacement
        pts = np.random.randn(10, 3).astype(np.float32)
        sampled = sample_points(pts, num_points=1024)
        self.assertEqual(sampled.shape, (1024, 3))

        # Many points (> 1024) -> sample without replacement
        pts_many = np.random.randn(2000, 3).astype(np.float32)
        sampled_many = sample_points(pts_many, num_points=1024)
        self.assertEqual(sampled_many.shape, (1024, 3))

        # Empty points
        sampled_empty = sample_points(np.zeros((0, 3), dtype=np.float32), num_points=1024)
        self.assertEqual(sampled_empty.shape, (1024, 3))

    def test_process_dataset_end_to_end_mock(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = os.path.join(tmp_dir, "raw")
            out_dir = os.path.join(tmp_dir, "processed")
            split_dir = os.path.join(tmp_dir, "splits")

            # Create KITTI 3-folder structure
            label_dir = os.path.join(raw_dir, "data_object_label_2", "training", "label_2")
            velo_dir = os.path.join(raw_dir, "data_object_velodyne", "training", "velodyne")
            calib_dir = os.path.join(raw_dir, "data_object_calib", "training", "calib")
            os.makedirs(label_dir)
            os.makedirs(velo_dir)
            os.makedirs(calib_dir)

            # Scene 000000
            with open(os.path.join(calib_dir, "000000.txt"), "w") as f:
                f.write("R0_rect: 1 0 0 0 1 0 0 0 1\n")
                f.write("Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n")

            with open(os.path.join(label_dir, "000000.txt"), "w") as f:
                f.write("Car 0.00 0 0.0 500 150 600 200 2.0 2.0 4.0 0.0 1.0 10.0 0.0\n")

            # 50 LiDAR points inside the car box
            velo_pts = np.zeros((50, 4), dtype=np.float32)
            velo_pts[:, 0] = np.random.uniform(-0.5, 0.5, 50)
            velo_pts[:, 1] = np.random.uniform(0.0, 0.8, 50)
            velo_pts[:, 2] = np.random.uniform(9.0, 11.0, 50)
            velo_pts[:, 3] = 0.5
            velo_pts.tofile(os.path.join(velo_dir, "000000.bin"))

            summary = process_dataset(
                base_data_dir=raw_dir,
                output_dir=out_dir,
                split_dir=split_dir,
                target_classes=["Car", "Pedestrian", "Cyclist"],
                min_points=16,
                seed=42,
            )

            self.assertEqual(summary["Car"], 1)
            self.assertEqual(summary["Pedestrian"], 0)
            self.assertEqual(summary["Cyclist"], 0)

            # Check saved .npy file has raw extracted shape (50, 3), NOT (1024, 3)
            npy_path = os.path.join(out_dir, "Car", "000000_0.npy")
            self.assertTrue(os.path.exists(npy_path))
            arr = np.load(npy_path)
            self.assertEqual(arr.shape, (50, 3))

            # Check scene-grouped split files
            train_file = os.path.join(split_dir, "train.txt")
            val_file = os.path.join(split_dir, "val.txt")
            test_file = os.path.join(split_dir, "test.txt")
            self.assertTrue(os.path.exists(train_file))
            self.assertTrue(os.path.exists(val_file))
            self.assertTrue(os.path.exists(test_file))

    def test_process_dataset_filters_below_min_points_and_saves_raw_shape(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = os.path.join(tmp_dir, "raw")
            out_dir = os.path.join(tmp_dir, "processed")
            split_dir = os.path.join(tmp_dir, "splits")
            label_dir = os.path.join(raw_dir, "data_object_label_2", "training", "label_2")
            velo_dir = os.path.join(raw_dir, "data_object_velodyne", "training", "velodyne")
            calib_dir = os.path.join(raw_dir, "data_object_calib", "training", "calib")
            os.makedirs(label_dir); os.makedirs(velo_dir); os.makedirs(calib_dir)

            with open(os.path.join(calib_dir, "000000.txt"), "w") as f:
                f.write("R0_rect: 1 0 0 0 1 0 0 0 1\nTr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n")

            with open(os.path.join(label_dir, "000000.txt"), "w") as f:
                f.write("Car 0.00 0 0.0 500 150 600 200 2.0 2.0 4.0 0.0 1.0 10.0 0.0\n")
                f.write("Pedestrian 0.00 0 0.0 100 50 200 100 1.8 0.8 0.8 5.0 1.0 10.0 0.0\n")

            velo_pts = np.zeros((35, 4), dtype=np.float32)
            # 10 pts inside car (< 16 cutoff)
            velo_pts[:10, 0] = np.random.uniform(-0.5, 0.5, 10)
            velo_pts[:10, 1] = np.random.uniform(0.0, 0.8, 10)
            velo_pts[:10, 2] = np.random.uniform(9.0, 11.0, 10)
            # 25 pts inside ped (>= 16 cutoff)
            velo_pts[10:, 0] = np.random.uniform(4.7, 5.3, 25)
            velo_pts[10:, 1] = np.random.uniform(0.2, 0.8, 25)
            velo_pts[10:, 2] = np.random.uniform(9.7, 10.3, 25)
            velo_pts.tofile(os.path.join(velo_dir, "000000.bin"))

            summary = process_dataset(
                base_data_dir=raw_dir,
                output_dir=out_dir,
                split_dir=split_dir,
                target_classes=["Car", "Pedestrian", "Cyclist"],
                min_points=16,
            )

            # Car must be skipped (< 16 points)
            self.assertEqual(summary["Car"], 0)
            # Pedestrian must be extracted with exact shape (25, 3), NOT padded to 1024
            self.assertEqual(summary["Pedestrian"], 1)
            ped_file = os.path.join(out_dir, "Pedestrian", "000000_1.npy")
            self.assertTrue(os.path.exists(ped_file))
            arr = np.load(ped_file)
            self.assertEqual(arr.shape, (25, 3))


if __name__ == "__main__":
    unittest.main()
