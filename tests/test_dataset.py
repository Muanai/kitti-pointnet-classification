import os
import unittest
import tempfile
import numpy as np
from data.dataset import KittiPointDataset


class TestDataset(unittest.TestCase):

    def test_kitti_point_dataset_percentage_sampling(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cls_dir = os.path.join(tmp_dir, 'Car')
            os.makedirs(cls_dir, exist_ok=True)
            sample_path = os.path.join(cls_dir, 'sample_0.npy')

            # Sample with 100 raw points
            raw_pts = np.random.randn(100, 3).astype(np.float32)
            np.save(sample_path, raw_pts)

            split_file = os.path.join(tmp_dir, 'train.txt')
            with open(split_file, 'w') as f:
                f.write("Car/sample_0.npy,0\n")

            # 1. Full density r = 1.0 (100 points)
            ds100 = KittiPointDataset(split_file=split_file, data_dir=tmp_dir, sampling_ratio=1.0)
            pts, label = ds100[0]
            self.assertEqual(pts.shape, (3, 100))
            self.assertEqual(int(label), 0)

            # 2. Degraded density r = 0.5 (50 points)
            ds50 = KittiPointDataset(split_file=split_file, data_dir=tmp_dir, sampling_ratio=0.5)
            pts50, _ = ds50[0]
            self.assertEqual(pts50.shape, (3, 50))

            # 3. Degraded density r = 0.25 (25 points)
            ds25 = KittiPointDataset(split_file=split_file, data_dir=tmp_dir, sampling_ratio=0.25)
            pts25, _ = ds25[0]
            self.assertEqual(pts25.shape, (3, 25))

            # 4. Degraded density r = 0.125 (100 * 0.125 = 12.5 -> ceil = 13, but floor is N_min=16)
            ds12 = KittiPointDataset(split_file=split_file, data_dir=tmp_dir, sampling_ratio=0.125, min_points=16)
            pts12, _ = ds12[0]
            self.assertEqual(pts12.shape, (3, 16))


if __name__ == "__main__":
    unittest.main()
