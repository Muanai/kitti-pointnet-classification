import os
import tempfile
import numpy as np
from pointnet_thesis.data.dataset import KittiPointDataset


def test_kitti_point_dataset_basic_loading():
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create dummy samples
        cls_dir = os.path.join(tmp_dir, 'Car')
        os.makedirs(cls_dir, exist_ok=True)
        sample_path = os.path.join(cls_dir, 'sample_0.npy')
        
        # 1024 random points
        raw_pts = np.random.randn(1024, 3).astype(np.float32)
        np.save(sample_path, raw_pts)

        split_file = os.path.join(tmp_dir, 'train.txt')
        with open(split_file, 'w') as f:
            f.write("Car/sample_0.npy,0\n")

        # Test full density N=1024
        ds1024 = KittiPointDataset(split_file=split_file, data_dir=tmp_dir, num_points=1024)
        assert len(ds1024) == 1
        pts, label = ds1024[0]
        # Shape should be (3, 1024)
        assert pts.shape == (3, 1024)
        assert label == 0

        # Test degraded density N=256
        ds256 = KittiPointDataset(split_file=split_file, data_dir=tmp_dir, num_points=256)
        pts256, label256 = ds256[0]
        assert pts256.shape == (3, 256)
        assert label256 == 0
