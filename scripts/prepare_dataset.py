#!/usr/bin/env python
"""
KITTI 3D Object Detection Dataset Extraction CLI Script.

CLI entrypoint that delegates to the modular preprocessing engine in `data.preprocess`.
"""

import os
import sys

# Ensure src/ is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from data.preprocess import (
    resolve_kitti_paths,
    load_velodyne,
    parse_calib,
    parse_labels,
    extract_object_points,
    sample_points,
    process_dataset,
    main,
)

if __name__ == "__main__":
    main()
