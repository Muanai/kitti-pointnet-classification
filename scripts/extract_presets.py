#!/usr/bin/env python
"""
Extract curated real KITTI 3D object presets from the held-out test split.

Usage:
    py scripts/extract_presets.py [--kitti-root data] [--out data/presets]
"""

import sys
import json
import argparse
from pathlib import Path
from typing import List
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import (
    resolve_kitti_paths,
    load_velodyne,
    parse_calib,
    parse_labels,
    extract_object_points,
)
from src.deployment.preset_select import Candidate, select_presets

CLASSES_MAP = {
    "Car": "Car",
    "Pedestrian": "Pedestrian",
    "Person_sitting": "Pedestrian",
    "Cyclist": "Cyclist",
}


def extract_real_presets(
    kitti_root: str = "data",
    out_dir: str = "data/presets",
    test_start_frame: int = 4481,
    max_search_frames: int = 500,
) -> List[dict]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    label_dir, velo_dir, calib_dir = resolve_kitti_paths(kitti_root)
    print(f"[Preset Extractor] Using KITTI paths:\n  Labels: {label_dir}\n  Velodyne: {velo_dir}\n  Calib: {calib_dir}")

    candidates: List[Candidate] = []
    frames = sorted(Path(label_dir).glob("*.txt"))

    # Filter to test split partition (frames >= test_start_frame)
    test_frames = [
        f for f in frames
        if f.stem.isdigit() and int(f.stem) >= test_start_frame
    ]
    if not test_frames:
        print(f"[Preset Extractor] No frames found >= {test_start_frame}. Falling back to last 20% of available frames.")
        test_frames = frames[int(len(frames) * 0.8):]

    print(f"[Preset Extractor] Scanning up to {max_search_frames} frames in test split...")

    for f_idx, label_file in enumerate(test_frames[:max_search_frames]):
        frame_id = label_file.stem
        velo_file = Path(velo_dir) / f"{frame_id}.bin"
        calib_file = Path(calib_dir) / f"{frame_id}.txt"

        if not velo_file.is_file() or not calib_file.is_file():
            continue

        try:
            Tr, R0 = parse_calib(str(calib_file))
            labels = parse_labels(str(label_file))
            points_velo = load_velodyne(str(velo_file))
        except Exception as e:
            continue

        for obj_idx, obj in enumerate(labels):
            raw_type = obj.get("type")
            canonical_class = CLASSES_MAP.get(raw_type)
            if not canonical_class:
                continue

            try:
                obj_pts = extract_object_points(points_velo, obj, Tr, R0)
            except Exception:
                continue

            n_pts = len(obj_pts)
            if n_pts < 16:
                continue

            # Ensure authentic car proportions (exclude vans and half-cut cars)
            if canonical_class == "Car":
                if float(obj.get("h", 0)) > 1.6:
                    continue
                z_span = float(obj_pts[:, 2].max() - obj_pts[:, 2].min())
                if z_span < 2.5:
                    continue

            dims = [round(float(obj["l"]), 2), round(float(obj["w"]), 2), round(float(obj["h"]), 2)]
            cand_id = f"{canonical_class.lower()}_{frame_id}_{obj_idx}"
            candidates.append(Candidate(
                id=cand_id,
                class_name=canonical_class,
                n_raw=n_pts,
                dimensions=dims,
                points=obj_pts.astype(np.float32),
                kitti_frame=frame_id,
                object_index=obj_idx
            ))

        # Check if we have ample candidates for all 3 classes
        counts = {c: sum(1 for x in candidates if x.class_name == c) for c in ["Car", "Pedestrian", "Cyclist"]}
        if counts["Car"] >= 20 and counts["Pedestrian"] >= 20 and counts["Cyclist"] >= 15:
            print(f"[Preset Extractor] Gathered sufficient candidate pool at frame index {f_idx}: {counts}")
            break

    print(f"[Preset Extractor] Extracted total {len(candidates)} raw candidate objects.")
    selected = select_presets(candidates, per_class_dense=2, per_class_sparse=2, vru_boundary=1)

    print(f"[Preset Extractor] Selected {len(selected)} diverse presets across archetypes:")
    metadata_list = []

    for item in selected:
        npy_path = out_path / f"{item.id}.npy"
        np.save(str(npy_path), item.points)
        meta = {
            "id": item.id,
            "class_name": item.class_name,
            "point_count": item.n_raw,
            "dimensions": item.dimensions,
            "kitti_frame": item.kitti_frame,
            "object_index": item.object_index,
        }
        metadata_list.append(meta)
        print(f"  - [{item.class_name}] {item.id}: {item.n_raw} pts, dims={item.dimensions} (frame {item.kitti_frame})")

    json_path = out_path / "presets.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, indent=2)

    print(f"[Preset Extractor] Saved index to '{json_path}'. Done.")
    return metadata_list


def main():
    parser = argparse.ArgumentParser(description="Extract diverse real KITTI presets")
    parser.add_argument("--kitti-root", type=str, default="data", help="KITTI root directory")
    parser.add_argument("--out", type=str, default="data/presets", help="Presets destination folder")
    args = parser.parse_args()

    extract_real_presets(kitti_root=args.kitti_root, out_dir=args.out)


if __name__ == "__main__":
    main()
