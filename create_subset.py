import os
import random
import shutil


def create_subset(base_dir, dest_dir, ratio=0.25):
    label_dir = os.path.join(base_dir, 'label_2')
    velodyne_dir = os.path.join(base_dir, 'data_object_velodyne', 'training', 'velodyne')
    calib_dir = os.path.join(base_dir, 'data_object_calib', 'training', 'calib')

    all_labels = [f for f in os.listdir(label_dir) if f.endswith('.txt')]
    num_samples = int(len(all_labels) * ratio)
    selected_labels = random.sample(all_labels, num_samples)

    for folder in ['label_2', 'velodyne', 'calib']:
        os.makedirs(os.path.join(dest_dir, folder), exist_ok=True)

    for label_file in selected_labels:
        base_name = label_file.replace('.txt', '')

        src_label = os.path.join(label_dir, label_file)
        src_velo = os.path.join(velodyne_dir, f"{base_name}.bin")
        src_calib = os.path.join(calib_dir, f"{base_name}.txt")

        if not os.path.exists(src_velo) or not os.path.exists(src_calib):
            continue

        shutil.copy(src_label, os.path.join(dest_dir, 'label_2', label_file))
        shutil.copy(src_velo, os.path.join(dest_dir, 'velodyne', f"{base_name}.bin"))
        shutil.copy(src_calib, os.path.join(dest_dir, 'calib', f"{base_name}.txt"))


create_subset('data', 'data_subset', 0.25)
