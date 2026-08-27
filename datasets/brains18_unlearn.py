"""
BrainS18 Unlearning Dataset

Extends the original BrainS18Dataset to also return a forget/retain label
for each sample:
    label = +1.0  →  retain subject (train normally)
    label = -1.0  →  forget subject (unlearn this subject)

Usage:
    dataset = BrainS18UnlearnDataset(root_dir, img_list, sets,
                                      forget_subjects=['74.nii.gz', '75.nii.gz'])
    volume, mask, forget_label = dataset[i]
"""

import os
import math
import random
import numpy as np
from torch.utils.data import Dataset
import nibabel
from scipy import ndimage


class BrainS18UnlearnDataset(Dataset):
    """
    3D Brain MRI dataset with forget/retain labelling for unlearning.

    Each sample returns:
        volume:       [1, D, H, W]  float32  — intensity-normalized MRI volume
        label_mask:   [1, D, H, W]  float32  — segmentation ground truth
        forget_label: float          — +1.0 (retain) or -1.0 (forget)
        subject_name: str            — e.g. '74.nii.gz'
    """

    def __init__(self, root_dir, img_list, sets,
                 forget_subjects=None):
        """
        Args:
            root_dir:        path to data root (contains MRBrainS18/)
            img_list:        path to text file with "<img_path> <label_path>" lines
            sets:            argparse namespace with input_D, input_H, input_W, phase
            forget_subjects: list of subject filenames to mark as forget
                             e.g. ['74.nii.gz', '75.nii.gz']
        """
        with open(img_list, 'r') as f:
            self.img_list = [line.strip() for line in f if line.strip()]

        self.root_dir = root_dir
        self.input_D = sets.input_D
        self.input_H = sets.input_H
        self.input_W = sets.input_W
        self.phase = sets.phase

        # Default forget subjects
        if forget_subjects is None:
            forget_subjects = ['74.nii.gz', '75.nii.gz']
        self.forget_subjects = forget_subjects

        # Build entries with forget labels
        self.entries = []
        for line in self.img_list:
            parts = line.split()
            img_path = parts[0]
            lbl_path = parts[1]
            subject_name = os.path.basename(img_path)

            forget_label = -1.0 if subject_name in self.forget_subjects else 1.0
            self.entries.append((img_path, lbl_path, forget_label, subject_name))

        n_retain = sum(1 for e in self.entries if e[2] > 0)
        n_forget = sum(1 for e in self.entries if e[2] < 0)
        print(f"[BrainS18UnlearnDataset] Loaded {len(self.entries)} volumes "
              f"(retain={n_retain}, forget={n_forget})")
        print(f"[BrainS18UnlearnDataset] Forget subjects: {self.forget_subjects}")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        img_rel, lbl_rel, forget_label, subject_name = self.entries[idx]

        img_path = os.path.join(self.root_dir, img_rel)
        lbl_path = os.path.join(self.root_dir, lbl_rel)

        assert os.path.isfile(img_path), f"Image not found: {img_path}"
        assert os.path.isfile(lbl_path), f"Label not found: {lbl_path}"

        img = nibabel.load(img_path)
        mask = nibabel.load(lbl_path)

        # Process
        img_array, mask_array = self.__training_data_process__(img, mask)

        # Convert to tensor format [1, D, H, W]
        img_array = self.__nii2tensorarray__(img_array)
        mask_array = self.__nii2tensorarray__(mask_array)

        return img_array, mask_array, forget_label, subject_name

    def __nii2tensorarray__(self, data):
        [z, y, x] = data.shape
        new_data = np.reshape(data, [1, z, y, x])
        new_data = new_data.astype("float32")
        return new_data

    # ------------------------------------------------------------------ #
    #  Processing pipeline (identical to original BrainS18Dataset)        #
    # ------------------------------------------------------------------ #

    def __training_data_process__(self, data, label):
        data = data.get_fdata()
        label = label.get_fdata()

        # Drop invalid range
        data, label = self.__drop_invalid_range__(data, label)

        # Random center crop
        data, label = self.__random_center_crop__(data, label)

        # Resize
        data = self.__resize_data__(data)
        label = self.__resize_data__(label)

        # Normalize
        data = self.__itensity_normalize_one_volume__(data)

        return data, label

    def __drop_invalid_range__(self, volume, label=None):
        zero_value = volume[0, 0, 0]
        non_zeros_idx = np.where(volume != zero_value)

        if len(non_zeros_idx[0]) == 0:
            if label is not None:
                return volume, label
            return volume

        [max_z, max_h, max_w] = np.max(np.array(non_zeros_idx), axis=1)
        [min_z, min_h, min_w] = np.min(np.array(non_zeros_idx), axis=1)

        if label is not None:
            return (volume[min_z:max_z, min_h:max_h, min_w:max_w],
                    label[min_z:max_z, min_h:max_h, min_w:max_w])
        return volume[min_z:max_z, min_h:max_h, min_w:max_w]

    def __random_center_crop__(self, data, label):
        target_indexs = np.where(label > 0)
        if len(target_indexs[0]) == 0:
            return data, label

        [img_d, img_h, img_w] = data.shape
        [max_D, max_H, max_W] = np.max(np.array(target_indexs), axis=1)
        [min_D, min_H, min_W] = np.min(np.array(target_indexs), axis=1)
        [target_depth, target_height, target_width] = (
            np.array([max_D, max_H, max_W]) - np.array([min_D, min_H, min_W]))

        Z_min = int((min_D - target_depth * 1.0 / 2) * random.random())
        Y_min = int((min_H - target_height * 1.0 / 2) * random.random())
        X_min = int((min_W - target_width * 1.0 / 2) * random.random())

        Z_max = int(img_d - ((img_d - (max_D + target_depth * 1.0 / 2)) * random.random()))
        Y_max = int(img_h - ((img_h - (max_H + target_height * 1.0 / 2)) * random.random()))
        X_max = int(img_w - ((img_w - (max_W + target_width * 1.0 / 2)) * random.random()))

        Z_min = max(0, Z_min)
        Y_min = max(0, Y_min)
        X_min = max(0, X_min)
        Z_max = min(img_d, Z_max)
        Y_max = min(img_h, Y_max)
        X_max = min(img_w, X_max)

        return (data[Z_min:Z_max, Y_min:Y_max, X_min:X_max],
                label[Z_min:Z_max, Y_min:Y_max, X_min:X_max])

    def __resize_data__(self, data):
        [depth, height, width] = data.shape
        scale = [self.input_D * 1.0 / depth,
                 self.input_H * 1.0 / height,
                 self.input_W * 1.0 / width]
        data = ndimage.interpolation.zoom(data, scale, order=0)
        return data

    def __itensity_normalize_one_volume__(self, volume):
        pixels = volume[volume > 0]
        mean = pixels.mean()
        std = pixels.std()
        out = (volume - mean) / std
        out_random = np.random.normal(0, 1, size=volume.shape)
        out[volume == 0] = out_random[volume == 0]
        return out
