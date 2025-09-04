# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 2021/8/20 19:24
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : dataset_Harvard.py
#   @Software   : PyCharm
#   @Description:
# ================================================
import random

import h5py
import numpy as np
import torch
from torch.utils import data
import os
import scipy.io as scio


class Get_patch(object):
    def __init__(self, patch_size=128, scale=8, input_large=False):
        """
        get image patch from LR images and HR images
        :param patch_size: patch size
        :param scale: ratio of size of HR image and LR image
        :param input_large: If size of LR image is the same as HR image, it is True, or False
        """
        self.patch_sz = patch_size
        self.scale = scale
        self.in_large = input_large

    def __call__(self, lr_hsi, hr_hsi, hr_rgb, x=None, y=None):
        ih, iw = lr_hsi.shape[:2]  # lr image height and width

        if not self.in_large:
            tp = self.patch_sz
            # LR image patch size
            ip = tp // self.scale
        else:
            tp = self.patch_sz
            ip = self.patch_sz

        if x is not None and y is not None:
            ix, iy = x, y
        else:
            ix = random.randrange(0, iw - ip + 1)
            iy = random.randrange(0, ih - ip + 1)

        if not self.in_large:
            tx, ty = self.scale * ix, self.scale * iy
        else:
            tx, ty = ix, iy

        ret = [
            lr_hsi[iy: iy + ip, ix: ix + ip, :],
            hr_hsi[ty: ty + tp, tx:tx + tp, :],
            hr_rgb[ty: ty + tp, tx:tx + tp, :]
        ]

        return ret


def np2Tensor(*args):
    """
    convert image format from numpy.ndarray to torch.tensor
    :param args:
    :return:
    """

    def _np2Tensor(img):
        np_transpose = np.ascontiguousarray(img.transpose((2, 0, 1)))
        tensor = torch.from_numpy(np_transpose).float()

        return tensor

    return [_np2Tensor(a) for a in args]


def augment(*args, hflip=True, rot=True):
    hflip = hflip and random.random() < 0.5
    vflip = rot and random.random() < 0.5
    rot90 = rot and random.random() < 0.5

    def _augment(img):
        if hflip:
            img = img[:, ::-1, :]
        if vflip:
            img = img[::-1, :, :]
        if rot90:
            img = img.transpose(1, 0, 2)

        return img

    return [_augment(a) for a in args]


class SRDataset(data.Dataset):
    def __init__(self, args, trainable):
        super(SRDataset, self).__init__()
        self.args = args
        self.name = args.name
        self.scale = args.scale
        self.input_large = args.input_large
        self.data_path = args.data_path
        self.data_file = os.path.join(args.data_path, args.train_list_file if trainable else args.test_list_file)
        self.data_set = self._load_file(self.data_file)
        self.data_len = len(self.data_set)
        self.trainable = trainable

        self.get_patch = Get_patch(patch_size=args.patch_size, scale=self.scale, input_large=args.input_large)
        self.num_len = 8
        self.coor = [np.arange(8) * 4, np.arange(8) * 4]

    def _load_file(self, data_file):
        file_list = []
        with open(data_file, 'r') as f:
            for line in f.readlines():
                filename = os.path.join(self.data_path, "CZ_hsdb_1", line.strip())
                file_list.append(scio.loadmat(filename))

        return file_list

    def __getitem__(self, item):
        if self.trainable:
            img_index = item // self.num_len ** 2
            patch_index = item % self.num_len ** 2

            i = patch_index // self.num_len
            j = patch_index % self.num_len

            LR_hsi, hsi, bgr = self.data_set[img_index]['LR_hsi'][:32, :32, :], self.data_set[img_index]['hsi'][:1024,
                                                                                :1024, :], \
                               self.data_set[img_index]['bgr'][:1024, :1024, :]

            # random sample patches
            LR_rad_p, rad_p, rgb_p = self.get_patch(LR_hsi, hsi, bgr, self.coor[0][j], self.coor[1][i])
            # value * 10
            # LR_rad_p, rad_p = LR_rad_p * 10, rad_p * 10

            LR_rad_t, rad_t, rgb_t = np2Tensor(LR_rad_p, rad_p, rgb_p)
        else:
            LR_hsi, hsi, bgr = self.data_set[item]['LR_hsi'][:32, :32, :], \
                               self.data_set[item]['hsi'][:1024, : 1024, :], \
                               self.data_set[item]['bgr'][:1024, :1024, :]
            # value * 10
            # LR_hsi, hsi = LR_hsi * 10, hsi * 10

            LR_rad_t, rad_t, rgb_t = np2Tensor(LR_hsi, hsi, bgr)

        return LR_rad_t, rad_t, rgb_t

    def __len__(self):
        if self.trainable:
            return len(self.data_set) * self.num_len ** 2
        else:
            return len(self.data_set)
