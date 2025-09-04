# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 2021/6/4 10:50
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : datasets.py
#   @Software   : PyCharm
#   @Description:
# ================================================
import argparse
import os
import random

import cv2
import h5py
import torch
from torch.utils import data
from torch.utils.data.dataset import T_co
import numpy as np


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


def preprocessing_hsi(hsi):
    # _hsi = np.sqrt(hsi) / np.sqrt(65535)
    _hsi = np.sqrt(hsi / 65535)
    return _hsi


def proprocessing_hsi(hsi):
    _hsi = hsi * hsi * 65535
    return _hsi


class SRDataset(data.Dataset):
    def __init__(self, args, trainable):
        super(SRDataset, self).__init__()
        self.args = args
        self.name = args.name
        self.scale = args.scale
        self.input_large = args.input_large
        self.data_path = args.data_path
        self.data_set = []
        self.trainable = trainable
        self._check_and_load()
        self.num_len = 4

    def _check_and_load(self):
        if not os.path.exists(self.data_path):
            raise Exception('Error: %s does not exis!\n' % self.data_path)

        f = h5py.File(name=self.data_path, mode='r')

        if self.trainable:
            self.data_set.append(f[os.path.join('/', self.name, 'train', 'RGB')][:])
            self.data_set.append(f[os.path.join('/', self.name, 'train', 'HSI')][:])
            self.data_set.append(f[os.path.join('/', self.name, 'train', 'LR_HSI')][:])
        else:
            self.data_set.append(f[os.path.join('/', self.name, 'test', 'RGB')][:])
            self.data_set.append(f[os.path.join('/', self.name, 'test', 'HSI')][:])
            self.data_set.append(f[os.path.join('/', self.name, 'test', 'LR_HSI')][:])

        f.close()

    def __len__(self):
        if self.trainable:
            return self.data_set[1].shape[0] * self.num_len ** 2
        else:
            return self.data_set[1].shape[0]

    def __getitem__(self, index):
        if self.trainable:
            ii = index // self.num_len ** 2  # picture index
            j = index % self.num_len ** 2  # patch index of picture

            m = j // self.num_len
            n = j % self.num_len

            hr_hsi = self.data_set[1][ii, ...]
            hr_rgb = self.data_set[0][ii, ...]
            lr_hsi = self.data_set[2][ii, ...]

            lr_patch_size = self.args.patch_size // self.scale

            hr_hsi_p = hr_hsi[m * self.args.patch_size: (m + 1) * self.args.patch_size,
                       n * self.args.patch_size: (n + 1) * self.args.patch_size, :]
            hr_rgb_p = hr_rgb[m * self.args.patch_size: (m + 1) * self.args.patch_size,
                       n * self.args.patch_size: (n + 1) * self.args.patch_size, :]
            lr_hsi_p = lr_hsi[m * lr_patch_size: (m + 1) * lr_patch_size, n * lr_patch_size: (n + 1) * lr_patch_size, :]

            lr_hsi_p, hr_hsi_p, hr_rgb_p = augment(lr_hsi_p, hr_hsi_p, hr_rgb_p)
            #  sqrt and norm
            lr_hsi_sqrt = preprocessing_hsi(lr_hsi_p)
            hr_hsi_sqrt = preprocessing_hsi(hr_hsi_p)
            # np.uint16 doesn't convert torch.tensor, so np.uint16 -> np.int32
            hr_rgb_p = hr_rgb_p / 255
            hr_rgb_p = hr_rgb_p.astype(np.float32)
            lr_hsi_p = lr_hsi_p.astype(np.int32)
            hr_hsi_p = hr_hsi_p.astype(np.int32)

            lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p = np2Tensor(
                lr_hsi_sqrt, hr_hsi_sqrt, hr_rgb_p, lr_hsi_p, hr_hsi_p)

        else:
            hr_hsi_p = self.data_set[1][index, ...]
            hr_rgb_p = self.data_set[0][index, ...]
            lr_hsi_p = cv2.GaussianBlur(hr_hsi_p, (7, 7), 2)[self.scale // 2 - 1:: self.scale, self.scale // 2 - 1::self.scale, :]
            lr_hsi_sqrt = preprocessing_hsi(lr_hsi_p)
            hr_hsi_sqrt = preprocessing_hsi(hr_hsi_p)
            hr_rgb_norm = hr_rgb_p / 255

            hr_rgb_norm = hr_rgb_norm.astype(np.float32)
            lr_hsi_p = lr_hsi_p.astype(np.int32)
            hr_hsi_p = hr_hsi_p.astype(np.int32)

            lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p = np2Tensor(lr_hsi_sqrt, hr_hsi_sqrt, hr_rgb_norm,
                                                                           lr_hsi_p, hr_hsi_p)
        # chl
        # return lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p
        return lr_hsi_st, hr_hsi_st, hr_rgb_t


if __name__ == '__main__':
    argsParse = argparse.ArgumentParser(description="dataset")
    argsParse.add_argument('--name', type=str, default='cave')
    argsParse.add_argument('--scale', type=int, default=8)
    argsParse.add_argument('--patch_size', type=int, default=128)
    argsParse.add_argument('--input_large', type=bool, default=False)
    argsParse.add_argument('--data_path', type=str, default='../data/cave.hdf5')

    args = argsParse.parse_args()

    srDataset = SRDataset(args, trainable=True)
    for i, data in enumerate(
            torch.utils.data.DataLoader(srDataset, batch_size=2, shuffle=True, pin_memory=False, num_workers=1)):
        if i < 10:
            print(data)
