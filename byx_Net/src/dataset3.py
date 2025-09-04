# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 2021/5/26 19:15
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : dataset3.py
#   @Software   : PyCharm
#   @Description:
# ================================================
import argparse
import os
import random

import cv2
import h5py
import numpy as np
import torch
from torch.utils import data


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

    def __call__(self, lr_hsi, hr_hsi, hr_rgb, x=None, y=None,):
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


def preprocessing_hsi(hsi):
    _hsi = hsi / 65536
    return _hsi


def proprocessing_hsi(hsi):
    _hsi = hsi * 65536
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

        self.get_patch = Get_patch(patch_size=args.patch_size, scale=self.scale, input_large=self.input_large)
        self.num_len = 7
        self.coor = [np.array(range(7)) * 2, np.array(range(7)) * 2]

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

    @staticmethod
    def zoom_img_(self, input_img, output_shape):
        return input_img.reshape(input_img.shape[0], output_shape, -1).mean(-1).swapaxes(0, 1).reshape(output_shape,
                                                                                                       output_shape,
                                                                                                       -1).mean(
            -1).swapaxes(0, 1)

    @staticmethod
    def zoom_img(self, input_img, ratio_):
        output_shape = int(input_img.shape[0] * ratio_)
        return np.concatenate([self.zoom_img_(input_img[:, :, i], output_shape=output_shape)[np.newaxis, :, :] for i in
                               range(input_img.shape[-1])], 0)

    def __getitem__(self, index):
        if self.trainable:
            img_index = index // self.num_len ** 2
            j = index % self.num_len ** 2

            m = j // self.num_len
            n = j % self.num_len

            #感觉这里有问题 这里除了一次 后面又除了一次 所以数据归一化很到几乎全0
            hr_hsi = self.data_set[1][img_index, ...]
            hr_rgb = self.data_set[0][img_index, ...]
            lr_hsi = self.data_set[2][img_index, ...]

            lr_hsi_p, hr_hsi_p, hr_rgb_p = self.get_patch(lr_hsi, hr_hsi, hr_rgb, x=self.coor[0][m], y=self.coor[1][n])
            # randon flip
            lr_hsi_p, hr_hsi_p, hr_rgb_p = augment(lr_hsi_p, hr_hsi_p, hr_rgb_p)

            #  sqrt and norm
            lr_hsi_sqrt = preprocessing_hsi(lr_hsi_p)
            hr_hsi_sqrt = preprocessing_hsi(hr_hsi_p)
            # np.uint16 doesn't convert torch.tensor, so np.uint16 -> np.int32
            hr_rgb_p = hr_rgb_p / 255.0
            # hr_rgb_p = hr_rgb_p.astype(np.float32)

            lr_hsi_p = lr_hsi_p.astype(np.int32)
            hr_hsi_p = hr_hsi_p.astype(np.int32)

            lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_t, hr_hsi_t = np2Tensor(
                lr_hsi_sqrt, hr_hsi_sqrt, hr_rgb_p, lr_hsi_p, hr_hsi_p)
        else:
            hr_hsi_p = self.data_set[1][index, ...]
            hr_rgb_p = self.data_set[0][index, ...]
            lr_hsi_p = self.data_set[2][index, ...]

            lr_hsi_sqrt = preprocessing_hsi(lr_hsi_p)
            hr_hsi_sqrt = preprocessing_hsi(hr_hsi_p)
            hr_rgb_norm = hr_rgb_p / 255.0

            # hr_rgb_norm = hr_rgb_norm.astype(np.float32)
            lr_hsi_p = lr_hsi_p.astype(np.int32)
            hr_hsi_p = hr_hsi_p.astype(np.int32)

            lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p = np2Tensor(lr_hsi_sqrt, hr_hsi_sqrt, hr_rgb_norm,
                                                                           lr_hsi_p, hr_hsi_p)

        return lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p

    def __len__(self):
        if self.trainable:
            return self.data_set[1].shape[0] * self.num_len ** 2
        else:
            return self.data_set[1].shape[0]


if __name__ == '__main__':
    argsParse = argparse.ArgumentParser(description="dataset")
    argsParse.add_argument('--name', type=str, default='cave')
    argsParse.add_argument('--scale', type=int, default=4)
    argsParse.add_argument('--patch_size', type=int, default=36)
    argsParse.add_argument('--input_large', type=bool, default=False)
    argsParse.add_argument('--data_path', type=str, default='/home/byx/MHF-net/MHF-net/WV2data/WV2.hdf5')#'../data/cave.hdf5'

    args = argsParse.parse_args()

    srDataset = SRDataset(args, trainable=True)
    for i, data in enumerate(
            torch.utils.data.DataLoader(srDataset, batch_size=2, shuffle=True, pin_memory=False, num_workers=1)):
        if i < 10:
            print(data)
