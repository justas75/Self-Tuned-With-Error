# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 2021/8/6 19:31
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : mk_cave_dataset.py
#   @Software   : PyCharm
#   @Description:
# ================================================
import glob
import os
from pprint import pprint

import cv2
import h5py
import numpy as np
from tqdm import tqdm
import scipy.io as sio

test_pics = ['balloons', 'clay', 'egyptian_statue', 'fake_and_real_beers',
             'fake_and_real_lemons', 'fake_and_real_peppers', 'fake_and_real_tomatoes', 'hairs',
             'real_and_fake_apples', 'real_and_fake_peppers', 'stuffed_toys', 'thread_spools']


# return BGR image
def simulate_RGB_from_HSI(camera_respose_fun):
    # r = np.expand_dims(np.expand_dims(camera_respose_fun[0, ...], 0), 0)
    # g = np.expand_dims(np.expand_dims(camera_respose_fun[1, ...], 0), 0)
    # b = np.expand_dims(np.expand_dims(camera_respose_fun[2, ...], 0), 0)

    def _simulate(hsi):
        # r_img, g_img, b_img = np.sum(r * hsi, axis=2), np.sum(g * hsi, axis=2), np.sum(b * hsi, axis=2)
        rgb = np.tensordot(hsi, camera_respose_fun.transpose(1, 0), (-1, 0))
        return rgb

    return _simulate


def get_low_resolution(scale=32):
    def _get_low_resolution(hsi):
        scale = 32
        x0 = y0 = scale // 2 - 1

        lr_hsi = cv2.GaussianBlur(hsi, (7, 7), 2)[y0:: scale, x0:: scale, :]
        return lr_hsi

    return _get_low_resolution


class CAVE(object):
    def __init__(self, p_home):
        self.path_home = p_home
        self.pic_list = [f for f in os.listdir(self.path_home) if f.split('_')[-1] == 'ms']
        self.images_name_list = self.get_images_name()

    def get_images_name(self):
        names_list = []
        for d in self.pic_list:
            n_list = d.split('_')
            name = '_'.join(n_list[:-1])
            names_list.append(name)

        return names_list

    def parse(self, img_name):
        RGB_img, hsi_img_list = None, None
        for d in self.pic_list:
            if d.startswith(img_name):
                RGB_img = glob.glob(self.path_home + '/' + d + '/' + d + '/' + '*RGB.bmp')[0]
                hsi_img_list = glob.glob(self.path_home + '/' + d + '/' + d + '/' + '*.png')

        return RGB_img, hsi_img_list

    def to_numpy(self, img_name):
        RGB_img, hsi_img_list = self.parse(img_name)
        RGB_image = cv2.imread(RGB_img, cv2.IMREAD_COLOR)
        # print((RGB_image.min())) # max 250  min 0

        shape = np.shape(RGB_image)
        hsi_cube = np.zeros((shape[0], shape[1], len(hsi_img_list)), dtype=np.uint16)
        for f in hsi_img_list:
            n = int(f.split('.')[0].split('_')[-1])
            hsi_image = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            hsi_shape = hsi_image.shape
            # print("hsi_shape",hsi_shape)(512, 512)

            # assert hsi_image.dtype == np.uint16

            # if hsi_image's shape is 3D,
            # 如果是8位图像 转换为16位图像
            if len(hsi_shape) == 3 and hsi_image.dtype == np.uint8:
                _hsi_image = hsi_image[:, :, :3].mean(-1)
                _hsi_image = _hsi_image / 255
                _hsi_image = _hsi_image * 65535
                _hsi_image.astype(np.uint16)
                hsi_image = _hsi_image

            hsi_cube[:, :, n - 1] = hsi_image
        camera_respose_fun1 = sio.loadmat('/home/byx/MHF-net/MHF-net/rowData/CAVEdata/response coefficient.mat')['R']
        camera_respose_fun2 = np.loadtxt("/home/byx/pytorch_projects/harvard/cave/cave_resp.txt")
        camera_respose_fun = np.transpose(camera_respose_fun2, (1.0))
        # RGB_image = np.tensordot(hsi_cube/255, camera_respose_fun, axes=1)
        RGB_image = RGB_image.astype(np.uint8)
        # print (RGB_image.max()) #241.32349096501346

        #这个代码里面生成的RGB图像是根据光谱响应矩阵得到的
        return RGB_image, hsi_cube

    # def save_as_npy(self, file_dir):
    #     if not os.path.exists(file_dir):
    #         os.mkdir(file_dir)
    #
    #     for name in self.get_images_name():
    #         if name != 'watercolors':
    #             RGB_cube, HSI_cube = self.to_numpy(name)
    #             file_name = os.path.join(file_dir, name)
    #             np.savez(file_name, rgb=RGB_cube, hsi=HSI_cube)

    def train_and_test_list(self):
        train_list = []
        test_list = test_pics
        for name in self.images_name_list:
            if name not in test_list:
                train_list.append(name)

        return train_list, test_list

    # /cave---- train ----- rgb
    #       |          |--- hsi
    #       |--- test ------rgb
    #                  |----hsi
    def mk_dataset_h5(self, out_path, scale=4):
        train_list, test_list = self.train_and_test_list()

        get_low_resolution_scale_ = get_low_resolution(scale=scale)

        train_rgb_list = []
        train_hsi_list = []
        train_lr_hsi_list = []

        for name in tqdm(train_list):
            RGB_image, hsi_cube = self.to_numpy(name)
            lr_hsi_cube = get_low_resolution_scale_(hsi_cube)
            train_rgb_list.append(RGB_image)
            train_hsi_list.append(hsi_cube)
            train_lr_hsi_list.append(lr_hsi_cube)

        test_rgb_list = []
        test_hsi_list = []
        test_lr_hsi_list = []
        for name in tqdm(test_list):
            RGB_image, hsi_cube = self.to_numpy(name)
            lr_hsi_cube = get_low_resolution_scale_(hsi_cube)
            test_rgb_list.append(RGB_image)
            test_hsi_list.append(hsi_cube)
            test_lr_hsi_list.append(lr_hsi_cube)

        # _t means that its type is np.array(Tensor)
        train_rgb_t = np.array(train_rgb_list, dtype=np.uint16)
        train_hsi_t = np.array(train_hsi_list, dtype=np.uint16)
        train_lr_hsi_t = np.array(train_lr_hsi_list, dtype=np.uint16)

        test_rgb_t = np.array(test_rgb_list, dtype=np.uint16)
        test_hsi_t = np.array(test_hsi_list, dtype=np.uint16)
        test_lr_hsi_t = np.array(test_lr_hsi_list, dtype=np.uint16)

        f = h5py.File(out_path, 'w')
        cave_g = f.create_group(name='cave')  # create group
        train_g = cave_g.create_group('train')
        test_g = cave_g.create_group('test')

        train_g.create_dataset(name='RGB', shape=train_rgb_t.shape, dtype=train_rgb_t.dtype, data=train_rgb_t)
        train_g.create_dataset(name='HSI', shape=train_hsi_t.shape, dtype=train_hsi_t.dtype, data=train_hsi_t)
        train_g.create_dataset(name="LR_HSI", shape=train_lr_hsi_t.shape, dtype=train_lr_hsi_t.dtype,
                               data=train_lr_hsi_t)

        test_g.create_dataset(name='RGB', shape=test_rgb_t.shape, dtype=test_rgb_t.dtype, data=test_rgb_t)
        test_g.create_dataset(name='HSI', shape=test_hsi_t.shape, dtype=test_hsi_t.dtype, data=test_hsi_t)
        test_g.create_dataset(name="LR_HSI", shape=test_lr_hsi_t.shape, dtype=test_lr_hsi_t.dtype,
                              data=test_lr_hsi_list)

        f.close()

        f = h5py.File(out_path, 'r')

        def printname(n):
            print(n)

        f.visit(printname)

        f.close()


if __name__ == '__main__':
    # 通过这个代码得到的光谱图像0-65535， RGB图像0—255
    home_path = '/home/byx/MHF-net/MHF-net/rowData/CAVEdata/complete_ms_data/'
    output_path = '/home/chl/code/UAL-1/UAL-master/byx_Net/data/cave_X32_6.hdf5'
    CAVE_demo = CAVE(home_path)

    pprint(CAVE_demo.get_images_name())
    CAVE_demo.mk_dataset_h5(output_path)
