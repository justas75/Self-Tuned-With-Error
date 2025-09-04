import glob
import os
from pprint import pprint

import h5py

import numpy as np
from tqdm import tqdm
import scipy.io as sio
import cv2

'''
将图像转换为mat数据 并生成对应的LR下采样图像和RGB彩色图像
'''
pics = ['fake_and_real_strawberries', 'fake_and_real_lemon_slices', 'cloth', 'real_and_fake_peppers',
        'fake_and_real_food',
        'photo_and_face', 'jelly_beans', 'watercolors', 'clay', 'fake_and_real_peppers', 'chart_and_stuffed_toy',
        'thread_spools',
        'oil_painting', 'glass_tiles', 'cd', 'fake_and_real_sushi', 'fake_and_real_tomatoes', 'real_and_fake_apples',
        'flowers',
        'pompoms', 'superballs', 'paints', 'stuffed_toys', 'sponges', 'feathers', 'face', 'balloons', 'hairs',
        'fake_and_real_lemons',
        'beads', 'fake_and_real_beers', 'egyptian_statue']

pics = ['balloons', 'fake_and_real_beers']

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
        print(img_name)

        RGB_image = cv2.imread(RGB_img, cv2.IMREAD_COLOR)
        # print((RGB_image.min())) # max 250  min 0
        print((RGB_img))
        shape = np.shape(RGB_image)
        hsi_cube = np.zeros((shape[0], shape[1], len(hsi_img_list)), dtype=np.uint16)
        for f in hsi_img_list:

            n = int(f.split('.')[0].split('_')[-1])
            hsi_image = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            hsi_shape = hsi_image.shape
            # print("hsi_shape",hsi_shape)(512, 512)

            # assert hsi_image.dtype == np.uint16

            # if hsi_image's shape is 3D,
            if len(hsi_shape) == 3 and hsi_image.dtype == np.uint8:
                print("a == 1 ")
                _hsi_image = hsi_image[:, :, :3].mean(-1)
                _hsi_image = _hsi_image / 255
                _hsi_image = _hsi_image * 65535
                _hsi_image.astype(np.uint16)
                hsi_image = _hsi_image

            # if img_name == 'watercolors':
            #     print(np.max(hsi_image))
            #     hsi_image = hsi_image/255
            hsi_cube[:, :, n - 1] = hsi_image

        # print (RGB_image.max()) #241.32349096501346

        return RGB_image, hsi_cube

    def save_as_npy(self, file_dir):
        if not os.path.exists(file_dir):
            os.mkdir(file_dir)

        for name in self.get_images_name():
            if name != 'watercolors':
                RGB_cube, HSI_cube = self.to_numpy(name)
                file_name = os.path.join(file_dir, name)
                np.savez(file_name, rgb=RGB_cube, hsi=HSI_cube)

    def mk_dataset_mat(self, out_path, scale=32):
        train_list = pics
        for name in tqdm(train_list):
            RGB_image, hsi_cube = self.to_numpy(name)
            hsi_cube = hsi_cube / 65535
            hsi_cube = hsi_cube / (np.max(hsi_cube) - np.min(hsi_cube))

            ksize = (7, 7)
            lr_hsi = cv2.GaussianBlur(hsi_cube, ksize, sigmaX=0.5, sigmaY=0.5, borderType=cv2.BORDER_CONSTANT)
            x0 = 1
            y0 = 1
            lr_hsi = lr_hsi[y0:: 32, x0:: 32, :]
            lr_cube = np.transpose(lr_hsi, (2, 0, 1))
            hsi_cube = np.transpose(hsi_cube, (2, 0, 1))

            P = sio.loadmat('P_N_V2.mat')['P']
            rgb_cube = np.matmul(P, hsi_cube.reshape(-1, 31, 512 * 512)).reshape(3, 512, 512)

            # lr_rgb_cube = cv2.GaussianBlur(rgb_cube, ksize, sigmaX=0.5, sigmaY=0.5, borderType=cv2.BORDER_CONSTANT)
            # x0 = 1
            # y0 = 1
            # lr_rgb_cube = lr_rgb_cube[:, x0:: 8, y0:: 8]
            sio.savemat(output_path + name + '.mat', {'data': hsi_cube})
            sio.savemat(output_path_LR + name + '_LR' + '.mat', {'LR_HSI': lr_cube})
            sio.savemat(output_path_RGB + name + '_RGB' + '.mat', {'HR_MSI': rgb_cube})


if __name__ == '__main__':
    #本地路径
    # home_path = '/home/chl/DataSet/CAVE/'
    # output_path = '/home/chl/DataSet/datasets/CAVE/'
    # output_path_LR = '/home/chl/DataSet/datasets/CAVEmat/CAVELR_X8_to1/'
    # output_path_RGB = '/home/chl/DataSet/datasets/CAVEmat/CAVERGB_to1/'
    home_path = 'D:\chl\dataset\complete_ms_data/'
    output_path = 'D:\chl\datasets/CAVE/'
    output_path_LR = 'D:\chl\datasets/CAVEmat/CAVELR_X8_to1/'
    output_path_RGB = 'D:\chl\datasets/CAVEmat/CAVERGB_to1/'
    # output_path_LR_RGB = 'D:\chl\dataset2/CAVEmat/CAVE_LR_RGB/'
    if not os.path.exists(output_path_LR):
        os.mkdir(output_path_LR)
    if not os.path.exists(output_path):
        os.mkdir(output_path)
    if not os.path.exists(output_path_RGB):
        os.mkdir(output_path_RGB)

    CAVE_demo = CAVE(home_path)
    pprint(CAVE_demo.get_images_name())
    CAVE_demo.mk_dataset_mat(output_path)
    #
    # Data = sio.loadmat(output_path + pics[1] + '.mat')
    #
    # HSI = Data['data']
    # print(np.max(HSI))
    # HSI = HSI / (np.max(HSI) - np.min(HSI))

