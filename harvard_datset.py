import numpy as np
import h5py
import cv2
import os
import shutil
import scipy.io as sci

from tqdm import tqdm
import matplotlib.pyplot as plt


def get_low_resolution(scale=8):
    def _get_low_resolution(hsi):
        x0 = y0 = scale // 2 - 1
        lr_hsi = cv2.GaussianBlur(hsi, (7, 7), 2)[y0:: scale, x0:: scale, :]

        return lr_hsi

    return _get_low_resolution


# 这个类通过所谓的光谱响应矩阵得到bgr的场景图
class Harvard(object):
    def __init__(self, coeff) -> None:
        super().__init__()
        self.coeff_b = coeff[0, :]
        self.coeff_g = coeff[1, :]
        self.coeff_r = coeff[2, :]
        self.coeff_b = np.expand_dims(self.coeff_b, 0)
        self.coeff_g = np.expand_dims(self.coeff_g, 0)
        self.coeff_r = np.expand_dims(self.coeff_r, 0)

    def __call__(self, hsi):
        b, g, r = np.sum(self.coeff_b * hsi, axis=2), np.sum(self.coeff_g *
                                                             hsi, axis=2), np.sum(self.coeff_r * hsi, axis=2)
        return np.array([b, g, r])


def main():
    root_home = '/home/byx/pytorch_projects/harvard/data/CZ_hsdb/'
    out_home = '/home/chl/DataSet/datasets/Harvard/CZ_hsdb_x8/'
    config_file = '/home/byx/pytorch_projects/harvard/data/harvard_resp.txt'

    fileList = os.listdir(root_home)

    filenameList = [os.path.join(root_home, f) for f in fileList if f not in [
        'README.txt', 'calib.txt']]

    for i, file in enumerate(filenameList):
        print(i, file)

    #猜测 coeff 3*31 光谱响应矩阵
    coeff = np.loadtxt(config_file)
    print(coeff.shape)
    print(coeff)

    harvard = Harvard(coeff=coeff)
    _get_low_resolution = get_low_resolution(scale=32)
    # if os.path.exists(out_home):
    #     shutil.rmtree(out_home)
    os.mkdir(out_home)

    max_0 = []
    max_1 = []

    for i, filename in enumerate(tqdm(filenameList, total=len(filenameList), ncols=100, desc="process")):
        out_name, ext = os.path.splitext(filename)
        out_name = out_name.split('/')[-1]
        out_name = os.path.join(out_home, out_name + '.mat')

        content_dict = sci.loadmat(file_name=filename)
        # hsi = content_dict['ref']
        hsi = content_dict['ref']
        max0 = np.max(hsi)
        # hsi = hsi / max0
        # hsi = hsi / 0.06163118944075685
        max_0.append(max0)
        print('\nmax: %s' % max0)
        print(out_name)
        bgr = harvard(hsi).transpose((1, 2, 0))
        # print("bgr shape: ", bgr.shape)
        max1 = np.max(bgr)
        max_1.append(max1)
        print("max1: %s" % max1)

        # max_value = np.max(bgr, axis=0).max(axis=0)
        # alpha = 1.0
        # tmp = max_value * alpha
        # bgr[:, :, 0] = bgr[:, :, 0] / tmp[0]
        # bgr[:, :, 1] = bgr[:, :, 1] / tmp[1]
        # bgr[:, :, 2] = bgr[:, :, 2] / tmp[2]

        tmp = 0.06163118944075694
        bgr = bgr / tmp
        bgr[bgr > 1.0] = 1.0

        tmp1 = 0.06163118944075685
        hsi = hsi / tmp1
        hsi[hsi > 1.0] = 1.0

        lr_hsi = _get_low_resolution(hsi)
        print("lr_hsi: ", lr_hsi.shape)

        plt.figure()
        plt.imshow(bgr[..., ::-1])
        plt.title(out_name)
        plt.show()

        # for j in range(lr_hsi.shape[-1]):
        #     plt.figure()
        #     plt.imshow(lr_hsi[:, :, j], cmap=plt.cm.gray)
        #     plt.show()

        sci.savemat(out_name, {
            'LR_hsi': lr_hsi,
            'hsi': hsi,
            'bgr': bgr
        })

    max_hsi = np.max(np.array(max_0))
    max_bgr = np.max(np.array(max_1))

    print("max_hsi : %s" % max_hsi)
    print("max_bgr : %s" % max_bgr)

    input()
if __name__ == '__main__':
    main()
