import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import random
import HsiRecNet
import matplotlib.pyplot as plt
import os
from PIL import Image
import h5py

os.environ['CUDA_VISIBLE_DEVICES'] = '1'

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def np2Tensor(*args):
    """
    convert image format from numpy.ndarray to torch.tensor
    :param args:
    :return:
    """

    def _np2Tensor(img):
        np_transpose = np.ascontiguousarray(img.transpose((0, 3, 1, 2)))
        tensor = torch.from_numpy(np_transpose).float()

        return tensor

    return [_np2Tensor(a) for a in args]


class Model(object):
    def __init__(self, model: nn.Module):
        self.local_rank = 0
        self.device = torch.device('cuda:{}'.format(self.local_rank))
        self.model = model.cuda().to(self.device)
        setup_seed(50)

    def predict(self, lr_hsi, rgb):
        with torch.no_grad():
            self.model.eval()
            lr_hsi = lr_hsi.cuda().float()
            rgb = rgb.cuda().to(self.device)

            _, _, refined = self.model(lr_hsi.to(self.device), rgb)

            # convert ndarray on cpu
            fout = refined.detach().cpu().numpy()
            fout_ = np.transpose(fout, (0, 2, 3, 1))

        return fout_

    def read_images(self, path):
        data = sio.loadmat(path)
        rgb = data['rgb']  #1120 880 3
        spe = data['spe']  #1120 880 30

        # bgr = rgb[:,:,::-1]
        bgr = rgb
        bgr = bgr / 255.0
        spe = spe / 255.0
        new_spe = np.zeros(shape=(1120, 880, 31), dtype=np.float)
        new_spe[:,:,:30] = spe
        new_spe[:,:,30] = spe[:,:, 29]

        bgr = np.expand_dims(bgr, axis=0)
        hsi = np.expand_dims(new_spe, axis=0)

        bgr, hsi = np2Tensor(bgr, hsi) #1 3 1120 880   1 31 1120  880

        return hsi, bgr

    def read_images2(self, path1, path2):

        data2 = Image.open(path2)
        data2 = np.array(data2)
        min_val = np.min(data2)
        max_val = np.max(data2)
        data2 = data2[..., [2, 1, 0]]
        bgr = (data2 - min_val) / (max_val - min_val) #1120 b880 3


        data1 = h5py.File(path1, 'r')
        data1 = data1['UP_HSI']
        min_val = np.min(data1)
        max_val = np.max(data1)
        data1 = (data1 - min_val) / (max_val - min_val)  # 880 1120 31
        data1 = np.transpose(data1, [1, 0, 2])
        spe = data1
        # print("my spe ", np.shape(spe))
        # input()
        new_spe = np.zeros(shape=(1120, 880, 31), dtype=np.float)

        new_spe[:, :, :31] = spe[:, :, :31]

        bgr = np.expand_dims(bgr, axis=0)
        hsi = np.expand_dims(new_spe, axis=0)

        bgr, hsi = np2Tensor(bgr, hsi)

        return hsi, bgr

if __name__ == '__main__':
    model_path = '/home/byx/pytorch_projects/hsi_resolution_v3/data/harvard/psnr_best/dicr_46.979980.pkl'
    recnet = HsiRecNet.RecNet_v6()
    recnet.load_state_dict(torch.load(model_path), strict=True)
    model = Model(recnet)
    image_path = '/home/byx/HSI_SR/HSI_SuperResolution/real_spectral_data/2/images.mat'
    hsi, bgr = model.read_images(image_path)

    # data1_path = '/home/chl/DataSet/datasets/realimage/1/NetInput2/bicubic_real_train19_20.mat'  # spe
    # data2_path = '/home/chl/DataSet/datasets/realimage/1/rgb_uint8.bmp'  # rgb
    # hsi, bgr = model.read_images2(data1_path, data2_path)
    out_spe = model.predict(hsi, bgr)

    out_spe = np.squeeze(out_spe, axis=0)
    for i in np.arange(30):
        plt.matshow(out_spe[:,:,i])
        plt.show()
    sio.savemat('/home/chl/DataSet/datasets/realimage/2/byx_res.mat', {'spe': out_spe})

    print('ok!!!')

