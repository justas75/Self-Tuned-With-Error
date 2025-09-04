import torch
import numpy as np
import scipy.io as sio
from torch.autograd import Variable
import os
from function import *
import torch.nn as nn
from torch.nn.functional import upsample
from Spa_downs import *
import time
from SSIM import *
import matplotlib.pyplot as plt
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

'''
用于通过矫正网络的参数，对色散的CCD图像矫正，生成矫正后的LRHSI 仿真
'''
names_CAVE_test =['fake_and_real_strawberries', 'fake_and_real_lemon_slices','cloth','fake_and_real_food',
 'photo_and_face','jelly_beans', 'chart_and_stuffed_toy',
 'oil_painting','glass_tiles', 'cd', 'fake_and_real_sushi', 'flowers',
 'pompoms','superballs', 'paints','sponges', 'feathers', 'face',
 'beads','watercolors']

data1_path = '/home/chl/DataSet/dataset_LRS/E_CCD_lrS_eval/' #CCD图像的路径
CorrectNet = torch.load('./Results/X8/CorrNet_ElrS/700_CorrNet.pth') #矫正网络的参数
save_path = '/home/chl/DataSet/dataset_LRS/C_LRHSI_lsS_eval1/' #矫正后LRHSI
bands = 10
if not os.path.exists(save_path):
    os.mkdir(save_path)
for name in names_CAVE_test:
    print(name)
    data1 = sio.loadmat(data1_path + name + '_7_CCD.mat') #这里根据CCD图像的后缀名更改
    data1 = np.reshape(data1['CCD'], (1, 1, data1['CCD'].shape[0], data1['CCD'].shape[1]))
    data1 = data1.astype(np.float32)
    CCD_Incliend = torch.from_numpy(data1).type(torch.cuda.FloatTensor)
    LR_HSI = torch.zeros([bands, 64, 64]).cuda()
    with torch.no_grad():
        for ii in range(CCD_Incliend.shape[2] // 48):
            for jj in range(CCD_Incliend.shape[3] // 48):
                with torch.no_grad():
                    batch_X = CCD_Incliend[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48]
                    batch_pre = CorrectNet(batch_X)
                    LR_HSI[:, ii, jj] = torch.squeeze(batch_pre)
                    #LR_HSI[:, ii, jj] = torch.squeeze(torch.flip(batch_pre, dims=[1]))

    D = {}
    LR_HSI = torch.squeeze(LR_HSI)
    D['LR_HSI'] = np.array(LR_HSI.detach().cpu())
    sio.savemat(save_path + name + '_LR.mat', D)