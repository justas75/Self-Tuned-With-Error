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
'''
用于测试融合后网络的psnr
'''
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
names_CAVE_test = [
    'real_and_fake_apples', 'superballs', 'chart_and_stuffed_toy', 'hairs',  'fake_and_real_lemons',
    'fake_and_real_lemon_slices', 'fake_and_real_sushi', 'egyptian_statue', 'glass_tiles', 'jelly_beans',
    'fake_and_real_peppers', 'clay', 'pompoms', 'watercolors', 'fake_and_real_tomatoes', 'flowers', 'paints',
    'photo_and_face', 'cloth', 'beads'
]

data1_path = '/home/chl/DataSet/dataset1/X8/LR_Correct_MC10_S0.5/'  # LR_HSI path
data2_path = '/home/chl/DataSet/CAVERGB/'  # HR_MSI path
GT_path = '/home/chl/DataSet/dataset1/CAVEmat_1/'  # HR HSI path
names = names_CAVE_test


save_path = './Results/CAVE_X8_Correct_VGG_MC10_S0.5/'
if not os.path.exists(save_path):
    os.mkdir(save_path)

# Loading the pre-trained fusion model
model = torch.load('./Models/CAVE_X8_Correct_VGG_MC10_S0.5/model_19.pth')

steps = 1500  # The total epoches of adaptation
factor = 8  # Up-sample scale factor
lr = 9e-5  # learning rate of adaptor network
lr_da = 1e-4  # laerning rate of blur kernel net
WD = 1e-3  # Weight decay of adaptor network
WD_Dspa = 1e-5  # Weight decay of blur kernel network

# Loss function
L1Loss = nn.L1Loss()

k = 1

F = open(save_path + 'result.txt', 'w+')
F.write('The whole result of this experiment is here:\n\n\n')

PSNR_SUM = 0
SAM_SUM = 0
SSIM_SUM = 0
Time_Sum = 0

for name in names:

    start_time = time.time()

    print('*' * 10, 'Proceding the {}th image {}.'.format(k, name), '*' * 10)
    F.write('Proceding the {}th image {}.\n'.format(k, name))
    k += 1

    # Loading the HR HSI
    GT = sio.loadmat(GT_path + name + '.mat')
    GT = torch.from_numpy(GT['data']).type(torch.cuda.FloatTensor)
    GT = GT / (torch.max(GT) - torch.min(GT))
    # Loading the LR HSI
    data1 = sio.loadmat(data1_path + name + '.mat')
    LR_HSI = torch.unsqueeze(torch.from_numpy(data1['LR_HSI']), 0).type(torch.cuda.FloatTensor)
    # Loading the HR MSI
    data2 = sio.loadmat(data2_path + name + '_RGB.mat')
    HR_MSI = torch.unsqueeze(torch.from_numpy(data2['HR_MSI']), 0).type(torch.cuda.FloatTensor)
    # Up-sampling the LR_HSI as one of the Input
    UP_HSI = upsample(LR_HSI, (HR_MSI.shape[2], HR_MSI.shape[3]), mode='bilinear').type(torch.cuda.FloatTensor)
    Input_1 = HR_MSI
    Input_2 = torch.cat((UP_HSI, HR_MSI), 1)
    Input_3 = UP_HSI

    # Generating the first step output from the pre-trained Fusion model
    with torch.no_grad():
        Input = model(Input_1, Input_2, Input_3)
    Loss = L1Loss(Input, GT)
    Input1 = torch.squeeze(Input)
    psnr = PSNR_GPU(GT.cpu(), Input1.detach().cpu())
    sam = SAM_GPU(GT, Input1.detach())
    ssim = ssim_GPU(GT.unsqueeze(0), Input1.unsqueeze(0).detach())


    print('At the fusionNet the Loss,PSNR,SAM,SSIM are {1:.8f}, {2:.2f}, {3:.2f}, {4:.4f}.'.format(k, Loss, psnr, sam,
                                                                                                   ssim))
    F.write(
        'At the fusionNet the Loss, PSNR, SAM, SSIM are {1:.2f}, {2:.2f}, {3:.4f}, {4:.4f}.\n'.format(k, Loss, psnr,
                                                                                                      sam, ssim))
    PSNR_SUM += psnr
    SAM_SUM += sam
    SSIM_SUM += ssim
    D = {}

    D['RE'] = np.array(Input.detach().cpu())
    sio.savemat(save_path + name + '_fusion.mat', D)
    total_time = time.time() - start_time
    Time_Sum += total_time
    print('Total Time Used: {}.'.format(total_time))
    F.write('Total Time Used: {}.\n\n\n'.format(total_time))
print('The average PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM / 20, SAM_SUM / 20, SSIM_SUM / 20))
F.write('The average PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM / 20, SAM_SUM / 20, SSIM_SUM / 20))
print('The average time & total time  is : {}, {}'.format(Time_Sum / 20, Time_Sum))
F.close()



