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
通过这个 矫正后的LRHSI DIPfintune 2023/3/8
'''
'''
LR_Correct_MC11_S0.5_LeakyRelu2
配合CAVE_X8_Correct
可以实现一个不错的结果
2023/3/9
'''
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
names_CAVE_test = ['fake_and_real_strawberries', 'fake_and_real_lemon_slices','cloth','fake_and_real_food',
 'photo_and_face','jelly_beans', 'chart_and_stuffed_toy',
 'oil_painting','glass_tiles', 'cd', 'fake_and_real_sushi', 'flowers',
 'pompoms','superballs', 'paints','sponges', 'feathers', 'face',
 'beads','watercolors']
# names_CAVE_test = ['jelly_beans', 'chart_and_stuffed_toy',
#  'oil_painting','glass_tiles', 'cd', 'fake_and_real_sushi', 'flowers',
#  'pompoms','superballs', 'paints','sponges', 'feathers', 'face',
#  'beads','watercolors']
# data1_path = '/home/chl/DataSet/dataset2/X8/LR_Correct_MC11_S0.5_LeakyRelu2/'
# data1_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVELR_X8_to1/'
data1_path = '/home/chl/DataSet/datasets/Correct_LRHSI/C_LRHSI_lsS_eval1/'  # LR_HSI path
data2_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVERGB_to1/'  # HR_MSI path
GT_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVE_to1/'  # HR HSI path
names = names_CAVE_test

save_path = './Results/no_use_2/'  # The save path of Reconstructed HSI
if not os.path.exists(save_path):
    os.mkdir(save_path)

# Loading the pre-trained fusion model
# './Models/CAVE_X8_Correct/model_21.pth'
model = torch.load('./Models/CAVE_X8_LRS/model_14.pth')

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
    P = sio.loadmat('P_N_V2.mat')
    P = Variable(torch.unsqueeze(torch.from_numpy(P['P']), 0)).type(torch.cuda.FloatTensor)

    # Learnable spatial downsampler
    KS = 32
    kernel = torch.rand(1, 1, KS, KS)
    kernel[0, 0, :, :] = torch.from_numpy(get_kernel(factor, 'gauss', 0, KS, sigma=3))
    Conv = nn.Conv2d(1, 1, KS, factor)
    Conv.weight = nn.Parameter(kernel)
    dow = nn.Sequential(nn.ReplicationPad2d(int((KS - factor) / 2.)), Conv)
    downs = Apply(dow, 1).cuda()
    optimizer_d = torch.optim.Adam(downs.parameters(), lr=lr_da, weight_decay=WD_Dspa)

    print('*' * 10, 'Proceding the {}th image {}.'.format(k, name), '*' * 10)
    F.write('Proceding the {}th image {}.\n'.format(k, name))
    k += 1

    # Loading the HR HSI
    GT = sio.loadmat(GT_path + name + '.mat')
    GT = torch.from_numpy(GT['data']).type(torch.cuda.FloatTensor)
    GT = GT / (torch.max(GT) - torch.min(GT))
    # Loading the LR HSI
    data1 = sio.loadmat(data1_path + name + '.mat')

    LR_HSI = torch.unsqueeze(torch.from_numpy(data1['LR_HSI']), 0).type(torch.cuda.FloatTensor) #'LR_HSI_LeakyRelu2'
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

    i = 0
    print('At the fusionNet the Loss,PSNR,SAM,SSIM are {1:.8f}, {2:.2f}, {3:.2f}, {4:.4f}.'.format(i, Loss, psnr, sam,
                                                                                                   ssim))
    F.write(
        'At the fusionNet the Loss, PSNR, SAM, SSIM are {1:.2f}, {2:.2f}, {3:.4f}, {4:.4f}.\n'.format(i, Loss, psnr,
                                                                                                      sam, ssim))

    # Defining the adaptor networn
    Net = FineNet_SelfAtt().cuda()
    optimizer = torch.optim.Adam([{'params': Net.parameters(), 'initial_lr': lr}], lr=lr, weight_decay=WD)

    # Train the adaptor network with the unsupervised mode and the output of the last epoch is the
    # reonstructed HR HSI.
    for i in range(steps):

        out = Net(Input)

        D_HSI = downs(out)

        D_MSI = torch.reshape(
            torch.matmul(P, torch.reshape(out, (out.shape[0], out.shape[1], out.shape[2] * out.shape[3]))),
            (out.shape[0], HR_MSI.shape[1], HR_MSI.shape[2], HR_MSI.shape[3]))

        # Unsupervised loss function
        Loss = L1Loss(D_HSI, LR_HSI) + L1Loss(D_MSI, HR_MSI)

        optimizer.zero_grad()
        optimizer_d.zero_grad()

        Loss.backward()

        optimizer.step()
        optimizer_d.step()

        if i % 50 == 0:
            out = torch.squeeze(out)
            psnr = PSNR_GPU(GT.cpu(), out.detach().cpu())
            sam = SAM_GPU(GT, out.detach())
            ssim = ssim_GPU(GT.unsqueeze(0), out.unsqueeze(0).detach())
            print('At the {0}th epoch the Loss,PSNR,SAM,SSIM are {1:.8f}, {2:.2f}, {3:.2f}, {4:.4f}.'.format(i, Loss,
                                                                                                             psnr, sam,
                                                                                                             ssim))
            F.write(
                'At the {0}th epoch the Loss, PSNR, SAM, SSIM are {1:.2f}, {2:.2f}, {3:.4f}, {4:.4f}.\n'.format(i, Loss,
                                                                                                                psnr,
                                                                                                                sam,
                                                                                                                ssim))

    torch.save(downs, save_path + name + '_Dspa.pth')

    PSNR_SUM += PSNR_GPU(GT.cpu(), out.detach().cpu())
    SAM_SUM += SAM_GPU(GT, out.detach())
    SSIM_SUM += ssim_GPU(GT.unsqueeze(0), out.detach())

    torch.save(Net, save_path + name + '_Adaptor.pth')
    D = {}
    out = torch.squeeze(out)
    D['RE'] = np.array(out.detach().cpu())
    sio.savemat(save_path + name + '.mat', D)
    total_time = time.time() - start_time
    Time_Sum += total_time
    print('Total Time Used: {}.'.format(total_time))
    F.write('Total Time Used: {}.\n\n\n'.format(total_time))
print('The average PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM / 20, SAM_SUM / 20, SSIM_SUM / 20))
F.write('The average PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM / 20, SAM_SUM / 20, SSIM_SUM / 20))
print('The average time & total time  is : {}, {}'.format(Time_Sum / 20, Time_Sum))
F.close()



