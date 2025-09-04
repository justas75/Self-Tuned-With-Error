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
比较通过全部训练的psnr  与 加载LR数据训练的psnr 不同
'''
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# names_CAVE_test = ['watercolors']

names_CAVE_test = ['photo_and_face']

data1_path = '/home/chl/DataSet/dataset2/CAVEmat/LR_Correct_MC11_S0.5_test0308_leakyRelu2/'
data2_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVERGB_to1/'
GT_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVE_to1/'
CCD_sesan_path = '/home/chl/DataSet/dataset2\X8\SPF_CCD_MC11_S0.5/'
# data1_path = 'D:/chl/dataset2/X8/LR_Correct_MC11_S0.5_LeakyRelu2/'  # LR_HSI path
# data2_path = 'D:\chl\dataset2\CAVEmat\CAVERGB_to1//'  # HR_MSI path
# GT_path = 'D:\chl\dataset2\CAVEmat\CAVE_to1/'  # HR HSI path
# CCD_sesan_path = 'D:\chl\dataset2\X8\SPF_CCD_MC11_S0.5/'
names = names_CAVE_test

#'./Results/CAVE_X8_MC10_S0.5/'
save_path = './Results/Adapt_total/'  # The save path of Reconstructed HSI
if not os.path.exists(save_path):
    os.mkdir(save_path)

# Loading the pre-trained fusion model
model = torch.load('./Final\CAVE_Fusion_MC11/model_14.pth')


# for name,param in SesanNet.state_dict(keep_vars=True).items():
#     param.requires_grad = False
steps = 3000  # The total epoches of adaptation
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

    SesanNet = B_Sesan2().cuda()
    optimizer_sesan = torch.optim.Adam([{'params': SesanNet.parameters(), 'initial_lr': lr}], lr=lr_da,
                                       weight_decay=WD_Dspa)
    Net2 = B_Sesan2().cuda()
    Net3 = DeformConv2d2().cuda()
    optimizer2 = torch.optim.Adam(Net2.parameters(), lr=1e-5)
    optimizer3 = torch.optim.Adam(Net3.parameters(), lr=1e-5)

    # Learnable spatial downsampler
    KS = 32
    kernel = torch.rand(1, 1, KS, KS)
    kernel[0, 0, :, :] = torch.from_numpy(get_kernel(factor, 'gauss', 0, KS, sigma=0.5))
    Conv = nn.Conv2d(1, 1, KS, factor)
    Conv.weight = nn.Parameter(kernel)
    dow = nn.Sequential(nn.ReplicationPad2d(int((KS - factor) / 2.)), Conv)
    downs = Apply(dow, 1).cuda()
    optimizer_d = torch.optim.Adam(downs.parameters(), lr=lr_da, weight_decay=WD_Dspa)

    print('*' * 10, 'Proceding the {}th image {}.'.format(k, name), '*' * 10)
    F.write('Proceding the {}th image {}.\n'.format(k, name))
    k += 1

    CCD_sesan = sio.loadmat(CCD_sesan_path + name + '_LR_MC11_S0.5.mat')
    CCD_sesan = torch.from_numpy(CCD_sesan['CCD']).type(torch.cuda.FloatTensor)
    CCD_sesan = torch.reshape(CCD_sesan,[1, 1, CCD_sesan.size()[0], CCD_sesan.size()[1]])

    # Loading the HR HSI
    GT = sio.loadmat(GT_path + name + '.mat')
    GT = torch.from_numpy(GT['data']).type(torch.cuda.FloatTensor)
    GT = GT / (torch.max(GT) - torch.min(GT))
    # Loading the LR HSI
    data1 = sio.loadmat(data1_path + name + '.mat')
    LR_HSI = torch.unsqueeze(torch.from_numpy(data1['LR_HSI_LeakyRelu2']), 0).type(torch.cuda.FloatTensor)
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

        D_HSI = downs(out)  #torch.Size([1, 31, 64, 64])
        # deConvn1 = nn.ConvTranspose2d(31, 31, kernel_size=3, stride=3, padding=0)
        # out = deConvn1(deConv_HSI)
        # input()
        #1 1 64*48 64*48
        # D_CCD = get_CCD_form_LRHSI(D_HSI)
        D_LRHSI_sesan = SesanNet(D_HSI)
        # print("D_LRHSI_sesan.size(): ", D_LRHSI_sesan.size())
        D_CCD_sesan = get_CCD_form_deConv_LRHSI(D_LRHSI_sesan)
        # print("D_CCD_sesan.size(): ", D_CCD_sesan[:, :, 0:3072//4, :].size())
        Pred_Sesan = Net3(D_CCD_sesan[:, :, 0:3072//4, :])
        # print("Pred_Sesan.size(): ", Pred_Sesan.size())
        # input()
        D_MSI = torch.reshape(
            torch.matmul(P, torch.reshape(out, (out.shape[0], out.shape[1], out.shape[2] * out.shape[3]))),
            (out.shape[0], HR_MSI.shape[1], HR_MSI.shape[2], HR_MSI.shape[3]))

        Loss = L1Loss(D_HSI, LR_HSI) + L1Loss(D_MSI, HR_MSI) + L1Loss(Pred_Sesan, CCD_sesan[:, :, 0:3072//4, :])

        optimizer.zero_grad()
        optimizer_d.zero_grad()
        optimizer_sesan.zero_grad()
        optimizer3.zero_grad()

        Loss.backward()

        optimizer.step()
        optimizer_d.step()
        optimizer_sesan.step()
        optimizer3.step()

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



