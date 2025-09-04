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
import Dataset
from tqdm import tqdm
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
'''
2023/3/9
学习从SPF_CCD_MC11_S0.5到LR_Correct_MC11_S0.5_LeakyRelu2的网络参数
2022/3/24
学习从不同偏移度的x和y里面提取观测 学习矫正网络
'''
data_path = '/home/chl/DataSet/datasets/LRHSI_Sences/sences_group3/'
save_path = './Results/CorrectNet/Net_sences_group3/'

if not os.path.exists(save_path):
    os.mkdir(save_path)

steps = 2002
L1Loss = nn.L1Loss()
L2Loss = nn.MSELoss()
F = open(save_path + 'result.txt', 'w+')
F.write('The whole result of this experiment is here:\n\n\n')

PSNR_SUM = 0
SAM_SUM = 0
SSIM_SUM = 0
Time_Sum = 0

device = torch.device("cuda")
Net = Net().cuda()
# Net = torch.load('./Results/CorrectNet/Net_sences_group/1000_CorrNet.pth')

optimizer = torch.optim.Adam(Net.parameters(), lr=1e-5)

TestDataset = Dataset.CCD_Dataset(data_path, 1, 3072, trainable=False)
TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=False, pin_memory=False, num_workers=8)
print("test ok")

TrainDataset = Dataset.CCD_Dataset(data_path, 1, 48, trainable=True)
TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=1, shuffle=True, pin_memory=False, num_workers=8)
print("train ok")

index = 0

for i in range(1, steps):
    processBar = tqdm(TrainDataLoader, unit='step')
    for (batch_X, batch_Y) in processBar:

        if torch.cuda.is_available():

            batch_X = batch_X.cuda()
            batch_Y = batch_Y.cuda()  #

        Pred_X = Net(batch_X)
        # print(Pred_X.size())  #torch.Size([1, 31, 1])
        # print(batch_Y.size()) #torch.Size([1, 31, 1])
        #
        index = index+1

        cosine_similarity = torch.nn.functional.cosine_similarity(Pred_X, batch_Y, dim=1)
        sam = torch.acos(cosine_similarity) * (180 / 3.14159265358979323846) #1,1 ->
        # print(L2Loss(Pred_X, batch_Y)) #结果为标量 torch.float32
        # print(sam.squeeze(0).squeeze(0))
        # # print(sam.item().size())
        # input()
        Loss = L2Loss(Pred_X, batch_Y) * 10000 + 10 * sam.squeeze(0).squeeze(0)
        # print(Loss.size())

        optimizer.zero_grad()
        Loss.backward(retain_graph=True)
        optimizer.step()
        processBar.set_description("[%d/%d] Loss: %.8f" % (i, steps, Loss.item()))

    if(i%100 == 0):
        with torch.no_grad():
            for num, (batch_X, batch_Y) in enumerate(TestDataLoader):
                if(num>1):
                    break
                if torch.cuda.is_available():
                    batch_X = batch_X.cuda()
                    batch_Y = batch_Y.cuda()

                Pred_X = torch.zeros([batch_Y.size()[0], batch_Y.size()[1], batch_Y.size()[2]]).cuda()
                for ii in range(batch_X.shape[2] // 48):
                    for jj in range(batch_X.shape[3] // 48):
                        Pred_X[:, ii * 31:ii * 31 + 31, jj:jj+1] =Net(batch_X[:, :, ii * 48 :ii * 48 + 48, jj * 48 :jj * 48+48])

                Loss = L2Loss(Pred_X, batch_Y) #1 1984 64
                print('Loss: ', Loss.item())
                # cosine_similarity = torch.nn.functional.cosine_similarity(Pred_X, batch_Y, dim=1)
                # sam = torch.acos(cosine_similarity) * (180 / 3.14159265358979323846)
                # print('sam: ', sam.item())
                SAM_SUM = SAM_GPU(Pred_X.cpu(), batch_Y.detach().cpu())
                PSNR_SUM = PSNR_GPU(Pred_X.cpu(), batch_Y.detach().cpu())
                SSIM_SUM = ssim_GPU(Pred_X.detach().unsqueeze(0), batch_Y.detach().unsqueeze(0))

                print('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM ,
                                                                                  SAM_SUM,
                                                                                  SSIM_SUM))
                F.write('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}\n'.format(PSNR_SUM ,
                                                                                  SAM_SUM,
                                                                                  SSIM_SUM))
            D = {}
            D['batch_X'] = np.array(batch_X.detach().cpu())
            D['batch_Y'] = np.array(batch_Y.detach().cpu())
            D['Pred_X'] = np.array(Pred_X.detach().cpu())
            sio.savemat(save_path + str(i) + '_D.mat', D)
            torch.save(Net, save_path + str(i) + '_CorrNet.pth')


processBar.close()
F.close()

