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
import Dataset_Unspervised
from tqdm import tqdm
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

data1_path = 'D:/chl/dataset2/X8/LR_Correct_MC11_S0.5_LeakyRelu2/'  # LR_HSI path
data2_path = 'D:\chl\dataset2\CAVEmat\CAVERGB_to1//'  # HR_MSI path
GT_path = 'D:\chl\dataset2\CAVEmat\CAVE_to1/'  # HR HSI path
CCD_sesan_path = 'D:\chl\dataset2\X8\SPF_CCD_MC11_S0.5/'

data_path = '../../../DataSet/dataset2/X8/SPF_CCD_MC10_S0.5/'
data2_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVERGB_to1/'
# data_path = '../../DataSet/dataset2/X8/SPF_CCDs/'
save_path = './Results/Correct_Un3/'  # The save path of Reconstructed HSI

if not os.path.exists(save_path):
    os.mkdir(save_path)
learnrate = 1e-4
steps = 1000
L1Loss = nn.L1Loss()
cosine_loss_fn = torch.nn.CosineEmbeddingLoss()
F = open(save_path + 'result.txt', 'w+')
F.write('The whole result of this experiment is here:\n\n\n')

PSNR_SUM = 0
SAM_SUM = 0
SSIM_SUM = 0
Time_Sum = 0

device = torch.device("cuda")
# Net = torch.load("./Results/LenetLeakyRelu_2/450_CorrNet.pth")
Net = LeNet5().cuda()
Net2 = B_Sesan().cuda()
Net3 = Pred_d().cuda()
P = sio.loadmat('P_N_V2.mat')
P = Variable(torch.unsqueeze(torch.from_numpy(P['P']), 0)).type(torch.cuda.FloatTensor)

optimizer = torch.optim.Adam(Net.parameters(), lr=1e-5)
optimizer2 = torch.optim.Adam(Net2.parameters(), lr=1e-5)
optimizer3 = torch.optim.Adam(Net3.parameters(), lr=1e-5)
TrainDataset = Dataset_Unspervised.CCD_Dataset(data_path, 1, 48, trainable=True)
TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=1, shuffle=True, pin_memory=False, num_workers=1)
print("train ok")
TestDataset = Dataset_Unspervised.CCD_Dataset(data_path, 1, 3072, trainable=False)
TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=True, pin_memory=False)
print("test ok")
index = 0
Pred_sesan = torch.zeros(1, 1, 48, 48).cuda()
for i in range(steps):
    processBar = tqdm(TrainDataLoader, unit='step')

    for (batch_X, batch_Y, batch_Z) in processBar:
        if torch.cuda.is_available():
            batch_X = batch_X.cuda()
            batch_Y = batch_Y.cuda()#[1 31 1]
            batch_Z = batch_Z.cuda() #[1 3 1 1]
        Pred_X = Net(batch_X)  #[1, 31, 1]
        # print(batch_Z.size())
        # print(batch_Y.size())
        # input()
        maxLR = torch.max(batch_X, 3).values #[1 1 48]
        maxLR = torch.reshape(maxLR,[1, 48])[:, 6:37]

        Pred_X = Pred_X.unsqueeze(3)
        Pred_LR = torch.reshape(Pred_X,[1, 31])


        p_LRHSI = torch.reshape(
            torch.matmul(P, torch.reshape(Pred_X,
                                          (Pred_X.shape[0], Pred_X.shape[1], Pred_X.shape[2] * Pred_X.shape[3]))),
            (Pred_X.shape[0], batch_Z.shape[1], batch_Z.shape[2], batch_Z.shape[3]))

        Tar = torch.tensor([1]).cuda()
        p_LRHSI1 = torch.reshape(p_LRHSI, [1, 3])
        batch_Z1 = torch.reshape(batch_Z, [1, 3])


        # print(Pred_X.size()) #[1, 31, 1, 1]
        # input()
        Sesan_X = Net2(Pred_X)
        zuobiao_x = torch.linspace(6, 67, 37).cuda()

        Pred_sesan = Net3(Sesan_X, Pred_sesan, zuobiao_x)
        Loss = L1Loss(p_LRHSI, batch_Z)  #+ cosine_loss_fn(p_LRHSI1, batch_Z1, Tar)
        optimizer.zero_grad()
        Loss.backward(retain_graph=True)
        optimizer.step()
        processBar.set_description("[%d/%d] Loss: %.8f" % (i, steps, Loss.item()))
    if i % 50 == 0:
        with torch.no_grad():
            for num, (batch_X, batch_Y, batch_Z) in enumerate(TestDataLoader):
                if torch.cuda.is_available():
                    batch_X = batch_X.cuda()
                    batch_Y = batch_Y.cuda()
                    batch_Z = batch_Z.cuda()
                # Pred_X = Net(batch_X)

                Pred_X = torch.zeros([batch_Y.size()[0], batch_Y.size()[1], batch_Y.size()[2]]).cuda() # (1,31*64,64)
                for ii in range(batch_X.shape[2] // 48):
                    for jj in range(batch_X.shape[3] // 48):
                        Pred_X[:, ii * 31:ii * 31 + 31, jj:jj+1] =Net(batch_X[:, :, ii * 48 :ii * 48 + 48, jj * 48 :jj * 48+48])

                Loss = L1Loss(Pred_X, batch_Y)
                print('Loss: ', Loss.item())


                PSNR_SUM = PSNR_GPU(Pred_X.cpu(), batch_Y.detach().cpu())
                SAM_SUM = SAM_GPU(Pred_X.cpu(), batch_Y.detach().cpu())
                SSIM_SUM = ssim_GPU(Pred_X.unsqueeze(0), batch_Y.detach().unsqueeze(0))

                # SSIM_SUM += ssim_GPU(Pred_X, batch_Y.detach())
                # PSNR_SUM += PSNR_GPU(Pred_X.cpu().squeeze(0), batch_Y.detach().cpu().squeeze(0))
                # SAM_SUM += SAM_GPU(Pred_X.squeeze(0), batch_Y.detach().squeeze(0))
                # SSIM_SUM += ssim_GPU(Pred_X.unsqueeze(0), batch_Y.detach().unsqueeze(0))
        D = {}
        D['batch_X'] = np.array(batch_X.detach().cpu())
        D['batch_Y'] = np.array(batch_Y.detach().cpu())
        D['Pred_X'] = np.array(Pred_X.detach().cpu())
        sio.savemat(save_path + str(i) + '_D.mat', D)
        torch.save(Net, save_path + str(i) + '_CorrNet.pth')

        print('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM/(num +1), SAM_SUM/(num +1), SSIM_SUM/(num +1)))
        F.write('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM/(num +1), SAM_SUM/(num +1), SSIM_SUM/(num +1)))

        #

        # F.write('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM, SAM_SUM, SSIM_SUM))
        # processBar.set_description("[%d/%d] Loss: %.4f, PSNR: %.4f, SAM: %.4f, SSIM: %.4f" %
        #                            (i, steps, Loss.item(), PSNR_SUM.item(), SAM_SUM.item(),
        #                             SSIM_SUM.item()))
processBar.close()
F.close()


