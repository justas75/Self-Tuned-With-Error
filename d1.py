'''
这里是由矫正好的CCD退化为色散的CCD的物理模型代码
'''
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


class D_model(nn.Module):
    def __init__(self):
        super(D_model, self).__init__()
        # self.a = torch.rand(1, requires_grad=True).cuda()
        # self.__parameters = dict(a=self.a)
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        x = self.linear(x)
        return x
    # def parameters(self, recurse=True):
    #     r"""...
    #     """
    #     for name, param in self.named_parameters(recurse=recurse):
    #         yield param


if __name__ == '__main__':
    data_path = r'D:/chl/dataset2/X8/SPF_CCDs/'
    save_path = r'./Results/X8/D_model/'

    if not os.path.exists(save_path):
        os.mkdir(save_path)
    steps = 500
    L1Loss = nn.L1Loss()
    F = open(save_path + 'result.txt', 'w+')
    F.write('The whole result of this experiment is here:\n\n\n')

    Time_Sum = 0

    device = torch.device("cuda")
    Net = D_model().cuda()

    optimizer = torch.optim.Adam(Net.parameters(), lr=1e-5)

    data1 = sio.loadmat(data_path + 'real_and_fake_apples_LR_MC10_S0.5.mat')
    X = torch.from_numpy(data1['CCD_GT']).type(torch.cuda.FloatTensor)
    Y = torch.from_numpy(data1['CCD']).type(torch.cuda.FloatTensor)
    X = X[:, :]
    Y = Y[:, :]
    # print(X.size()) # torch.Size([1, 1, 3072, 3072])

    for step in range(1, steps):

        PSNR_SUM = 0
        SAM_SUM = 0
        SSIM_SUM = 0

        b0 = torch.zeros(3, 3, 31).cuda()
        b = torch.zeros(3, 3).cuda()
        b2 = b0
        CCD_1 = torch.zeros_like(X)
        X_0 = torch.split(X, 48, dim=0)
        maxchange0 = 10
        stride = 0.5
        for i in range(len(X_0)):
            aa = torch.split(X_0[i], 48, dim=1)
            changemax = maxchange0
            len1 = len(aa)
            for j in range(len1 // 2):
                begin = time.clock()
                j2 = len1 - j - 1
                batch_X = aa[j]
                batch_X2 = aa[len1 - j - 1]
                changemax = changemax
                change = max(changemax, 0)

                w = torch.zeros(48, 48, 31).cuda()
                w2 = w
                batch_X = batch_X.to_sparse()
                indice = batch_X.coalesce().indices()  # torch.Size([2, 31])
                indice = torch.flip(indice, dims=[1])

                val = batch_X.coalesce().values()
                val2 = batch_X2.to_sparse().coalesce().values()

                d = torch.linspace(0, change, 31).cuda()

                indice_xx = indice[-2, :].int()
                indice_yreal = indice[-1, :] + d
                indice_yint = indice_yreal.int()
                indice_y2real = indice[-1, :] - d
                indice_yint2 = indice_y2real.int()
                sigma = 2

                for ii in range(-1, 2):
                    for jj in range(-1, 2):
                        b0[ii + 1, jj + 1, :]= torch.exp( -(pow(ii, 2) + pow((jj + indice_yint - indice_yreal), 2))  /  (2 * pow(sigma, 2)) )
                        b2[ii + 1, jj + 1, :] = torch.exp( -(pow(ii, 2) + pow((jj + indice_yint2 - indice_y2real), 2)) / (2 * pow(sigma, 2)))

                for c in range(31):
                    indice_x = indice_xx[c]
                    indice_y = indice_yint[c]
                    indice_y2 = indice_yint2[c]
                    b0[:,:,c] = b0[:,:,c] / b0[:,:,c].sum()
                    w[indice_x - 1:indice_x + 2, indice_y - 1:indice_y + 2, c] = b0[:,:,c]
                    w2[indice_x - 1:indice_x + 2, indice_y2 - 1:indice_y2 + 2, c] = b2[:, :, c]


                block_new1 = torch.matmul(w, val)
                # print("block_new1: ", block_new1.to_sparse())
                # input()
                block_new2 = torch.matmul(w2, val2)
                # print("block_new2: ", block_new2.to_sparse())
                # input()
                CCD_1[i * 48:i * 48 + 48, j * 48:j * 48 + 48] = block_new1
                CCD_1[i * 48:i * 48 + 48, j2 * 48:j2 * 48 + 48] = block_new2

                end = time.clock()
                print("time: ", end - begin)
        print("CCD_1.size() ", CCD_1.size())

        D = {}
        D['predccd'] = np.array(CCD_1.detach().cpu())
        sio.savemat(save_path + str(step) + '_CCD_1.mat', D)
        # torch.save(Net, save_path + str(i) + '_CorrNet.pth')
        num = 0
        print('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM / (num + 1), SAM_SUM / (num + 1),
                                                                          SSIM_SUM / (num + 1)))
        F.write('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM / (num + 1), SAM_SUM / (num + 1),
                                                                            SSIM_SUM / (num + 1)))
    F.close()


