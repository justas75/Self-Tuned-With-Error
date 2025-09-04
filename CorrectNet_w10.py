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

# data_path = '../../DataSet/Inclined_CCDImages2/'
# save_path = './Results/X8/CorrNet3_2/'  # 保存的网络参数地址
if __name__ == '__main__':
    data_path = r'D:/chl/dataset2/X8/SPF_CCDs/'
    save_path = r'./Results/X8/Lenet5_dataset2_new_t/'

    if not os.path.exists(save_path):
        os.mkdir(save_path)
    steps = 450
    L1Loss = nn.L1Loss()
    F = open(save_path + 'result.txt', 'w+')
    F.write('The whole result of this experiment is here:\n\n\n')

    PSNR_SUM = 0
    SAM_SUM = 0
    SSIM_SUM = 0
    Time_Sum = 0

    device = torch.device("cuda")
    # Net = torch.load("./Results/X8/VGG(all train data)/4_CorrNet.pth")
    # # Net = torch.load("./Results/X8/Lenet5_dataset2/400_CorrNet.pth")

    Net = LeNet5().cuda()

    optimizer = torch.optim.Adam(Net.parameters(), lr=1e-5)


    TestDataset = Dataset.CCD_Dataset(data_path, 1, 3072, trainable=False)
    TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=True, pin_memory=False)
    print("test ok")

    TrainDataset = Dataset.CCD_Dataset(data_path, 1, 48, trainable=True)
    TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=1, shuffle=True, pin_memory=False)
    print("train ok")
    index = 0

    for i in range(steps):
        processBar = tqdm(TrainDataLoader, unit='step')


        for (batch_X, batch_Y) in processBar:

            if torch.cuda.is_available():
                batch_X = batch_X.cuda()
                batch_Y = batch_Y.cuda()

            # print(batch_X.size()) #torch.Size([1, 1, 48, 48])
            # print(batch_Y.size()) #torch.Size([1, 31, 1])
            values, indices = torch.topk(batch_X, 5, dim = 3)
            Pred_X = Net(batch_X)
            index = index+1

            # if index % 1 == 0:
            #     print(Pred_X[0, :, 0])
            #     print(batch_Y[0, :, 0])

            # batch_Y = batch_Y[:, :, 6:6+32, 23:batch_Y.size()[3]:48]

            Loss = L1Loss(Pred_X, batch_Y)*10000
            optimizer.zero_grad()
            Loss.backward(retain_graph=True)
            optimizer.step()
            processBar.set_description("[%d/%d] Loss: %.8f" % (i, steps, Loss.item()))
        # with torch.no_grad():
        #     for num, (batch_X, batch_Y) in enumerate(TestDataLoader):
        #         if num > 2:
        #             break;
        #         if torch.cuda.is_available():
        #             batch_X = batch_X.cuda()
        #             batch_Y = batch_Y.cuda()
        #         # Pred_X = Net(batch_X)
        #         Pred_X = torch.zeros([batch_Y.size()[0], batch_Y.size()[1], batch_Y.size()[2]]).cuda()
        #         for ii in range(batch_X.shape[2] // 48):
        #             for jj in range(batch_X.shape[3] // 48):
        #                 Pred_X[:, ii * 31:ii * 31 + 31, jj:jj+1] =Net(batch_X[:, :, ii * 48 :ii * 48 + 48, jj * 48 :jj * 48+48])
        #         Loss = L1Loss(Pred_X, batch_Y)
        #
        #
        #
        #         #
        #         #单个图像 1 31 1
        #         PSNR_SUM += PSNR_GPU(Pred_X.cpu(), batch_Y.detach().cpu())
        #         SAM_SUM += SAM_GPU(Pred_X.cpu(), batch_Y.detach().cpu())
        #         SSIM_SUM += ssim_GPU(Pred_X.unsqueeze(0), batch_Y.detach().unsqueeze(0))

        if (i%50) == 0:
            # D = {}
            # D['batch_X'] = np.array(batch_X.detach().cpu())
            # D['batch_Y'] = np.array(batch_Y.detach().cpu())
            # D['Pred_X'] = np.array(Pred_X.detach().cpu())
            # sio.savemat(save_path + str(i) + '_D.mat', D)
            torch.save(Net, save_path + str(i) + '_CorrNet.pth')

        # print('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM/(num +1), SAM_SUM/(num +1), SSIM_SUM/(num +1)))
        # F.write('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM/(num +1), SAM_SUM/(num +1), SSIM_SUM/(num +1)))

            #

            # F.write('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM, SAM_SUM, SSIM_SUM))
            # processBar.set_description("[%d/%d] Loss: %.4f, PSNR: %.4f, SAM: %.4f, SSIM: %.4f" %
            #                            (i, steps, Loss.item(), PSNR_SUM.item(), SAM_SUM.item(),
            #                             SSIM_SUM.item()))
    processBar.close()
    F.close()


