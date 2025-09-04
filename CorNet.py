# 2023/12/32
# 通过该网络 学习给cave图像添加滤波核之后去模糊的效果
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
from torch.utils.tensorboard import SummaryWriter

save_path = './Results/X8/Real_train19/'
image_dir = "/home/chl/DataSet/datasets/lrspfcave5"
writer = SummaryWriter(log_dir="./pic19")


if not os.path.exists(save_path):
    os.mkdir(save_path)

steps = 205
MseLoss = nn.MSELoss()
SAMLoss = CosineSimilarityLoss().cuda()
F = open(save_path + 'result.txt', 'w+')
F.write('The whole result of this experiment is here:\n\n\n')

PSNR_SUM = 0
SAM_SUM = 0
SSIM_SUM = 0
Time_Sum = 0

device = torch.device("cuda")
Net = DeblurNet6().cuda()
optimizer = torch.optim.Adam(Net.parameters())

# 文件名列表
filenames_train = ['balloons', 'clay', 'egyptian_statue', 'fake_and_real_beers',
             'fake_and_real_lemons', 'fake_and_real_peppers', 'fake_and_real_tomatoes', 'hairs',
             'real_and_fake_apples', 'real_and_fake_peppers', 'stuffed_toys', 'thread_spools']

TrainDataset = Dataset.SPFDataset(image_dir, train_prefixes=filenames_train, patch_size_x=14, patch_size_y=220)
TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=1, shuffle=True, pin_memory=False, num_workers=8)

TestDataset = Dataset.SPFDataset(image_dir, train_prefixes=filenames_train, patch_size_x=14, patch_size_y=220,is_train=False)
TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=True, pin_memory=False, num_workers=8)

index = 0


loss_values = []
for i in range(1, steps):
    processBar = tqdm(TrainDataLoader, unit='step')
    epoch_loss = 0
    for batch_X, batch_Y in processBar:
        batch_X, batch_Y = batch_X.cuda(), batch_Y.cuda()
        # print(batch_X.size()) # b c h*5 w*5
        # print(batch_Y.size())# b c h w
        batch_X = batch_X.to(torch.float32)
        batch_Y = batch_Y.to(torch.float32)
        Pred_X = Net(batch_X)

        Loss = MseLoss(Pred_X, batch_Y) + 10 * SAMLoss(Pred_X, batch_Y) + 1e-3 * waveband_loss(Pred_X)

        # Loss = 0.1 * MseLoss(Pred_X, batch_Y) + 100 * SAMLoss(Pred_X, batch_Y) + 1e-5 * waveband_loss(Pred_X)
        # Loss = SAMLoss(Pred_X, batch_Y)
        optimizer.zero_grad()
        Loss.backward(retain_graph=True)
        epoch_loss += float(Loss.item())
        optimizer.step()
        processBar.set_description("[%d/%d] Loss: %.8f" % (i, steps, Loss.item()))

    epoch_loss /= len(TrainDataLoader)
    writer.add_scalar("lOSS", epoch_loss, i)
    loss_values.append(epoch_loss)


    # plt.show()

    if i % 20 == 0:
        torch.save(Net, save_path + str(i) + '_CorrNet_new.pth')
        psnr_values = []
        ssim_values = []
        sam_values = []
        for id, (batch_X, batch_Y) in enumerate(TrainDataLoader):
            batch_X, batch_Y = batch_X.cuda(), batch_Y.cuda()
            batch_X = batch_X.to(torch.float32)
            batch_Y = batch_Y.to(torch.float32)
            with torch.no_grad():
                Pred_X = Net(batch_X)
            batch_Y_new = batch_Y.view(batch_Y.size()[0]*batch_Y.size()[1], batch_Y.size()[2], batch_Y.size()[3])
            Pred_X_new = Pred_X.view(Pred_X.size()[0]*Pred_X.size()[1], Pred_X.size()[2], Pred_X.size()[3])
            psnr_values = PSNR_GPU(batch_Y_new.detach().cpu(), Pred_X_new.cpu()) #三维的 x y c
            sam_values = SAM_GPU(batch_Y_new.detach(), Pred_X_new) #三维的 x y c
            ssim_values = calculate_ssim_gpu(batch_Y.detach(), Pred_X) # 1 c x y

        print('Step: {}, Test PSNR: {}, SSIM: {}, SAM: {}'.format(i, torch.mean(psnr_values), torch.mean(ssim_values),
                                                                      torch.mean(sam_values)))

        # print('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM/(i +1), SAM_SUM/(i +1), SSIM_SUM/(i +1)))
        # F.write('The AVE PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM/(i +1), SAM_SUM/(i +1), SSIM_SUM/(i +1)))



# 保存损失曲线图
plt.figure(figsize=(10, 5))
plt.plot(loss_values, label='Training Loss')
plt.title('Training Loss per Epoch')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
loss_fig_path = os.path.join(save_path, 'loss_curve.png')
plt.savefig(loss_fig_path)
plt.show()

writer.close()
processBar.close()
F.close()


