#这个是对光谱混叠波段进行融合的网络
#2023/9/2

import torch
import numpy as np
import scipy.io as sio
from Spa_downs import *
from loadDataset_Batch3 import *
from torch.utils.data import DataLoader
from torch.autograd import Variable
import time
import os
import matplotlib.pyplot as plt
from torch.nn.functional import upsample
from ThreeBranch_beifen import *
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'


lr = 1e-4
batch_size=6
factor = 8
save_path = './Models/CAVE_X8_E_LRS/'

model = ThreeBranch_Net().cuda()

Train_image_num = 12   # CAVE:12, Harvard:20, ICLV:20

dataset = LoadDataset(Path='/home/chl/DataSet/dataset_LRS/cavedataset_LRS/', datasets='CAVE', patch_size=128, stride=64, Data_Aug=False, up_mode='bicubic', Train_image_num=Train_image_num)
data_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, num_workers=8)

#loss & optimizer
L1 = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

#spatial and spectral downsampler
P = sio.loadmat('P_chl.mat')
P = Variable(torch.unsqueeze(torch.from_numpy(P['P']),0)).type(torch.cuda.FloatTensor)

#Five pairs parameters of blur kernel.
WS = [[7,1/2], [8,3], [9,2], [13,4], [15,1.5]]

#learning rate decay
def LR_Decay(optimizer, n):
    lr_d = lr * (0.7**n)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr_d


n = 0

start_time = time.time()

f = open(save_path +'loss.txt', 'w+')
f.write('The total loss, loss1, loss2 is : \n\n\n')


#Training

for epoch in range(150):
    print('*'*10, 'The {}th epoch for training with DataAug_noSkip_3KS.'.format(epoch+1), '*'*10)
    running_loss = 0  #the total loss
    running_loss1 = 0
    running_loss2 = 0
    running_loss3 = 0
    for iteration, (Data, LR, RGB) in enumerate(data_loader, 1):

        GT = Data.type(torch.cuda.FloatTensor)
        LR_HSI = LR.type(torch.cuda.FloatTensor)
        HR_MSI = RGB.type(torch.cuda.FloatTensor)

        #Generate the HR_MSI
        #HR_MSI = torch.matmul(P,GT.reshape(-1,GT.shape[1],GT.shape[2]*GT.shape[3])).reshape(-1,3,GT.shape[2],GT.shape[3])
        #Generate the UP_HSI
        UP_HSI = upsample(LR_HSI, (GT.shape[2],GT.shape[3]), mode='bilinear')
        Input_1 = Variable(HR_MSI, requires_grad=False).type(torch.cuda.FloatTensor)
        Input_2 = Variable(torch.cat((UP_HSI,HR_MSI),1), requires_grad=False).type(torch.cuda.FloatTensor)
        Input_3 = Variable(UP_HSI, requires_grad=False).type(torch.cuda.FloatTensor)

        #Get the Output of Fusion model
        out = model(Input_1, Input_2, Input_3)

        loss = L1(out, GT)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.data.cpu()

    if epoch%10 == 0:
        LR_Decay(optimizer, n)
        n += 1
        print('Adjusting the learning rate by timing 0.8.')


    print('*'*10, 'The loss is {:.4f}.'.format(running_loss), '*'*10)
    f.write('The loss at {}th epoch is{:.4f}.\n'.format(epoch, running_loss))


    if epoch%10 == 9:
        torch.save(model, save_path+'model_'+str(int(epoch/10))+'.pth')

T = time.time()-start_time

print('Total training time is {}'.format(T))
f.write('Total traing time is {}.\n'.format(T))

f.close()

