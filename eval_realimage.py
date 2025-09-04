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
from PIL import Image
import h5py
import hdf5storage
'''
进行加载训练集图像 进行验证和存储
'''
os.environ['CUDA_VISIBLE_DEVICES'] = '1'


data1_path = '/home/chl/DataSet/datasets/realimage/1/pic1_BF_result.mat' #spe
data2_path = '/home/chl/DataSet/datasets/realimage/1/rgb_uint8.bmp' #rgb

save_path = './Results/X8/eval/eval_realimage/'  # The save path of Reconstructed HSI
if not os.path.exists(save_path):
    os.mkdir(save_path)

model = torch.load('./Models/CAVE_X8/model_14.pth')

F = open(save_path + 'result.txt', 'w+')

Time_Sum = 0

start_time = time.time()

data1 = h5py.File(data1_path, 'r')
data1 = data1['UP_HSI']
min_val = np.min(data1)
max_val = np.max(data1)
data1 = (data1 - min_val) / (max_val - min_val)#21 1120 880
data1 = np.transpose(data1, [2, 1, 0])

UP_HSI = torch.unsqueeze(torch.from_numpy(data1), 0).type(torch.cuda.FloatTensor)

# Loading the HR MSI
data2 = Image.open(data2_path)
data2 = np.array(data2)
min_val = np.min(data2)
max_val = np.max(data2)
data2 = (data2 - min_val) / (max_val - min_val)
data2 = np.transpose(data2, [2, 0, 1]) #3 1120 880
HR_MSI = torch.unsqueeze(torch.from_numpy(data2), 0).type(torch.cuda.FloatTensor)

Input_1 = HR_MSI
Input_2 = torch.cat((UP_HSI, HR_MSI), 1)
Input_3 = UP_HSI
_, _, h, w = Input_3.size()

block_size = 440
stride_x = 440
stride_y = 440
output = torch.empty_like(Input_3) # 1 31 1120 880
count_map = torch.empty_like(Input_3)
for i in [0, 220, 441]: #列
        for j in [0, 220, 440, 681]: #行
            print(i, j)
            block1 = Input_1[:, :, j:j + block_size, i:i + block_size]
            block2 = Input_2[:, :, j:j + block_size, i:i + block_size]
            block3 = Input_3[:, :, j:j + block_size, i:i + block_size]
            with torch.no_grad():
                pred = model(block1, block2, block3)  # 通过模型预测
                output[:, :,  j:j + block_size, i:i + block_size] += pred  # 累积预测结果
                count_map[:, :, j:j + block_size, i:i + block_size] += 1  # 累积计数
                # print(output[:, :,  j:j + block_size, i:i + block_size])

output = output / count_map
output = torch.squeeze(output)
out = output.detach().cpu().numpy()
print(out[1, 680:1120, 440:880])
input()
plt.imshow(out[1, :, :], cmap='gray')
plt.show()  # 显示图像
D = {}
D['RE'] = np.array(out)
sio.savemat(save_path + 'real_pic1.mat', D)
total_time = time.time() - start_time
Time_Sum += total_time
print('Total Time Used: {}.'.format(total_time))
F.write('Total Time Used: {}.\n\n\n'.format(total_time))

F.close()



