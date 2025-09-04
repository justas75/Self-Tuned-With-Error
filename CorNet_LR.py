#通过网络生成的参数 转换为低分辨率图像
'''
通过网络生成的参数 转换为低分辨率图像
对于真实的图像 
'''
import os
import torch
import numpy as np
from scipy.io import savemat
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from function import *
import hdf5storage
import matplotlib.pyplot as plt
import os
# torch.cuda.set_device(1)
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

# 加载模型
# model = DeblurNet().cuda()
# model.load_state_dict(torch.load('./Results/X8/FZtrain/1900_CorrNet.pth'))  # 加载模型权重
# model.eval()  # 设置模型为评估模式
model = torch.load('/home/chl/code/UAL-1/UAL-master/Results/X8/Real_train8_2/80_CorrNet_new.pth')

# 文件和路径设置
data_path = '/home/chl/DataSet/datasets/lrspfcave5'  # 数据集路径
save_path = '/home/chl/DataSet/datasets/realimage/2/T_60_3/c/'
# save_path = '/home/chl/DataSet/datasets/realimage/2/T_60_3/c/'  # 保存路径
test_list = ['balloons']
# test_list = ['fake_and_real_strawberries', 'fake_and_real_lemon_slices', 'cloth', 'fake_and_real_food',
#  'photo_and_face', 'jelly_beans', 'chart_and_stuffed_toy',
#  'oil_painting', 'glass_tiles', 'cd', 'fake_and_real_sushi', 'flowers',
#  'pompoms', 'superballs', 'paints', 'sponges', 'feathers', 'face',
#  'beads', 'watercolors']
suffix = '.mat'  # 文件后缀

# 对每个测试图片进行处理
for test in test_list:


    data = hdf5storage.loadmat('/home/chl/DataSet/datasets/realimage/2/T_60_3/spe_kernel.mat')
    # data = hdf5storage.loadmat('/home/chl/DataSet/datasets/lrspfcave5/balloons_241_1.mat')
    img = data['data_spf']
    img = np.transpose(img, (2, 0, 1))
    _, h, w = img.shape # 31 320 320

    #进行最大最小归一化
    min_val = np.min(img)
    max_val = np.max(img)
    img = (img - min_val) / (max_val - min_val)

    # img = img / 255

    output = np.zeros((31, h//5, w//5))
    count_map = np.zeros((31, h // 5, w // 5))

    # stride = 10
    # block_size = 20
    # lr_b_z = block_size//5
    # for i in range(0, w - block_size + 1, stride):
    #     for j in range(0, h - block_size + 1, stride):
    #         block = img[:, j:j + block_size, i:i + block_size]  # 抽取图像块
    #         block_tensor = torch.from_numpy(block).unsqueeze(0).type(torch.cuda.FloatTensor)  # 转换为张量并添加批次维度
    #         print(i,j)
    #         with torch.no_grad():
    #             pred = model(block_tensor)  # 通过模型预测
    #             pred = pred.squeeze().cpu().numpy()  # 去掉批次维度并转换为 numpy 数组
    #             output[:, j // 5:j // 5 + lr_b_z, i // 5:i // 5 + lr_b_z] += pred  # 累积预测结果
    #             count_map[:, j // 5:j // 5 + lr_b_z, i // 5:i // 5 + lr_b_z] += 1  # 累积计数
    # # 计算平均值
    # output /= count_map
    # output = np.clip(output, 0, 1)
    block = img
    block_tensor = torch.from_numpy(block).unsqueeze(0).type(torch.cuda.FloatTensor)
    with torch.no_grad():
        pred = model(block_tensor)  # 通过模型预测
        pred = pred.squeeze().cpu().numpy()  # 去掉批次维度并转换为 numpy 数组
        output = pred  # 累积预测结果

    plt.imshow(output[1, :, :], cmap='gray')
    plt.show()  # 显示图像

    # 保存结果为 mat 文件
    # save_file = os.path.join(save_path, test + '.mat')
    save_file = os.path.join(save_path, 'spe_kernel_c_Real_train8_2' + '.mat')
    savemat(save_file, {'LR_HSI': output})

print('所有测试图片处理完毕。')
