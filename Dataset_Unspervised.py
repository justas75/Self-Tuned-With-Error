import torch
import numpy as np
import os
import random
import h5py
import scipy.io as sio
import time
from function import *

# 全部训练图像
test_pics = [
 'beads']
train_pics = ['fake_and_real_strawberries', 'fake_and_real_lemon_slices','cloth','real_and_fake_peppers','fake_and_real_food',
 'photo_and_face','jelly_beans','clay','fake_and_real_peppers','chart_and_stuffed_toy','thread_spools',
 'oil_painting','glass_tiles','cd','fake_and_real_sushi','fake_and_real_tomatoes','real_and_fake_apples','flowers',
 'pompoms','superballs', 'paints','stuffed_toys','sponges', 'feathers','face','balloons','hairs','fake_and_real_lemons',
 'beads','fake_and_real_beers','egyptian_statue','watercolors']
class Get_patch(object):
    def __init__(self, patch_size=48, input_large=False):
        self.patch_sz = patch_size
        self.in_large = input_large

    def __call__(self, lr_hsi, hr_hsi,lr_rgb, x=None, y=None):
        ih, iw = lr_hsi.shape[:2]  # lr image height and width

        pz = self.patch_sz
        if x is not None and y is not None:
            ix, iy = x, y
        else:
            ix = random.randrange(0,  (iw - pz)//48 + 1) * 48
            iy = random.randrange(0, (ih - pz)//48 + 1) * 48

        ret = [
            lr_hsi[ix: ix + pz, iy: iy + pz],
            hr_hsi[ix: ix + pz, iy: iy + pz],
            lr_rgb[:, ix//48:(ix + pz)//48,iy // 48: (iy + pz) // 48 ]
        ]
        return ret
def to_numpy(self, img_name):
    InclinedCCD = sio.loadmat(self.data_path + img_name)['CCD']
    GTCCD = sio.loadmat(self.data_path + img_name)['CCD_GT']
    return InclinedCCD, GTCCD

class CCD_Dataset(torch.utils.data.Dataset):
    def __init__(self, data_path, batchsize, patchsize, trainable):
        super(CCD_Dataset, self).__init__()
        self.data_path = data_path
        self.batchsize = batchsize
        self.patchsize = patchsize
        self.trainable = trainable
        self.listdir = os.listdir(self.data_path)
        self.data2_path = 'D:/chl/dataset2/CAVEmat/CAVE_LR_RGB/'
        def to_numpy(self, img_name):
            # print(img_name)
            InclinedCCD = sio.loadmat(self.data_path + img_name)['CCD']
            GTCCD = sio.loadmat(self.data_path + img_name)['CCD_GT']
            return InclinedCCD, GTCCD

        def train_and_test_list(self):
            train_list = []
            test_list = []
            train_list2 = []
            test_list2 = []
            for name in test_pics:
                for names in self.listdir:
                    if names.startswith(name):
                        test_list.append(names)
                        test_list2.append(name)
            for name in train_pics:
                for names in self.listdir:
                    if names.startswith(name):
                        train_list.append(names)
                        train_list2.append(name)

            # for name in self.listdir:
            #     if name not in test_list:
            #         train_list.append(name)

            return train_list, test_list,train_list2,test_list2

        train_list, test_list,train_list2,test_list2 = train_and_test_list(self)
        self.data_list = test_list
        self.data_list2 = test_list2
        if self.trainable:
            self.data_list = train_list
            self.data_list2 = train_list2


        InclinedCCD_list = []
        GTCCD_list = []
        RGB_list = []
        index = 0
        for index in range(0,len(self.data_list)):
            # if index > 2:
            #     break
            name = self.data_list[index]
            img_name2 = self.data_list2[index]

            RGB = sio.loadmat(self.data2_path + img_name2+'_LR_RGB')['LR_RGB']
            InclindeCCD, GTCCD = to_numpy(self, name)
            InclinedCCD_list.append(InclindeCCD)
            GTCCD_list.append(GTCCD)
            RGB_list.append(RGB)

        self.X_list = InclinedCCD_list
        self.Y_list = GTCCD_list
        self.Z_list = RGB_list
        self.im_len = len(self.X_list)
        self.radio = 1
        if self.trainable:
            self.radio = 1
        self.len = self.im_len * self.radio
        self.get_patch = Get_patch(self.patchsize)

    def __getitem__(self, index):
        if self.trainable:
            index = index % self.im_len

            X, Y, Z = self.get_patch(self.X_list[index], self.Y_list[index], self.Z_list[index])
            # X, Y = self.X_list[index], self.Y_list[index]
        else:
            # X, Y = self.get_patch(self.X_list[index], self.Y_list[index])
            X, Y, Z = self.X_list[index], self.Y_list[index], self.Z_list[index]
        X = X.astype(np.float32)
        Y = Y.astype(np.float32)
        Z = Z.astype(np.float32)
        Ylabel = np.zeros([Y.shape[0] // 48 * 31, Y.shape[1] // 48], dtype=np.float32)
        Ylabel = Ylabel.astype(np.float32)
        for i in range(Y.shape[0] // 48):
            for j in range(Y.shape[1] // 48):
                Ylabel[i*31:i*31+31, j] = Y[i*48+6:i*48+6+31, j*48+23]
        #         # Ylabel
        X = np.expand_dims(X, axis=0)
        # Z = np.expand_dims(Z, axis=0)

        # Y = np.expand_dims(Y, axis=0) #如果不是整个图像训练就删掉
        # print(np.shape(Ylabel))

        return X, Ylabel, Z
    def __len__(self):
        return self.len
# time_st = time.time()
# data_path = '../../DataSet/Inclined_CCDImages2/'
# TrainDataset = CCD_Dataset(data_path, 10, 48, trainable=True)
# TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=8, shuffle=True, pin_memory=False, num_workers=8)
#
# TestDataset =CCD_Dataset(data_path, 1, 3072, trainable=False)
# TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=False, pin_memory=False)
# Net = LeNet5().cuda()
# for epoch in range(1):
#     for step, (batch_X, batch_Y) in enumerate(TrainDataLoader):
#         if torch.cuda.is_available():
#             batch_X = batch_X.cuda()
#             batch_Y = batch_Y.cuda()
#
#         Pred_X = torch.zeros([batch_Y.size()[0], batch_Y.size()[1], batch_Y.size()[2]]).cuda()
#         for ii in range(batch_X.shape[2] // 48):
#             for jj in range(batch_X.shape[3] // 48):
#                 print(batch_X[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48].size())
#                 print(Pred_X[:, ii * 31:ii * 31 + 31, jj:jj+1].size())
#                 Pred_X[:, ii * 31:ii * 31 + 31, jj:jj+1] = Net(batch_X[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48])
#                 # Pred_X[:, ii * 31:ii * 31 + 31, jj] = Net(batch_X[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48])
#                 # input()
#         # Pred_X = Net(batch_X)
#         print("step =  ", step)
#         # print(batch_X.size())
#         # print(batch_Y.size()) #[[8, 31, 1])]
#         # print(Pred_X.size())
#         input()
#         # time_end = time.time()
#         # print("total time is: ", time_end - time_st)
# #
# #
