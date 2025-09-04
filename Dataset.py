import torch
import numpy as np
import os
import random
import h5py
import scipy.io as sio
import hdf5storage
import time
from function import *
test_pics = ['fake_and_real_lemon_slices','jelly_beans']
# train_pics = ['balloons', 'clay', 'egyptian_statue', 'fake_and_real_beers',
#              'fake_and_real_lemons', 'fake_and_real_peppers', 'fake_and_real_tomatoes', 'hairs',
#              'real_and_fake_apples', 'real_and_fake_peppers', 'stuffed_toys', 'thread_spools']
train_pics = ['fake_arnd_real_strawberries', 'fake_and_real_lemon_slices','cloth','fake_and_real_food',
 'photo_and_face','jelly_beans', 'chart_and_stuffed_toy',
 'oil_painting','glass_tiles', 'cd', 'fake_and_real_sushi', 'flowers',
 'pompoms','superballs', 'paints','sponges', 'feathers', 'face',
 'beads','watercolors']


# test_pics = ['real_and_fake_apples']
class Get_patch(object):
    def __init__(self, patch_size=48, input_large=False):
        self.patch_sz = patch_size
        self.in_large = input_large

    def __call__(self, lr_hsi, hr_hsi, x=None, y=None):
        ih, iw = lr_hsi.shape[:2]  # lr image height and width

        pz = self.patch_sz
        if x is not None and y is not None:
            ix, iy = x, y
        else:
            ix = random.randrange(0,  (iw - pz)//48 + 1) * 48
            iy = random.randrange(0, (ih - pz)//48 + 1) * 48

        ret = [
            lr_hsi[ix: ix + pz, iy: iy + pz],
            hr_hsi[ix: ix + pz, iy:iy + pz]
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
        def to_numpy(self, img_name):

            InclinedCCD = sio.loadmat(self.data_path + img_name)['CCD']

            # InclinedCCD = InclinedCCD / (np.max(InclinedCCD) - np.min(InclinedCCD))
            GTCCD = sio.loadmat(self.data_path + img_name)['CCD_GT']
            GTCCD = GTCCD/65535
            # print(np.max(InclinedCCD))
            # print(np.max(GTCCD))
            return InclinedCCD, GTCCD

        def train_and_test_list(self):
            train_list = []
            test_list = []
            for name in test_pics:
                for names in self.listdir:
                    if names.startswith(name):
                        test_list.append(names)

            for name in train_pics:
                for names in self.listdir:
                    if names.startswith(name):
                        train_list.append(names)
            #
            # for name in self.listdir:
            #     if name not in test_list:
            #         train_list.append(name)

            return train_list, test_list


        train_list, test_list = train_and_test_list(self)
        self.data_list = test_list
        if self.trainable:
            self.data_list = train_list

        InclinedCCD_list = []
        GTCCD_list = []
        index = 0
        for name in (self.data_list):
            index = index + 1
            # if index > 2:
            #     break
            InclindeCCD, GTCCD = to_numpy(self, name)
            InclinedCCD_list.append(InclindeCCD)
            GTCCD_list.append(GTCCD)

        self.X_list = InclinedCCD_list
        self.Y_list = GTCCD_list
        self.im_len = len(self.X_list)
        self.radio = 1
        if self.trainable:
            self.radio = 1
        self.len = self.im_len * self.radio
        self.get_patch = Get_patch(self.patchsize)

    def __getitem__(self, index):
        if self.trainable:
            index = index % self.im_len
            X, Y = self.get_patch(self.X_list[index], self.Y_list[index])
            # X, Y = self.X_list[index], self.Y_list[index]
        else:
            # X, Y = self.get_patch(self.X_list[index], self.Y_list[index])
            X, Y = self.X_list[index], self.Y_list[index]
        X = X.astype(np.float32)
        Y = Y.astype(np.float32) #48,48

        Ylabel = np.zeros([Y.shape[0] // 48 * 10, Y.shape[1] // 48], dtype=np.float32)
        Ylabel = Ylabel.astype(np.float32)
        for i in range(Y.shape[0] // 48):
            for j in range(Y.shape[1] // 48):
                #Y 索引是27--36
                Ylabel[i*10:i*10+10, j] = Y[i*48+27:i*48+37, j*48+23]
        X = np.expand_dims(X, axis=0)
        # Ylabel = np.expand_dims(Ylabel, axis=0)
        # Y = np.expand_dims(Y, axis=0) #如果不是整个图像训练就删掉
        # X, indices = np.topk(X, 3, dim=3, sorted=False)
        return X, Ylabel
    def __len__(self):
        return self.len


class SPFDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, patch_size_x, patch_size_y, train_prefixes, is_train=True):
        self.data_dir = data_dir
        self.patch_size = patch_size_x
        self.patch_size_y = patch_size_y
        self.is_train = is_train

        all_files = os.listdir(data_dir)
        filenames = [os.path.splitext(f)[0] for f in all_files if f.endswith('.mat')]

        # 分割训练集和测试集
        self.train_files = [f for f in filenames if any(f.startswith(prefix) for prefix in train_prefixes)]
        self.test_files = [f for f in filenames if f not in self.train_files]
        print("self.train_files ", len(self.train_files))
        print("self.test_files ", len(self.test_files))

    def __len__(self):
        if self.is_train:
            return len(self.train_files)
        else:
            return len(self.test_files)

    def __getitem__(self, index):
        if self.is_train:
            file_name = self.train_files[index]
        else:
            file_name = self.test_files[index]

        # 加载对应的数据
        data = hdf5storage.loadmat(os.path.join(self.data_dir, file_name + '.mat'))

        image = data['spfdata']  # 31, 64*5, 64*5
        target = data['data']  # 31, 64, 64

        min_val = np.min(image)
        max_val = np.max(image)
        image = (image - min_val) / (max_val - min_val)

        min_val = np.min(target)
        max_val = np.max(target)
        target = (target - min_val) / (max_val - min_val)
        # 选择一个随机的 patch
        # x = np.random.randint(0, image.shape[1] - self.patch_size * 5)  # 更新这一行
        # y = np.random.randint(0, image.shape[2] - self.patch_size * 5)  # 更新这一行
        # image_patch = image[:, x:x + self.patch_size * 5, y:y + self.patch_size * 5]  # 将通道维度移到前面
        # target_patch = target[:, x // 5:x // 5 + self.patch_size, y // 5:y // 5 + self.patch_size]  # 将通道维度移到后面

        image_patch = image
        target_patch = target
        # 将 numpy 数组转为 PyTorch 张量
        image_patch = torch.from_numpy(image_patch)
        target_patch = torch.from_numpy(target_patch)
        return image_patch, target_patch

#
# class SPFDataset(torch.utils.data.Dataset):
#     def __init__(self, data_dir, patch_size, train_prefixes, is_train=True):
#         self.data_dir = data_dir
#         self.patch_size = patch_size
#         self.is_train = is_train
#
#         all_files = os.listdir(data_dir)
#         filenames = [os.path.splitext(f)[0] for f in all_files if f.endswith('.mat')]
#
#         # 分割训练集和测试集
#         self.train_files = [f for f in filenames if any(f.startswith(prefix) for prefix in train_prefixes)]
#         self.test_files = [f for f in filenames if f not in self.train_files]
#         print("self.train_files ", len(self.train_files))
#         print("self.test_files ", len(self.test_files)
#
#     def __len__(self):
#         if self.is_train:
#             return len(self.train_files)
#         else:
#             return len(self.test_files)
#
#     def __getitem__(self, index):
#         if self.is_train:
#             file_name = self.train_files[index]
#         else:
#             file_name = self.test_files[index]
#
#         # 加载对应的数据
#         data = hdf5storage.loadmat(os.path.join(self.data_dir, file_name + '.mat'))
#
#         image = data['spfdata']  # 31, 64*5, 64*5
#         target = data['data']  # 31, 64, 64
#
#         # 选择一个随机的 patch
#         x = np.random.randint(0, image.shape[1] - self.patch_size * 5)  # 更新这一行
#         y = np.random.randint(0, image.shape[2] - self.patch_size * 5)  # 更新这一行
#         image_patch = image[:, x:x + self.patch_size * 5, y:y + self.patch_size * 5]  # 将通道维度移到前面
#         target_patch = target[:, x // 5:x // 5 + self.patch_size, y // 5:y // 5 + self.patch_size]  # 将通道维度移到后面
#
#         # 将 numpy 数组转为 PyTorch 张量
#         image_patch = torch.from_numpy(image_patch)
#         target_patch = torch.from_numpy(target_patch)
#
#         print(image_patch.size())
#         print(target_patch.size())
#         # input()
#         return image_patch, target_patch



class FinetuneDataset(torch.utils.data.Dataset):
    def __init__(self, data_path_sesan,datpath_GT,datapath_RGB, batchsize, patchsize, trainable):
        super(FinetuneDataset, self).__init__()
        self.data_path_sesan = data_path_sesan
        self.datpath_GT = datpath_GT
        self.datapath_RGB = datapath_RGB
        self.batchsize = batchsize
        self.patchsize = patchsize
        self.trainable = trainable

        def to_numpy(self):

            InclinedCCD = sio.loadmat(self.data_path_sesan)['CCD']
            HR_HSI = sio.loadmat(self.datpath_GT)['data']
            HR_MSI = sio.loadmat(self.datapath_RGB)['HR_MSI']

            return InclinedCCD, HR_HSI, HR_MSI

        def get_list(self, InclinedCCD, HR_HSI, HR_MSI):
            InclinedCCD_list = []
            HR_HSI_list = []
            HR_MSI_list = []
            patch_size = 16
            stride = 2
            #InclinedCCD 3072 3072
            #HR_HSI 31 512 512
            #HR_MSI 3 512 512
            #LR 对应有64个像素点
            #每次取16个LR的像素点 对应到128个HR的像素点 对应到16*48个CCD上面的像素点
            for i in range (HR_HSI.shape[1]//8 - patch_size):
                for j in range(HR_HSI.shape[2]//8 - patch_size):
                    InclinedCCD_list.append(InclinedCCD[i*48:(i+patch_size)*48, j*48:(j+patch_size)*48])
                    HR_HSI_list.append(HR_HSI[:, i * 8:(i + patch_size) * 8, j * 8:(j + patch_size) * 8])
                    HR_MSI_list.append(HR_MSI[:, i * 8:(i + patch_size) * 8, j * 8:(j + patch_size) * 8])
            return InclinedCCD_list, HR_HSI_list, HR_MSI_list

        InclinedCCD,HR_HSI,HR_MSI =to_numpy(self)
        InclinedCCD_list = []
        HR_HSI_list = []
        HR_MSI_list = []
        InclinedCCD_list, HR_HSI_list, HR_MSI_list = get_list(self, InclinedCCD, HR_HSI, HR_MSI)


        self.InclinedCCD = InclinedCCD
        self.HR_HSI = HR_HSI
        self.HR_MSI = HR_MSI
        self.X_list = InclinedCCD_list
        self.Y_list = HR_HSI_list
        self.Z_list = HR_MSI_list
        self.im_len = 1
        self.radio = 1
        if self.trainable:
            self.radio = len(self.X_list)
        self.len = self.im_len * self.radio

    def __getitem__(self, index):
        if self.trainable:
            index = index % self.im_len
            X, Y, Z = self.X_list[index], self.Y_list[index], self.Z_list[index]
        else:
            X, Y, Z = self.InclinedCCD, self.HR_HSI, self.HR_MSI

        X = X.astype(np.float32) # 1 1 96 96
        Y = Y.astype(np.float32)  #1 31 16 16
        Z = Z.astype(np.float32)  #1 3
        X = np.expand_dims(X, axis=0)
        return X, Y, Z
    def __len__(self):
        return self.len

# name = 'photo_and_face'
# data1_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVELR_X8_to1/'
# data2_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVERGB_to1/'
# GT_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVE_to1/'
# CCD_sesan_path = '/home/chl/DataSet/dataset2/X8/SPF_CCD_MC11_S0.5/'
# datapath1 = CCD_sesan_path + name + '_LR_MC11_S0.5.mat'
# datapath2 = GT_path + name + '.mat'
# datapath3 = data2_path + name + '_RGB.mat'
# TrainDataset = FinetuneDataset(datapath1, datapath2, datapath3, 1, 48, trainable=True)
# TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=1, shuffle=True, pin_memory=False) #2304
# TestDataset = FinetuneDataset(datapath1, datapath2, datapath3, 1, 48, trainable=False)
# TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=True, pin_memory=False)
# for num, (batch_CCD, batch_GT, batch_LRHSI) in enumerate(TrainDataLoader):
#     # if num > 2:
#     #     break
#     if torch.cuda.is_available():
#         batch_CCD = batch_CCD.cuda()
#         batch_GT = batch_GT.cuda()
#         batch_LRHSI = batch_LRHSI.cuda()
#         print(num)

    # print(batch_CCD.size())
    # print(batch_GT.size())
    # print(batch_LRHSI.size())

# data_path = '/home/chl/DataSet/datasets/LRHSI_Sences/sences/'
# save_path = './Results/CorrectNet/MyNet/'
# TrainDataset = CCD_Dataset(data_path, 1, 48, trainable=True)
# TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=1, shuffle=True, pin_memory=False)
# TestDataset =CCD_Dataset(data_path, 1, 3072, trainable=False)
# TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=False, pin_memory=False)
# Net = LeNet5().cuda()
# for num, (batch_X, batch_Y) in enumerate(TestDataLoader):
#     # if torch.cuda.is_available():
#     #     batch_X = batch_X.cuda()
#     #     batch_Y = batch_Y.cuda()
#     # Pred_X = Net(batch_X)
#     if(num>2):
#         break
#     print(num)
#
# print('ok')

# data_path = '/home/chl/DataSet/datasets/LRHSI_Sences/sences_group/'
# TrainDataset = CCD_Dataset(data_path, 1, 48, trainable=True)
# TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=1, shuffle=True, pin_memory=False)
# TestDataset =CCD_Dataset(data_path, 1, 3072, trainable=False)
# TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=False, pin_memory=False)
# Net = Net().cuda()
# for num, (batch_X, batch_Y) in enumerate(TrainDataLoader):
#     if torch.cuda.is_available():
#         batch_X = batch_X.cuda()
#         batch_Y = batch_Y.cuda()
#
#         Pred_X = Net(batch_X)
#         # print(batch_Y.size())
#         # print(Pred_X.size())
#         print(num)
#
# print('ok')

# time_st = time.time()
# data_path = '../../DataSet/Inclined_CCDImages2/'
# TrainDataset = CCD_Dataset(data_path, 10, 48, trainable=True)
# TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=8, shuffle=True, pin_memory=False, num_workers=8)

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
