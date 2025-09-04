import torch
import numpy as np
import torch.utils.data as data
import scipy.io as sio
import copy
from Spa_downs import *
from PIL import Image
import numpy as np

'''
这里采用的获得LR的方式是自己加载 LR_GT
'''

names_CAVE = ['balloons', 'clay', 'egyptian_statue', 'fake_and_real_beers',
             'fake_and_real_lemons', 'fake_and_real_peppers', 'fake_and_real_tomatoes', 'hairs',
             'real_and_fake_apples', 'real_and_fake_peppers', 'stuffed_toys', 'thread_spools']

class LoadDataset(data.Dataset):
    def __init__(self, Path, datasets='CAVE', patch_size=128, stride=64, Data_Aug=False, up_mode='bicubic', Train_image_num=12):
        super(LoadDataset, self).__init__()

        if datasets == 'CAVE':
            self.names = names_CAVE
        else:
            assert 'wrong dataset name'

        self.path = Path                                #The path of HR HSI
        self.Image_size = 512                           #The size of original HR HSI
        self.P_S = patch_size                           #We devide the HR HSI into patches at first and this indicate the size of patch
        self.stride = stride                            #The stride of each patch.
        self.DA = Data_Aug                              #Use the data augmentation or not.
        self.P_N = int(self.Image_size/self.stride)     #The number of patches.
        self.up_mode = up_mode                          #The upsample mode.
        self.img_num = Train_image_num                  #The number of images in training set.
        self.path2 = '/home/chl/DataSet/dataset_LRS/E_LRHSI_lrS_eval/'  #0901 原来是'/home/chl/DataSet/datasets/Correct_LRHSI/Net/'
        self.path3 = '/home/chl/DataSet/dataset2/CAVEmat/CAVERGB_to1/'
    def __getitem__(self, Index):


        P_S = self.P_S
        S = self.stride
        P_N = self.P_N

        if self.DA:
            Aug = 2
        else:
            Aug = 1


        Image_size = self.Image_size
        Patches = P_N**2
        Image_I = int(Index/Aug/Patches)
        Patch_I = int(Index/Aug%Patches)

        Data = sio.loadmat(self.path+self.names[Image_I]+'.mat')

        HSI = Data['data']
        HSI = HSI/(np.max(HSI)-np.min(HSI))


        Data = sio.loadmat(self.path2 + self.names[Image_I] + '_LR.mat')#_LR_MC10_S0.5  #9/1 该 原来是.mat
        LR_HSI = Data['LR_HSI']
        LR_HSI = LR_HSI / (np.max(LR_HSI) - np.min(LR_HSI))

        RGBData = sio.loadmat(self.path3 + self.names[Image_I] + '_RGB.mat')
        RGB = RGBData['HR_MSI']
        RGB = RGB / (np.max(RGB) - np.min(RGB))

        X = int(Patch_I/P_N) #X,Y is patch index in image
        Y = int(Patch_I%P_N)

        s = int(S/8)       ### set the scal factor as 8
        p_s = int(P_S/8)
        factor = 8

        if X*S+P_S > Image_size and Y*S+P_S <= Image_size:
            GT = HSI[:, -P_S:, Y * S: Y * S + P_S]
            LR = LR_HSI[:, -p_s:, (Y*S)//factor: (Y * S)//factor + p_s]
            RGB = RGB[:, -P_S:, Y * S: Y * S + P_S]
        elif X*S+P_S <= Image_size and Y*S+P_S > Image_size:
            GT = HSI[:, X * S:X * S + P_S, -P_S:]
            LR = LR_HSI[:, (X*S)//8:(X * S + P_S)//8, -p_s:]
            RGB = RGB[:, X * S:X * S + P_S, -P_S:]
        elif X*S+P_S > Image_size and Y*S+P_S > Image_size:
            GT = HSI[:, -P_S: , -P_S: ]
            LR = LR_HSI[:, -p_s:, -p_s:]
            RGB= RGB[:, -P_S: , -P_S: ]
        else:
            GT = HSI[:, X * S:X * S + P_S, Y * S:Y * S + P_S]
            LR = LR_HSI[:,  (X*S)//8:(X * S + P_S)//8, (Y * S)//8:(Y * S + P_S)//8]
            RGB = RGB[:, X * S:X * S + P_S, Y * S:Y * S + P_S]
        # Data augmantation
        if self.DA :
            if Index%2 == 1:
                a = np.random.randint(0,6,1)
                if a[0] == 0:
                    GT = copy.deepcopy(np.flip(GT, 1))  # flip the array upside down
                    LR = copy.deepcopy(np.flip(LR, 1))
                    RGB = copy.deepcopy(np.flip(RGB, 1))
                elif a[0] == 1:
                    GT = copy.deepcopy(np.flip(GT, 2))  # flip the array left to right
                    LR = copy.deepcopy(np.flip(LR, 2))
                    RGB = copy.deepcopy(np.flip(RGB, 2))
                elif a[0] == 2:
                    GT = copy.deepcopy(np.rot90(GT, 1, [1, 2]))  # Rotate 90 degrees clockwise
                    LR = copy.deepcopy(np.rot90(LR, 1, [1, 2]))
                    RGB = copy.deepcopy(np.rot90(RGB, 1, [1, 2]))
                elif a[0] == 3:
                    GT = copy.deepcopy(np.rot90(GT, -1, [1, 2]))  # Rotate 90 degrees counterclockwise
                    LR = copy.deepcopy(np.rot90(LR, -1, [1, 2]))
                    RGB = copy.deepcopy(np.rot90(RGB, -1, [1, 2]))
                elif a[0] == 4:
                    GT = copy.deepcopy(np.roll(GT, int(GT.shape[1] / 2), 1))  # Roll the array up
                    LR = copy.deepcopy(np.roll(LR, int(LR.shape[1] / 2), 1))
                    RGB = copy.deepcopy(np.roll(RGB, int(GT.shape[1] / 2), 1))
                elif a[0] == 5:
                    GT = np.roll(GT, int(GT.shape[1] / 2), 1)  # Roll the array up & left
                    GT = copy.deepcopy(np.roll(GT, int(GT.shape[2] / 2), 2))
                    LR = np.roll(LR, int(LR.shape[1] / 2), 1)
                    LR = copy.deepcopy(np.roll(LR, int(LR.shape[2] / 2), 2))
                    RGB = np.roll(RGB, int(RGB.shape[1] / 2), 1)
                    RGB = copy.deepcopy(np.roll(RGB, int(RGB.shape[2] / 2), 2))
        GT = torch.from_numpy(GT)
        LR = torch.from_numpy(LR)
        RGB = torch.from_numpy(RGB)
        return GT, LR, RGB

    def __len__(self):
        if self.DA:
            Aug = 2
        else:
            Aug = 1
        return int(self.P_N**2*self.img_num*Aug)
