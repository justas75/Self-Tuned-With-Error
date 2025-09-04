import torch
import numpy as np
import scipy.io as sio
from Spa_downs import *
from LoadDataset_Batch import *
from torch.utils.data import DataLoader
from torch.autograd import Variable
import time
import os
import matplotlib.pyplot as plt
from torch.nn.functional import upsample


P2 = np.loadtxt('/home/byx/pytorch_projects/harvard/data/harvard/harvard_resp.txt')
P = Variable(torch.unsqueeze(torch.from_numpy(P2), 0)).type(torch.cuda.FloatTensor)


harvard = sio.loadmat('/home/byx/pytorch_projects/harvard/data/CZ_hsdb_1/img1.mat')
hsi = harvard['hsi']
bgr1 = harvard['bgr']
bgr1 = torch.from_numpy(bgr1)
GT = torch.from_numpy(hsi)
GT = np.transpose(GT, (2, 0, 1))
bgr1 = np.transpose(bgr1, (2, 0, 1))
GT = GT.type(torch.cuda.FloatTensor)
bgr1 = bgr1.type(torch.cuda.FloatTensor)
HR_MSI = torch.matmul(P, GT.reshape(-1, GT.shape[0], GT.shape[1] * GT.shape[2])).reshape(-1, 3, GT.shape[1],
                                                                                          GT.shape[2])
bgr2 = torch.squeeze(HR_MSI)
print(torch.equal(bgr1, bgr2))
print(torch.allclose(bgr1, bgr2))
print(bgr1)
print(bgr2)
a = 3;
print("ok!")