# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 2021/8/6 19:51
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : run_cave_with_CSR.py
#   @Software   : PyCharm
#   @Description:
# ================================================
import h5py
import numpy as np
/home/byx/pytorch_projects/data_preocess/old/cave_spenet_2.hdf5
from get_hdf5 import simulate_RGB_from_HSI
import matplotlib.pyplot as plt
root_file = '/home/byx/pytorch_projects/hsi_resolution_v3/data/cave_spenet_1.hdf5'
# root_file = '/home/chl/code/UAL-1/UAL-master/byx_Net/data/cave_X32_3.hdf5'
crf = np.loadtxt("/home/byx/pytorch_projects/harvard/cave/cave_resp.txt")
# crf2 = np.loadtxt('/home/byx/pytorch_projects/harvard/data/harvard_resp.txt')

# print(np.array_equal(crf, crf2))

alpha = 1.0

output_file = '/home/chl/code/UAL-1/UAL-master/byx_Net/data/cave_X32_5.hdf5'

generate_BGR = simulate_RGB_from_HSI(camera_respose_fun=crf)

f = h5py.File(root_file, mode='r')

train_hsi0 = f['/cave/train/HSI'][:]
test_hsi0 = f['/cave/test/HSI'][:]

train_hsi = train_hsi0 / 65535
test_hsi = test_hsi0 / 65535

train_bgr = []
test_bgr = []

global_max_value = 0.0

max_value_list = []

for i in range(train_hsi.shape[0]):
    hsi = train_hsi[i, ...]
    rgb = generate_BGR(hsi)

    max_value = np.max(rgb)
    max_value_list.append(max_value)

    if global_max_value < max_value:
        global_max_value = max_value

    train_bgr.append(rgb)

for i in range(test_hsi.shape[0]):
    hsi = test_hsi[i, ...]
    rgb = generate_BGR(hsi)

    max_value = np.max(rgb)

    max_value_list.append(max_value)

    if global_max_value < max_value:
        global_max_value = max_value

    test_bgr.append(rgb)

print("============================================")
print("global max value: ", global_max_value)
print("global max value * alpha = ", global_max_value * alpha)

train_bgr = np.array(train_bgr, dtype=np.float32)
test_bgr = np.array(test_bgr, dtype=np.float32)

# train_bgr = train_bgr / (global_max_value * alpha)
# test_bgr = test_bgr / (global_max_value * alpha)

train_bgr[train_bgr > 1.0] = 1.0
test_bgr[test_bgr > 1.0] = 1.0

train_bgr = (train_bgr * 255).astype(np.uint8)
test_bgr = (test_bgr * 255).astype(np.uint8)

# for i in range(train_bgr.shape[0]):
#     plt.figure()
#     plt.imshow(train_bgr[i])
#     plt.show()

# for i in range(test_bgr.shape[0]):
#     plt.figure()
#     plt.imshow(test_bgr[i])
#     plt.show()

f1 = h5py.File(output_file, mode='w')
cave_g = f1.create_group(name='cave')

train_g = cave_g.create_group('train')
test_g = cave_g.create_group('test')

lr_train_hsi = f['/cave/train/LR_HSI'][:]
lr_test_hsi = f['/cave/test/LR_HSI'][:]

train_g.create_dataset(name='RGB', shape=train_bgr.shape, dtype=train_bgr.dtype, data=train_bgr)
train_g.create_dataset(name='HSI', shape=train_hsi0.shape, dtype=train_hsi0.dtype, data=train_hsi0)
train_g.create_dataset(name='LR_HSI', shape=lr_train_hsi.shape, dtype=lr_train_hsi.dtype, data=lr_train_hsi)

test_g.create_dataset(name='RGB', shape=test_bgr.shape, dtype=test_bgr.dtype, data=test_bgr)
test_g.create_dataset(name='HSI', shape=test_hsi0.shape, dtype=test_hsi0.dtype, data=test_hsi0)
test_g.create_dataset(name='LR_HSI', shape=lr_test_hsi.shape, dtype=lr_test_hsi.dtype, data=lr_test_hsi)

f.close()
f1.close()
print("finished...")
