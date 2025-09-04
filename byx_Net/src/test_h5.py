import h5py
import torch
import numpy as np
# 定义HDF5文件路径
data_path1 = "/home/byx/pytorch_projects/hsi_resolution_v3/data/cave_spenet_1.hdf5"
# data_path1 = "/home/byx/pytorch_projects/data_preocess/old/cave_spenet_1.hdf5"
data_path2 = "/home/byx/pytorch_projects/data_preocess/old/cave_spenet_1.hdf5"
# data_path2 = '/home/byx/pytorch_projects/data_preocess/old/cave.hdf5'
# 使用h5py打开文件
with h5py.File(data_path1, 'r') as f1, h5py.File(data_path2, 'r') as f2:

    # 读取train组中的数据集
    # HSI 20 512 512 31
    train_data1 = f1['cave/train/HSI'][:]
    train_data2 = f2['cave/train/HSI'][:]
    # maxval1 = np.max(train_data1)
    # maxval2 = np.max(train_data2)

    print(np.array_equal(train_data1, train_data2))

    train_data1 = f1['cave/train/LR_HSI'][:]
    train_data2 = f2['cave/train/LR_HSI'][:]

    print(np.array_equal(train_data1, train_data2))


    train_data1 = f1['cave/train/RGB'][:]
    train_data2 = f2['cave/train/RGB'][:]
    # for i in range(20):
    #     test1 = train_data1[i, :]
    #     test2 = train_data2[i, :]
    # #     print("i: ", np.array_equal(test1, test2))
    test1 = train_data1[1, :]
    test2 = train_data2[1, :]
    a = test1[:, :, 1]
    b = test2[:, :, 1]
    m = np.array_equal(a, b)
    # n = np.array_equal(train_data1, train_data2)
    print("m:", m)
    print(np.array_equal(train_data1, train_data2))

    d1 = train_data1[0, :]
    d2 = train_data2[0, :]

    train_data1 = f1['cave/test/HSI'][:]
    train_data2 = f2['cave/test/HSI'][:]
    print(np.array_equal(train_data1, train_data2))

    train_data1 = f1['cave/test/LR_HSI'][:]
    train_data2 = f2['cave/test/LR_HSI'][:]
    print(np.array_equal(train_data1, train_data2))

    train_data1 = f1['cave/test/RGB'][:]
    train_data2 = f2['cave/test/RGB'][:]
    print(np.array_equal(train_data1, train_data2))
    # train_data2 = f2['train'][:]
    #
    # # 读取test组中的数据集
    # test_data1 = f1['test'][:]
    # test_data2 = f2['test'][:]
    print(train_data1.shape)

d3 = d1.transpose(0,2,1);
res = np.array_equal(d1, d2)