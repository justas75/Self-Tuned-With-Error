import time

import torch
import math


pred = torch.tensor([[0.5816, 0.3873, 1.0215, 1.0145,  0.4053],
        [ 0.7265,  1.4164,  1.3443,  1.2035,  1.8823],
        [-0.4451,  0.1673,  1.2590, -2.0757,  1.7255],
        [ 0.2021,  0.3041,  0.1383,  0.3849, -1.6311]])

values, indices = torch.topk(pred, 3, dim=1, largest=True, sorted=False)
print(indices)
val, _ = torch.sort(indices, 1)
print(val)
b = torch.gather(pred, 1, indices)
print(b)
# index_x = [0,1,2,3]
# index_y = [1,2]
#
# for i in range()
# print(indices.size())
# print(indices)
input()
# values, indices = torch.topk(pred, 3, dim=1, largest=True, sorted=True)
# print(values)
# print(indices)

print("ok")
# device = torch.device("cuda")
# print(device)
# print(torch.cuda.is_available())

# sparse tensor

# i = torch.LongTensor([[0, 1, 1],
#                      [2, 1, 0]])
# d = torch.tensor([3, 6, 9], dtype=torch.float)
# a = torch.sparse.FloatTensor(i, d, torch.Size([2, 3]))
# print(a.coalesce().indices())
# print(a.coalesce().values())
# 得到的输出
# tensor(indices=tensor([[0, 1, 1],
#                        [2, 1, 0]]),
#        values=tensor([3., 6., 9.]),
#        size=(2, 3), nnz=3, layout=torch.sparse_coo)

# n = torch.arange( 1,10,0.5)
# m = torch.linspace(10,0,31) # torch.Size([31])
# print(m)



#测试一维张量 是否可以通过索引取值
# m = torch.randn(31)
# print(m.size())
# print(m)
# print(m[10])

#新建张量方法
# a = torch.randn(3072,3072).cuda()
# a = torch.zeros(3072,3072)
# 张量最后一行的加减乘除
# a[-1, :] = a[-1, :] +1.5



#翻转矩阵
# a = torch.Tensor([[1,2,3],[4,5,6],[1,2,3],[4,5,6]])
# a = torch.flip(a, [0, 1])

#测试循环素的
# a = torch.randn(3072, 3072)
# b = torch.split(a, 48, dim=0)
# begin = time.clock()
# for bb in b:
#     c = torch.split(bb, 48, dim=1)
#     for cc in c:
#         d = cc
# end = time.clock()
# print("time: ", end - begin)
# input()

#采用cat拼接
# a = torch.randn(3072, 3072)
# b = torch.split(a, 48, dim=0)
# begin = time.clock()
# fl = torch.zeros(48, 3072 // 2 + 48)
# fr = fl
# for i in range(len(b)):
#     c = torch.split(b[i], 48, dim=1)
#     ffl = torch.zeros(48, 48)
#     ffr = ffl
#     for j in range(len(c) // 2):
#         d1 = c[j]
#         d2 = c[len(c) -1 -j]
#         ffl = torch.cat([ffl, d1], dim=1)
#         ffr = torch.cat([d2, ffr], dim=1)
#     fl = torch.cat([fl, ffl], dim=0)
#     fr = torch.cat([fr, ffr], dim=0)
# fl = fl[48:, 48:]
# fr = fr[48:, :-48]
# f = torch.cat([fl, fr], dim=1)
# print(f.equal(a))
# end = time.clock()
# print("time: ", end - begin)


# x = [0,1]
# y = [0,1]
# a = torch.zeros(3, 3,2)
# a[x, y] = 1

# a = torch.Tensor([[1,2,3],[4,5,6],[1,2,3],[4,5,6]])
#
# a = torch.reshape(a, [2,2,3])
#
# print(a[:,:,0])
# print(a[:,:,1])
# print(a[:,:,2])
# # a = torch.nn.functional.softmax(a, 1)
# a = torch.nn.functional.normalize(a, 2)
# # a[:,:,0] = a[:,:,0]/a[:,:,0].sum()
#
# print(a[:,:,0])
# print(a[:,:,1])
# print(a[:,:,2])

# a = torch.randn(3072, 3072).cuda()
# copy_a = torch.zeros_like(a)
# b = torch.split(a, 48, dim=0)
# begin = time.clock()
# for i in range(len(b)):
#     c = torch.split(b[i], 48, dim=1)
#     w = torch.zeros(48, 48, 31).cuda()
#     w2 = torch.zeros(48, 48, 31).cuda()
#     for j in range(len(c)):
#         j2 = len(c) -1 -j
#         d1 = c[j]
#         d2 = c[len(c) -1 -j]
#         copy_a[i * 48:i * 48 + 48, j * 48:j * 48 + 48] = d1
#         copy_a[i * 48:i * 48 + 48, j2 * 48:j2 * 48 + 48] = d2
#
# end = time.clock()
# print("time: ", end - begin)
#
# a = torch.randn(3072, 3072).cuda()
# copy_a = torch.zeros_like(a)
# b = torch.split(a, 48, dim=0)
# begin = time.clock()
# w0 = torch.zeros(48, 48, 31).cuda()
# for i in range(len(b)):
#     c = torch.split(b[i], 48, dim=1)
#     w = w0
#     w2 = w0
#     for j in range(len(c)):
#         j2 = len(c) -1 -j
#         d1 = c[j]
#         d2 = c[len(c) -1 -j]
#         copy_a[i * 48:i * 48 + 48, j * 48:j * 48 + 48] = d1
#         copy_a[i * 48:i * 48 + 48, j2 * 48:j2 * 48 + 48] = d2
#
# end = time.clock()
# print("time: ", end - begin)
#
# a = torch.randn(3072, 3072).cuda()
# copy_a = torch.zeros_like(a)
# b = torch.split(a, 48, dim=0)
# begin = time.clock()
# for i in range(len(b)):
#     c = torch.split(b[i], 48, dim=1)
#     w = torch.zeros(48, 48, 31).cuda()
#     w2 = w
#     for j in range(len(c)):
#         j2 = len(c) -1 -j
#         d1 = c[j]
#         d2 = c[len(c) -1 -j]
#         copy_a[i * 48:i * 48 + 48, j * 48:j * 48 + 48] = d1
#         copy_a[i * 48:i * 48 + 48, j2 * 48:j2 * 48 + 48] = d2
#
# end = time.clock()
# print("time: ", end - begin)



#对张量反转
# a = torch.arange(10).unsqueeze(1)
# print(a.size())
# print(a)
# a = torch.flip(a, dims=[0])
# print(a)
# input()

#归一化（和为1）
# a = torch.Tensor([[1,2,3],[4,5,6],[1,2,3],[4,5,6]])
# a_0 = a/a.sum()



# split指定分块的大小 每一块大小都是48
# b = torch.split(a, 48,dim = 0)

# 指定分块的数量
# c = torch.chunk(a, 4 ,dim = 0)
# for i in c:
#     print(i.size())
# d = torch.chunk(c, 3,dim = 1)
# for i in d:
#     print(d.size())

