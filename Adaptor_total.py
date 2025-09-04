import torch
import numpy as np
import scipy.io as sio
from torch.autograd import Variable
import os
from function import *
import Dataset
import torch.nn as nn
from torch.nn.functional import upsample
from Spa_downs import *
import time
from SSIM import *
import matplotlib.pyplot as plt
'''
比较通过全部训练的psnr  与 加载LR数据训练的psnr 不同
'''
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

names_CAVE_test = ['fake_and_real_strawberries']
data1_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVELR_X8_to1/'
data2_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVERGB_to1/'
GT_path = '/home/chl/DataSet/dataset2/CAVEmat/CAVE_to1/'
CCD_sesan_path = '/home/chl/DataSet/dataset2/X8/SPF_test0310/'
# data1_path = 'D:/chl/dataset2/X8/LR_Correct_MC11_S0.5_LeakyRelu2/'  # LR_HSI path
# data2_path = 'D:\chl\dataset2\CAVEmat\CAVERGB_to1//'  # HR_MSI path
# GT_path = 'D:\chl\dataset2\CAVEmat\CAVE_to1/'  # HR HSI path
# CCD_sesan_path = 'D:\chl\dataset2\X8\SPF_CCD_MC11_S0.5/'
names = names_CAVE_test

#'./Results/CAVE_X8_MC10_S0.5/'
save_path = './Results/Adapt_total/'  # The save path of Reconstructed HSI
if not os.path.exists(save_path):
    os.mkdir(save_path)

# Loading the pre-trained fusion model
# model = torch.load('./Final/CAVE_Fusion_MC11/model_14.pth')
model = torch.load('./Models/CAVE_X8_0308test/model_7.pth')

# for name,param in SesanNet.state_dict(keep_vars=True).items():
#     param.requires_grad = False
steps = 3000  # The total epoches of adaptation
factor = 8  # Up-sample scale factor
lr = 9e-5  # learning rate of adaptor network
lr_da = 1e-4  # laerning rate of blur kernel net
WD = 1e-3  # Weight decay of adaptor network
WD_Dspa = 1e-5  # Weight decay of blur kernel network

# Loss function
L1Loss = nn.L1Loss()

k = 1

F = open(save_path + 'result.txt', 'w+')
F.write('The whole result of this experiment is here:\n\n\n')

PSNR_SUM = 0
SAM_SUM = 0
SSIM_SUM = 0
Time_Sum = 0

for name in names:

    start_time = time.time()
    P = sio.loadmat('P_N_V2.mat')
    P = Variable(torch.unsqueeze(torch.from_numpy(P['P']), 0)).type(torch.cuda.FloatTensor)

    CorrectNet = torch.load('/home/chl/code/UAL-1/UAL-master/Results/X8/Lenet5_dataset2_new_t/400_CorrNet.pth')
    # CorrectNet = LeNet5().cuda()
    optimizer_Correct = torch.optim.Adam(CorrectNet.parameters(), lr=1e-6)

    SesanNet = B_Sesan2().cuda()
    optimizer_sesan = torch.optim.Adam([{'params': SesanNet.parameters(), 'initial_lr': lr}], lr=lr_da,
                                       weight_decay=WD_Dspa)
    Net3 = DeformConv2d2().cuda()
    optimizer3 = torch.optim.Adam(Net3.parameters(), lr=1e-5)

    # Learnable spatial downsampler
    KS = 32
    kernel = torch.rand(1, 1, KS, KS)
    kernel[0, 0, :, :] = torch.from_numpy(get_kernel(factor, 'gauss', 0, KS, sigma=0.5))
    Conv = nn.Conv2d(1, 1, KS, factor)
    Conv.weight = nn.Parameter(kernel)
    dow = nn.Sequential(nn.ReplicationPad2d(int((KS - factor) / 2.)), Conv)
    downs = Apply(dow, 1).cuda()
    optimizer_d = torch.optim.Adam(downs.parameters(), lr=lr_da, weight_decay=WD_Dspa)

    print('*' * 10, 'Proceding the {}th image {}.'.format(k, name), '*' * 10)
    F.write('Proceding the {}th image {}.\n'.format(k, name))
    k += 1

    CCD_sesan = sio.loadmat(CCD_sesan_path + name + '_LR_MC10_S1.mat')
    CCD_sesan = torch.from_numpy(CCD_sesan['CCD']).type(torch.cuda.FloatTensor)
    CCD_sesan = torch.reshape(CCD_sesan,[1, 1, CCD_sesan.size()[0], CCD_sesan.size()[1]])

    # Loading the HR HSI
    GT = sio.loadmat(GT_path + name + '.mat')
    GT = torch.from_numpy(GT['data']).type(torch.cuda.FloatTensor)
    GT = GT / (torch.max(GT) - torch.min(GT))

    data2 = sio.loadmat(data2_path + name + '_RGB.mat')
    HR_MSI = torch.unsqueeze(torch.from_numpy(data2['HR_MSI']), 0).type(torch.cuda.FloatTensor)

    datapath1 = CCD_sesan_path + name + '_LR_MC10_S1.mat'
    datapath2 = GT_path + name + '.mat'
    datapath3 = data2_path + name + '_RGB.mat'

    TrainDataset = Dataset.FinetuneDataset(datapath1, datapath2, datapath3, 1, 48, trainable=True)
    TrainDataLoader = torch.utils.data.DataLoader(TrainDataset, batch_size=1, shuffle=True, pin_memory=False)
    TestDataset = Dataset.FinetuneDataset(datapath1, datapath2, datapath3, 1, 48, trainable=False)
    TestDataLoader = torch.utils.data.DataLoader(TestDataset, batch_size=1, shuffle=True, pin_memory=False)

    for i in range(steps):
        Net = FineNet_SelfAtt().cuda()
        for num, (batch_CCD, batch_GT, batch_HRMSI) in enumerate(TestDataLoader):
            if torch.cuda.is_available():
                CCD_sesan = batch_CCD.cuda()  # 1 1 3072 3072
                batch_GT = batch_GT.cuda()  # 1 31 512 512
                HR_MSI = batch_HRMSI.cuda()  # 1 3 128 128
            HR_MSI = torch.matmul(P, batch_GT.reshape(-1, batch_GT.shape[1],
                                                      batch_GT.shape[2] * batch_GT.shape[3])).reshape(-1, 3,
                                                                                                      batch_GT.shape[2],
                                                                                                      batch_GT.shape[3])
            with torch.no_grad():
                # Pred_LRHSI = torch.zeros([1, 31, CCD_sesan.size()[2] // 48, CCD_sesan.size()[2] // 48]).cuda()
                Pred_LRHSI = torch.zeros([1, CCD_sesan.size()[2] // 48 *31, CCD_sesan.size()[2] // 48 *31]).cuda()
                for ii in range(CCD_sesan.shape[2] // 48):
                    for jj in range(CCD_sesan.shape[2] // 48):
                        # t1 = torch.reshape(CorrectNet(CCD_sesan[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48]),
                        #                    [1, 31, 1, 1])
                        # Pred_LRHSI[:, :, ii:ii + 1, jj:jj + 1] = t1
                        Pred_LRHSI[:, ii * 31:ii * 31 + 31, jj:jj + 1] = CorrectNet(CCD_sesan[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48])
                # LR_HSI = Pred_LRHSI
                LR_HSI = Trans_Ylable_to_LRHSI(Pred_LRHSI)
                # Up-sampling the LR_HSI as one of the Input
                UP_HSI = upsample(LR_HSI, (HR_MSI.shape[2], HR_MSI.shape[3]), mode='bilinear').type(
                    torch.cuda.FloatTensor)
                Input_1 = HR_MSI
                Input_2 = torch.cat((UP_HSI, HR_MSI), 1)
                Input_3 = UP_HSI

                Input = model(Input_1, Input_2, Input_3)
                out = Net(Input)  # 1 31 128 128
                out = Input
                out = torch.squeeze(out)
                batch_GT = torch.squeeze(batch_GT)
                Loss = 0
                psnr = PSNR_GPU(batch_GT.cpu(), out.detach().cpu())
                sam = SAM_GPU(batch_GT, out.detach())
                ssim = ssim_GPU(batch_GT.unsqueeze(0), out.unsqueeze(0).detach())
                print('*' * 20 + "Test result" +'*' * 20)

                print(
                    'At the {0}th epoch the Loss,PSNR,SAM,SSIM are {1:.8f}, {2:.2f}, {3:.2f}, {4:.4f}.'.format(i, Loss,
                                                                                                               psnr,
                                                                                                               sam,
                                                                                                               ssim))
                F.write(
                    'At the {0}th epoch the Loss, PSNR, SAM, SSIM are {1:.2f}, {2:.2f}, {3:.4f}, {4:.4f}.\n'.format(i,
                                                                                                                    Loss,
                                                                                                                    psnr,
                                                                                                                    sam,
                                                                                                                    ssim))

        for num, (batch_CCD, batch_GT, batch_HRMSI) in enumerate(TrainDataLoader):
            #冻结 model融合网络参数
            for param in model.parameters():
                param.requires_grad = False
            if torch.cuda.is_available():
                CCD_sesan = batch_CCD.cuda() # 1 1 48*16 48*16
                batch_GT = batch_GT.cuda() # 1 31 128 128
                HR_MSI = batch_HRMSI.cuda() # 1 3 128 128
                # print(CCD_sesan.size())
            HR_MSI = torch.matmul(P, batch_GT.reshape(-1, batch_GT.shape[1], batch_GT.shape[2] * batch_GT.shape[3])).reshape(-1, 3, batch_GT.shape[2],
                                                                                                     batch_GT.shape[3])
            Pred_LRHSI = torch.zeros([1, 31, CCD_sesan.size()[2]//48, CCD_sesan.size()[2]//48], requires_grad=True).cuda()

            # Pred_LRHSI = torch.zeros([1, CCD_sesan.size()[2] // 48 * 31, CCD_sesan.size()[2] // 48 * 31]).cuda()
            Pred_LRHSI = torch.zeros([1, CCD_sesan.size()[2] // 48 * 31, CCD_sesan.size()[2] // 48]).cuda()
            for ii in range(CCD_sesan.shape[2] // 48):
                for jj in range(CCD_sesan.shape[2] // 48):
                    # t1 = torch.reshape(CorrectNet(CCD_sesan[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48]),
                    #                    [1, 31, 1, 1])
                    # Pred_LRHSI[:, :, ii:ii + 1, jj:jj + 1] = t1
                    Pred_LRHSI[:, ii * 31:ii * 31 + 31, jj:jj + 1] = CorrectNet(
                        CCD_sesan[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48])
            LR_HSI = Trans_Ylable_to_LRHSI(Pred_LRHSI)


            # Up-sampling the LR_HSI as one of the Input
            UP_HSI = upsample(LR_HSI, (HR_MSI.shape[2], HR_MSI.shape[3]), mode='bilinear').type(torch.cuda.FloatTensor)

            Input_1 = HR_MSI
            Input_2 = torch.cat((UP_HSI, HR_MSI), 1)
            Input_3 = UP_HSI

            # with torch.no_grad():
            Input = model(Input_1, Input_2, Input_3)

            Net = FineNet_SelfAtt().cuda()
            optimizer = torch.optim.Adam([{'params': Net.parameters(), 'initial_lr': lr}], lr=lr, weight_decay=WD)

            out = Net(Input) #1 31 128 128
            D_HSI = downs(out)  #torch.Size([1, 31, 16 16])

            D_LRHSI_sesan = SesanNet(D_HSI)  #1 31 48 48 通过反卷积 一个点扩散成3个点 16->48
            D_CCD_sesan = get_CCD_form_deConv_LRHSI2(D_LRHSI_sesan)# 将反卷积的PSF 3*3 ->放到48*48里面
            Pred_Sesan = Net3(D_CCD_sesan)#进行模拟平移操作 1 31 16*48 16*48

            D_MSI = torch.reshape(
                torch.matmul(P, torch.reshape(out, (out.shape[0], out.shape[1], out.shape[2] * out.shape[3]))),
                (out.shape[0], HR_MSI.shape[1], HR_MSI.shape[2], HR_MSI.shape[3]))

            Loss = L1Loss(D_HSI, LR_HSI) + L1Loss(D_MSI, HR_MSI) + L1Loss(Pred_Sesan, CCD_sesan)

            # optimizer_Correct.zero_grad()
            optimizer.zero_grad()
            optimizer_d.zero_grad()
            optimizer_sesan.zero_grad()
            optimizer3.zero_grad()

            Loss.backward()

            optimizer3.step()
            optimizer_sesan.step()
            optimizer_d.step()
            optimizer.step()
            # optimizer_Correct.step()

            if num % 50 == 0:
                out = torch.squeeze(out)
                batch_GT = torch.squeeze(batch_GT)
                psnr = PSNR_GPU(batch_GT.cpu(), out.detach().cpu())
                sam = SAM_GPU(batch_GT, out.detach())
                ssim = ssim_GPU(batch_GT.unsqueeze(0), out.unsqueeze(0).detach())
                print(num)
                print('At the {0}th epoch the Loss,PSNR,SAM,SSIM are {1:.8f}, {2:.2f}, {3:.2f}, {4:.4f}.'.format(i, Loss,
                                                                                                                 psnr, sam,
                                                                                                                 ssim))
                F.write(
                    'At the {0}th epoch the Loss, PSNR, SAM, SSIM are {1:.2f}, {2:.2f}, {3:.4f}, {4:.4f}.\n'.format(i, Loss,
                                                                                                                    psnr,
                                                                                                                    sam,
                                                                                                                    ssim))
                for num, (batch_CCD, batch_GT, batch_HRMSI) in enumerate(TestDataLoader):
                    if torch.cuda.is_available():
                        CCD_sesan = batch_CCD.cuda() # 1 1 3072 3072
                        batch_GT = batch_GT.cuda() # 1 31 512 512
                        HR_MSI = batch_HRMSI.cuda() # 1 3 128 128
                    with torch.no_grad():
                        Pred_LRHSI = torch.zeros([1, 31, CCD_sesan.size()[2] // 48, CCD_sesan.size()[2] // 48]).cuda()
                        for ii in range(CCD_sesan.shape[2] // 48):
                            for jj in range(CCD_sesan.shape[2] // 48):
                                t1 = torch.reshape(CorrectNet(CCD_sesan[:, :, ii * 48:ii * 48 + 48, jj * 48:jj * 48 + 48]),
                                                   [1, 31, 1, 1])
                                Pred_LRHSI[:, :, ii:ii + 1, jj:jj + 1] = t1
                        LR_HSI = Pred_LRHSI

                        # Up-sampling the LR_HSI as one of the Input
                        UP_HSI = upsample(LR_HSI, (HR_MSI.shape[2], HR_MSI.shape[3]), mode='bilinear').type(
                            torch.cuda.FloatTensor)
                        Input_1 = HR_MSI
                        Input_2 = torch.cat((UP_HSI, HR_MSI), 1)
                        Input_3 = UP_HSI

                        Input = model(Input_1, Input_2, Input_3)
                        out = Net(Input)  # 1 31 128 128

                        out = torch.squeeze(out)
                        batch_GT = torch.squeeze(batch_GT)
                        psnr = PSNR_GPU(batch_GT.cpu(), out.detach().cpu())
                        sam = SAM_GPU(batch_GT, out.detach())
                        ssim = ssim_GPU(batch_GT.unsqueeze(0), out.unsqueeze(0).detach())
                        print('*' * 20)
                        print('*' * 20)
                        print(
                            'At the {0}th epoch the Loss,PSNR,SAM,SSIM are {1:.8f}, {2:.2f}, {3:.2f}, {4:.4f}.'.format(i, Loss,
                                                                                                                       psnr,
                                                                                                                       sam,
                                                                                                                       ssim))
                        F.write(
                            'At the {0}th epoch the Loss, PSNR, SAM, SSIM are {1:.2f}, {2:.2f}, {3:.4f}, {4:.4f}.\n'.format(i,
                                                                                                                            Loss,
                                                                                                                            psnr,
                                                                                                                            sam,
                                                                                                                            ssim))




    torch.save(downs, save_path + name + '_Dspa.pth')

    PSNR_SUM += PSNR_GPU(GT.cpu(), out.detach().cpu())
    SAM_SUM += SAM_GPU(GT, out.detach())
    SSIM_SUM += ssim_GPU(GT.unsqueeze(0), out.detach())

    torch.save(Net, save_path + name + '_Adaptor.pth')
    D = {}
    out = torch.squeeze(out)
    D['RE'] = np.array(out.detach().cpu())
    sio.savemat(save_path + name + '.mat', D)
    total_time = time.time() - start_time
    Time_Sum += total_time
    print('Total Time Used: {}.'.format(total_time))
    F.write('Total Time Used: {}.\n\n\n'.format(total_time))
print('The average PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM / 20, SAM_SUM / 20, SSIM_SUM / 20))
F.write('The average PSNR,SAM,SSIM are: {0:.4f},{1:.4f},{2:.4f}'.format(PSNR_SUM / 20, SAM_SUM / 20, SSIM_SUM / 20))
print('The average time & total time  is : {}, {}'.format(Time_Sum / 20, Time_Sum))
F.close()



