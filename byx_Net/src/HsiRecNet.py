# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 4/22/21 6:45 PM
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : SpeNet.py
#   @Software   : PyCharm
#   @Description:
# ================================================
from typing_extensions import final
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as f


class SwishImplementation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, i):
        result = i * torch.sigmoid(i)
        ctx.save_for_backward(i)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        i = ctx.saved_variables[0]
        sigmoid_i = torch.sigmoid(i)
        return grad_output * (sigmoid_i * (1 + i * (1 - sigmoid_i)))


class MemoryEfficientSwish(nn.Module):
    def forward(self, x):
        return SwishImplementation.apply(x)


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class My_Bn(nn.Module):
    def __init__(self):
        super(My_Bn, self).__init__()

    def forward(self, x):
        return x - nn.AdaptiveAvgPool2d(1)(x)


class BatchRenormalization2D(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.01, r_d_max_inc_step=0.0001):
        super(BatchRenormalization2D, self).__init__()

        self.eps = eps
        self.momentum = torch.tensor((momentum), requires_grad=False)

        self.gamma = torch.nn.Parameter(torch.ones(
            (1, num_features, 1, 1)), requires_grad=True)
        self.beta = torch.nn.Parameter(torch.zeros(
            (1, num_features, 1, 1)), requires_grad=True)

        self.running_avg_mean = torch.ones(
            (1, num_features, 1, 1), requires_grad=False)
        self.running_avg_std = torch.zeros(
            (1, num_features, 1, 1), requires_grad=False)

        self.max_r_max = 3.0
        self.max_d_max = 5.0

        self.r_max_inc_step = r_d_max_inc_step
        self.d_max_inc_step = r_d_max_inc_step

        self.r_max = torch.tensor((1.0), requires_grad=False)
        self.d_max = torch.tensor((0.0), requires_grad=False)

    def forward(self, x):

        device = self.gamma.device

        batch_ch_mean = torch.mean(x, dim=(0, 2, 3), keepdim=True).to(device)
        batch_ch_std = torch.clamp(
            torch.std(x, dim=(0, 2, 3), keepdim=True), self.eps, 1e10).to(device)

        self.running_avg_std = self.running_avg_std.to(device)
        self.running_avg_mean = self.running_avg_mean.to(device)
        self.momentum = self.momentum.to(device)

        self.r_max = self.r_max.to(device)
        self.d_max = self.d_max.to(device)

        if self.training:

            r = torch.clamp(batch_ch_std / self.running_avg_std, 1.0 / self.r_max, self.r_max).to(device).data.to(
                device)
            d = torch.clamp((batch_ch_mean - self.running_avg_mean) / self.running_avg_std, -self.d_max, self.d_max).to(
                device).data.to(device)

            x = ((x - batch_ch_mean) * r) / batch_ch_std + d
            x = self.gamma * x + self.beta

            if self.r_max < self.max_r_max:
                self.r_max += self.r_max_inc_step * x.shape[0]

            if self.d_max < self.max_d_max:
                self.d_max += self.d_max_inc_step * x.shape[0]

        else:

            x = (x - self.running_avg_mean) / self.running_avg_std
            x = self.gamma * x + self.beta

        self.running_avg_mean = self.running_avg_mean + self.momentum * (
                batch_ch_mean.data.to(device) - self.running_avg_mean)
        self.running_avg_std = self.running_avg_std + self.momentum * (
                batch_ch_std.data.to(device) - self.running_avg_std)

        return x


class BCR(nn.Module):
    def __init__(self, kernel, cin, cout, group=1, stride=1, RELU=True, padding=0, BN=False):
        super(BCR, self).__init__()
        if stride > 0:
            self.conv = nn.Conv2d(in_channels=cin, out_channels=cout, kernel_size=kernel, groups=group, stride=stride,
                                  padding=padding)
        else:
            self.conv = nn.ConvTranspose2d(in_channels=cin, out_channels=cout, kernel_size=kernel, groups=group,
                                           stride=int(abs(stride)), padding=padding)
        self.relu = nn.ReLU(inplace=True)
        # self.relu = nn.LeakyReLU(negative_slope=0.1)

        if RELU:
            if BN:
                self.Bn = My_Bn()
                self.Module = nn.Sequential(
                    self.Bn,
                    self.conv,
                    self.relu
                )
            else:
                self.Module = nn.Sequential(
                    self.conv,
                    self.relu
                )
        else:
            if BN:
                # self.Bn = nn.BatchNorm2d(num_features=cin)
                self.Bn = My_Bn()
                self.Module = nn.Sequential(
                    self.Bn,
                    self.conv,
                )
            else:
                self.Module = nn.Sequential(
                    self.conv,
                )

    def forward(self, x):
        output = self.Module(x)
        return output


class denselayer(nn.Module):
    def __init__(self, cin, cout=31, RELU=True):
        super(denselayer, self).__init__()
        self.compressLayer = BCR(
            kernel=3, cin=cin, cout=cout, RELU=True, padding=1, BN=True)
        self.actlayer = BCR(kernel=1, cin=cout, cout=cout,
                            group=1, RELU=RELU, BN=True)
        # self.Conv2d = BCR(kernel=3,cin=cin,cout=cout,group=1,RELU=RELU,padding=1,BN=False)
        # self.bn = My_Bn()

    def forward(self, x):
        output = self.compressLayer(x)
        output = self.actlayer(output)
        # output = self.bn(output)
        return output


class Updenselayer(nn.Module):
    def __init__(self, cin, cout=31, RELU=True):
        super(Updenselayer, self).__init__()
        self.compressLayer = BCR(
            kernel=1, cin=cin, cout=cout, RELU=True, BN=False)
        self.actlayer = BCR(kernel=4, cin=cout, cout=cout,
                            group=1, RELU=RELU, padding=1, stride=-2, BN=False)
        # self.Conv2d = BCR(kernel=3,cin=cin,cout=cout,group=1,RELU=RELU,padding=1,BN=False)

    def forward(self, x):
        output = self.compressLayer(x)
        output = self.actlayer(output)
        return output


class recon_net(nn.Module):
    def __init__(self, cin, cout=31, RELU=True):
        super(recon_net, self).__init__()
        self.convlayer = nn.Sequential(
            Updenselayer(cin=31, cout=62, RELU=True),
            denselayer(cin=62, cout=62),
            Updenselayer(cin=62, cout=128, RELU=True),
            denselayer(cin=128, cout=128),
            Updenselayer(cin=128, cout=31, RELU=False),
        )
        self.bn = My_Bn()
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x_ = self.pool(x)
        x = self.convlayer(x)
        x = self.bn(x)
        output = x + x_
        return output


class Attention(nn.Module):
    def __init__(self, channels, hidden_size):
        super(Attention, self).__init__()
        self.linear0 = nn.Linear(channels, hidden_size, bias=True)
        self.relu0 = nn.ReLU()
        self.linear1 = nn.Linear(hidden_size, channels, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x1 = nn.AdaptiveAvgPool2d(1)(x)
        x1 = torch.abs(x).mean(dim=2, keepdim=True).mean(dim=3, keepdim=True)
        x1 = x1.view(x1.size(0), -1)
        x1 = self.sigmoid(self.linear1(self.relu0(self.linear0(x1))))
        output = x1.view(x1.shape[0], x1.shape[1], 1, 1) * x
        return output


class stage_r(nn.Module):
    def __init__(self, cin, cout, final=False, attention=False, rec_num=8):
        super(stage_r, self).__init__()
        self.Upconv = BCR(kernel=3, cin=cin, cout=cout, stride=1, padding=1)
        f_cout = cout if final else (cout + 1)
        self.rec_num = rec_num

        self.recursive_layer0 = BCR(
            kernel=3, cin=cout, cout=cout, padding=1, RELU=True, BN=True)
        self.recursive_layer1 = BCR(
            kernel=1, cin=cout, cout=cout, padding=0, RELU=True, BN=True)
        self.attention = attention

        if self.attention:
            self.attention_layer = Attention(
                channels=2 * cout, hidden_size=cout)

        self.denselayer = denselayer(cin=cout * 2, cout=f_cout, RELU=False)

    def forward(self, HSI, MSI, extra_data=None):
        MSI = self.Upconv(MSI)
        assert (MSI.shape == HSI.shape)
        # x = torch.cat([HSI, MSI], 1)
        x = HSI

        for _ in range(self.rec_num):
            # if self.attention:
            #     x = self.attention_layer(x)
            x = self.recursive_layer0(x)
            x = self.recursive_layer1(x)
            # x = torch.cat([x, MSI], 1)
            x = x + MSI

        x = self.denselayer(torch.cat([x, MSI], 1))

        if x.shape[1] != MSI.shape[1]:
            output = torch.tanh(x[:, :MSI.shape[1], :, :]) + MSI
            output = torch.cat(
                (output, torch.sigmoid(x[:, MSI.shape[1]:, :, :])), 1)
        else:
            output = torch.tanh(x) + MSI
            # output = torch.tanh(x)
        return output


class stage_r_v2(nn.Module):
    def __init__(self, cin, cout, final=False, attention=False, rec_num=8):
        super(stage_r_v2, self).__init__()
        self.Upconv = BCR(kernel=3, cin=cin, cout=cout, stride=1, padding=1)
        f_cout = cout if final else (cout + 1)
        self.rec_num = rec_num

        self.recursive_layer0 = BCR(
            kernel=3, cin=2 * cout, cout=2 * cout, padding=1, RELU=True, BN=True)
        self.recursive_layer1 = BCR(
            kernel=1, cin=2 * cout, cout=cout, padding=0, RELU=True, BN=True)
        self.attention = attention
        if self.attention:
            self.attention_layer = Attention(
                channels=2 * cout, hidden_size=cout)

        self.denselayer = denselayer(cin=cout * 2, cout=f_cout, RELU=False)

    def forward(self, HSI, MSI, extra_data=None):
        MSI = self.Upconv(MSI)
        assert (MSI.shape == HSI.shape)
        x = torch.cat([HSI, MSI], 1)

        for _ in range(self.rec_num):
            if self.attention:
                x = self.attention_layer(x)
            x = self.recursive_layer0(x)
            x = self.recursive_layer1(x)
            x = torch.cat([x, MSI], 1)

        x = self.denselayer(x)

        if x.shape[1] != MSI.shape[1]:
            output = torch.tanh(x[:, :MSI.shape[1], :, :]) + MSI
            output = torch.cat(
                (output, torch.sigmoid(x[:, MSI.shape[1]:, :, :])), 1)
        else:
            output = torch.tanh(x) + MSI
            # output = torch.tanh(x)
        return output


class stage_r_v3(nn.Module):
    def __init__(self, cin, cout, final=False, attention=False, rec_num=8):
        super(stage_r_v3, self).__init__()
        self.Upconv = BCR(kernel=3, cin=cin, cout=cout,
                          stride=1, padding=1, BN=True)
        self.pooling = nn.AdaptiveAvgPool2d(1)
        f_cout = cout if final else (cout + 1)
        self.num_rec = rec_num

        self.recursive_layer0 = BCR(
            kernel=3, cin=2 * cout, cout=cout, padding=1, RELU=False, BN=True)
        self.act0 = nn.ReLU()
        self.recursive_layer1 = BCR(
            kernel=1, cin=cout, cout=cout, padding=0, RELU=False, BN=True)
        self.act1 = nn.ReLU()

        self.attention = attention
        if self.attention:
            self.attention_layer = Attention(
                channels=2 * cout, hidden_size=cout)
            self.attention_layer1 = Attention(
                channels=2 * cout, hidden_size=cout)

        self.denselayer = denselayer(cin=cout * 2, cout=f_cout, RELU=False)

    def forward(self, HSI, MSI):
        MSI = self.Upconv(MSI)
        assert (MSI.shape == HSI.shape)
        x = torch.cat([HSI, MSI], 1)

        for _ in range(self.num_rec):
            if self.attention:
                x = self.attention_layer(x)

            x = self.act0(self.recursive_layer0(x))
            x = self.act1(self.recursive_layer1(x))

        x = torch.cat([x, MSI], 1)

        if self.attention:
            x = self.attention_layer1(x)

        x = self.denselayer(x)

        if x.shape[1] != MSI.shape[1]:
            output = torch.tanh(x[:, :MSI.shape[1], :, :]) + MSI
            output = torch.cat(
                (output, torch.sigmoid(x[:, MSI.shape[1]:, :, :])), 1)
        else:
            output = torch.tanh(x) + MSI

        return output


class stage(nn.Module):
    def __init__(self, cin, cout, final=False, extra=0):
        super(stage, self).__init__()
        self.Upconv = BCR(kernel=3, cin=cin, cout=cout, stride=1, padding=1)
        if final:
            f_cout = cout + 1
        else:
            f_cout = cout

        self.denselayers = nn.ModuleList([
            nn.Sequential(Attention(channels=2 * cout + extra, hidden_size=2 * cout),
                          denselayer(cin=2 * cout + extra, cout=cout * 2)),
            nn.Sequential(Attention(channels=4 * cout + extra, hidden_size=2 * cout),
                          denselayer(cin=4 * cout + extra, cout=cout * 2)),
            nn.Sequential(Attention(channels=6 * cout + extra, hidden_size=2 * cout),
                          denselayer(cin=6 * cout + extra, cout=cout * 2)),
            nn.Sequential(Attention(channels=8 * cout + extra, hidden_size=2 * cout),
                          denselayer(cin=8 * cout + extra, cout=cout * 2)),
            nn.Sequential(Attention(channels=10 * cout + extra, hidden_size=2 * cout),
                          denselayer(cin=10 * cout + extra, cout=cout * 2)),
            nn.Sequential(Attention(channels=12 * cout + extra, hidden_size=2 * cout),
                          denselayer(cin=12 * cout + extra, cout=cout * 2)),
            nn.Sequential(Attention(channels=14 * cout + extra, hidden_size=2 * cout),
                          denselayer(cin=14 * cout + extra, cout=cout * 2)),
            nn.Sequential(Attention(channels=16 * cout + extra, hidden_size=2 * cout),
                          denselayer(cin=16 * cout + extra, cout=f_cout, RELU=False))])

    def forward(self, HSI, MSI, extra_data=None):
        MSI = self.Upconv(MSI)
        if extra_data is not None:
            assert (MSI.shape == extra_data.shape)
        assert (MSI.shape == HSI.shape)
        if extra_data is not None:
            x = torch.cat([HSI, MSI, extra_data], 1)
        else:
            x = torch.cat([HSI, MSI], 1)
        x = [x]
        for layer in self.denselayers:
            x_ = layer(torch.cat(x, 1))
            x.append(x_)

        if extra_data is not None:
            if x[-1].shape[1] != HSI.shape[1]:
                output = torch.tanh(x[-1][:, :HSI.shape[1], :, :]) + HSI
                output = torch.cat((output, torch.sigmoid(
                    output[:, HSI.shape[1]:, :, :])), 1)
            else:
                output = torch.tanh(x[-1]) + extra_data
        else:
            if x[-1].shape[1] != MSI.shape[1]:
                output = torch.tanh(x[-1][:, :MSI.shape[1], :, :]) + MSI
                output = torch.cat(
                    (output, torch.sigmoid(x[-1][:, MSI.shape[1]:, :, :])), 1)
            else:
                output = torch.tanh(x[-1]) + MSI
        return output


class RefinedNet(nn.Module):
    def __init__(self, cin, cout, rec_num):
        super(RefinedNet, self).__init__()
        self.rec_num = rec_num
        self.conv0 = BCR(kernel=3, cin=cin, cout=cout,
                         stride=1, RELU=False, padding=1, BN=True)
        # self.act0 = nn.LeakyReLU(negative_slope=1e-3)
        # self.act0 = nn.PReLU(num_parameters=1, init=0.001)
        self.act0 = nn.ReLU()

        self.conv1 = BCR(kernel=1, cin=cout, cout=cout,
                         stride=1, RELU=False, padding=0, BN=True)
        # self.act1 = nn.LeakyReLU(negative_slope=1e-3)
        # self.act1 = nn.PReLU(num_parameters=1, init=0.001)
        self.act1 = nn.ReLU()

    def forward(self, HSI):
        HSI_ = HSI
        for _ in range(self.rec_num):
            HSI_ = self.act1(self.conv1(self.act0(self.conv0(HSI_))))

        return HSI_


class RecNet(nn.Module):
    def __init__(self):
        super(RecNet, self).__init__()
        self.stages = nn.ModuleList([
            stage_v4(cin=3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=31, final=True, attention=True)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.refine = RefinedNet_v1(cin=31, cout=31)

    def forward(self, HSI, MSI):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [np.arange(8) * 4, np.arange(16) * 2]
        ref[0][-1] = 30
        ref[1][-1] = 30
        for index, s in enumerate(self.stages):
            if index < 2:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI
        refined_hsi = self.refine(refined_hsi)

        return MSI, HSI, refined_hsi


class RecNet_v2(nn.Module):
    def __init__(self):
        super(RecNet_v2, self).__init__()
        self.stages = nn.ModuleList([
            # stage_v4(cin=3, cout=8, final=True, attention=True),
            # stage_v4(cin=8 + 3, cout=8, final=True, attention=True),
            # stage_v4(cin=8 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=3, cout=31, final=True, attention=True)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.refine = RefinedNet_v1(cin=31, cout=31)

    def forward(self, HSI, MSI, extra_data=None):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]

        # ref = [
        #     np.array(range(8)) * 4,
        #     np.array(range(8)) * 4 + 2,
        #     np.array(range(16)) * 2,
        #     # np.array(range(16)) * 2 + 1
        # ]

        # ref[1][-1] = 30
        # ref[2][-1] = 30

        for index, s in enumerate(self.stages):
            # if index < 3:
            #     HSI_ = HSI[:, ref[index], :, :]
            # else:
            #     HSI_ = HSI
            HSI_ = HSI

            # if index in [1, 2, 3]:
            #     msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            # else:
            #     msi_ = s(HSI_, MSI[index])
            msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI
        # refined_hsi.clamp(min=0, max=0.95)
        refined_hsi = self.refine(refined_hsi)

        return MSI, HSI, refined_hsi


class RecNet_v3(nn.Module):
    def __init__(self):
        super(RecNet_v3, self).__init__()
        self.stages = nn.ModuleList([
            stage_r_v2(cin=3, cout=8, final=True, attention=True, rec_num=6),
            stage_r_v2(cin=8 + 3, cout=8, final=True,
                       attention=True, rec_num=6),
            stage_r_v2(cin=8 + 3, cout=16, final=True,
                       attention=True, rec_num=6),
            # stage_r_v2(cin=16 + 3, cout=16, final=True, attention=True),
            stage_r_v2(cin=16 + 3, cout=31, final=True,
                       attention=True, rec_num=6)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        # self.refine = nn.Sequential(denselayer(cin=31, cout=31))
        self.pool_1 = nn.AdaptiveAvgPool2d(1)
        self.refine = RefinedNet(cin=31, cout=31, rec_num=1)

    def forward(self, HSI, MSI, extra_data=None):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.array(range(8)) * 4,
            np.array(range(8)) * 4 + 2,
            np.array(range(16)) * 2,
            # np.array(range(16)) * 2 + 1
        ]

        ref[1][-1] = 30
        ref[2][-1] = 30
        # ref[3][-1] = 30

        for index, s in enumerate(self.stages):
            if index < 3:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI

        refined_hsi = self.refine(
            refined_hsi - self.pool_1(refined_hsi)) + refined_hsi

        return MSI, HSI, refined_hsi


class RecNet_v4(nn.Module):
    def __init__(self):
        super(RecNet_v4, self).__init__()
        self.stages = nn.ModuleList([
            stage_r_v2(cin=3, cout=8, final=True, attention=False, rec_num=1),
            stage_r_v2(cin=8 + 3, cout=8, final=True,
                       attention=False, rec_num=1),
            stage_r_v2(cin=8 + 3, cout=16, final=True,
                       attention=False, rec_num=1),
            stage_r_v2(cin=16 + 3, cout=16, final=True,
                       attention=False, rec_num=1),
            stage_r_v2(cin=16 + 3, cout=31, final=True,
                       attention=False, rec_num=1)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        # self.refine = nn.Sequential(denselayer(cin=31, cout=31))
        self.pool_1 = nn.AdaptiveAvgPool2d(1)
        self.refine = RefinedNet(cin=31, cout=31, rec_num=1)

    def forward(self, HSI, MSI, extra_data=None):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.array(range(8)) * 4,
            np.array(range(8)) * 4 + 2,
            np.array(range(16)) * 2,
            np.array(range(16)) * 2 + 1
        ]

        ref[1][-1] = 30
        ref[2][-1] = 30
        ref[3][-1] = 30

        for index, s in enumerate(self.stages):
            if index < 4:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3, 4]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI

        refined_hsi = self.refine(
            refined_hsi - self.pool_1(refined_hsi)) + refined_hsi

        return MSI, HSI, refined_hsi


class Attention_version(nn.Module):
    def __init__(self, channels, hidden_size):
        super(Attention_version, self).__init__()
        self.linear0 = nn.Linear(channels, hidden_size, bias=True)
        self.relu0 = nn.ReLU(inplace=False)
        self.linear1 = nn.Linear(hidden_size, channels, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = nn.AdaptiveAvgPool2d(1)(x)
        x0 = x1 = x1.view(x1.size(0), -1)
        x1 = self.sigmoid(self.linear1(self.relu0(self.linear0(x1))))
        output = x1.view(x1.shape[0], x1.shape[1], 1, 1) * x
        return output, x0, x1

class stage_r_v2_vision(nn.Module):
    def __init__(self, cin, cout, final=False, attention=False, rec_num=8):
        super(stage_r_v2_vision, self).__init__()
        self.Upconv = BCR(kernel=3, cin=cin, cout=cout, stride=1, padding=1)
        f_cout = cout if final else (cout + 1)
        self.rec_num = rec_num

        self.recursive_layer0 = BCR(
            kernel=3, cin=2 * cout, cout=2 * cout, padding=1, RELU=True, BN=True)
        self.recursive_layer1 = BCR(
            kernel=1, cin=2 * cout, cout=cout, padding=0, RELU=True, BN=True)
        self.attention = attention
        if self.attention:
            self.attention_layer = Attention_version(
                channels=2 * cout, hidden_size=cout)

        self.denselayer = denselayer(cin=cout * 2, cout=f_cout, RELU=False)

    def forward(self, HSI, MSI, extra_data=None):
        MSI = self.Upconv(MSI)
        assert (MSI.shape == HSI.shape)
        x = torch.cat([HSI, MSI], 1)
        a_x = x.clone()

        b_x = None
        alpha_x0, alpha_x1 = None, None
        for _ in range(self.rec_num):
            if self.attention:
                x, alpha_x0, alpha_x1 = self.attention_layer(x)
                b_x = x.clone()

            x = self.recursive_layer0(x)
            x = self.recursive_layer1(x)
            x = torch.cat([x, MSI], 1)

        x = self.denselayer(x)

        if x.shape[1] != MSI.shape[1]:
            output = torch.tanh(x[:, :MSI.shape[1], :, :]) + MSI
            output = torch.cat(
                (output, torch.sigmoid(x[:, MSI.shape[1]:, :, :])), 1)
        else:
            output = torch.tanh(x) + MSI
            # output = torch.tanh(x)
        return output, a_x, b_x, alpha_x0, alpha_x1


class RecNet_v5(nn.Module):
    def __init__(self):
        super(RecNet_v5, self).__init__()
        self.stages = nn.ModuleList([
            stage_r_v2_vision(cin=3, cout=8, final=True,
                              attention=True, rec_num=1),
            stage_r_v2_vision(cin=8 + 3, cout=8, final=True,
                              attention=True, rec_num=1),
            stage_r_v2_vision(cin=8 + 3, cout=16, final=True,
                              attention=True, rec_num=1),
            # stage_r_v2(cin=16 + 3, cout=16, final=True, attention=True),
            stage_r_v2_vision(cin=16 + 3, cout=31, final=True,
                              attention=True, rec_num=1)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        # self.refine = nn.Sequential(denselayer(cin=31, cout=31))
        self.pool_1 = nn.AdaptiveAvgPool2d(1)
        self.refine = RefinedNet(cin=31, cout=31, rec_num=1)

    def forward(self, HSI, MSI, extra_data=None):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.array(range(8)) * 4,
            np.array(range(8)) * 4 + 2,
            np.array(range(16)) * 2,
            # np.array(range(16)) * 2 + 1
        ]

        ref[1][-1] = 30
        ref[2][-1] = 30
        # ref[3][-1] = 30
        a_x, b_x, alpha_x0, alpha_x1 = None, None, None, None
        for index, s in enumerate(self.stages):
            if index < 3:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3]:
                msi_, a_x, b_x, alpha_x0, alpha_x1 = s(
                    HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_, a_x, b_x, alpha_x0, alpha_x1 = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI
        # refined_hsi.clamp(min=0, max=0.95)
        refined_hsi = self.refine(
            refined_hsi - self.pool_1(refined_hsi)) + refined_hsi

        return MSI, HSI, refined_hsi, a_x, b_x, alpha_x0, alpha_x1

class SpeNet_advanced(nn.Module):
    def __init__(self, extra=[0, 0, 0]):
        super(SpeNet_advanced, self).__init__()
        # self.stages = nn.ModuleList([
        #     stage(cin=3,cout=8,extra = extra[0]),
        #     stage(cin=8+3,cout=16,extra = extra[1]),
        #     stage(cin=16+3,cout=31,extra = extra[2],final=True)])
        self.stages = nn.ModuleList([
            stage(cin=3, cout=8, extra=extra[0]),
            stage(cin=8 + 3, cout=16, extra=extra[1]),
            stage(cin=16 + 3, cout=31, extra=extra[2], final=True)])
        # self.scale_learning = scale_learning()
        self.pool = nn.AdaptiveAvgPool2d(1)
        # self.refine = BCR(kernel = 3,cin = 31,cout = 31,stride=1,padding=1,BN=False)
        self.refine = nn.Sequential(
            denselayer(cin=31, cout=31))
        # self.recon_net = recon_net(cin = 31)

    def forward(self, HSI, MSI, extra_data=None):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        # scale = self.scale_learning(HSI)
        # HSI = HSI_.detach()- self.pool(HSI)
        # HSI = HSI- self.pool(HSI)
        ref = [np.array(range(8)) * 4, np.array(range(16)) * 2]
        ref[0][-1] = 30
        ref[1][-1] = 30
        for index, stage in enumerate(self.stages):
            if index < 2:
                HSI_ = HSI[:, ref[index], :, :]
                if extra_data != None:
                    ex_data = extra_data[:, ref[index], :, :]
            else:
                HSI_ = HSI
                if extra_data != None:
                    ex_data = extra_data
            if index in [1, 2]:
                if extra_data != None:
                    msi_ = stage(HSI_, torch.cat(
                        (MSI[index], MSI[0]), 1), extra_data=ex_data)
                else:
                    msi_ = stage(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                if extra_data != None:
                    msi_ = stage(HSI_, MSI[index], extra_data=ex_data)
                else:
                    msi_ = stage(HSI_, MSI[index])

            MSI.append(msi_)
        refined_hsi = MSI[-1][:, :31, :, :] + HSI
        refined_hsi = self.refine(refined_hsi) + refined_hsi
        return MSI, HSI, refined_hsi

# Block
class Block(nn.Module):
    def __init__(self, cin, cout, relu=True, BN=True):
        super(Block, self).__init__()
        self.layers = nn.Sequential(
            Attention(channels=cin, hidden_size=cin // 2),
            BCR(kernel=3, cin=cin, cout=cout, padding=1, RELU=True, BN=BN),
            BCR(kernel=1, cin=cout, cout=cout, padding=0, RELU=relu, BN=BN)
        )

    def forward(self, x):
        x = self.layers(x)
        return x


class stage_v4(nn.Module):
    def __init__(self, cin, cout, final=False, attention=False):
        super(stage_v4, self).__init__()
        self.Upconv = BCR(kernel=3, cin=cin, cout=cout,
                          stride=1, padding=1, RELU=True)

        self.attention = attention
        f_cout = cout if final else (cout + 1)

        self.fusion_layer0 = nn.Sequential(
            BCR(kernel=3, cin=2 * cout, cout=2 *
                                             cout, padding=1, RELU=True, BN=True),
            BCR(kernel=1, cin=2 * cout, cout=1 *
                                             cout, padding=0, RELU=True, BN=True)
        )

        if self.attention:
            self.attention_layer = Attention(
                channels=2 * cout, hidden_size=cout)

        self.denselayer = denselayer(cin=2 * cout, cout=f_cout, RELU=False)

    def forward(self, HSI, MSI):
        MSI = self.Upconv(MSI)

        assert (MSI.shape == HSI.shape)
        x = torch.cat([HSI, MSI], 1)

        if self.attention:
            x = self.attention_layer(x)

        x = self.fusion_layer0(x)

        x = torch.cat([x, MSI], 1)
        x = self.denselayer(x)

        if x.shape[1] != MSI.shape[1]:
            output = torch.tanh(x[:, :MSI.shape[1], :, :]) + MSI
            output = torch.cat(
                (output, torch.sigmoid(x[:, MSI.shape[1]:, :, :])), 1)
        else:
            output = torch.tanh(x) + MSI
        return output


class FusionBlock(nn.Module):
    def __init__(self, cin, cout, final_cout, activate=None):
        super(FusionBlock, self).__init__()
        self.Upconv = BCR(kernel=3, cin=cin, cout=cout,
                          stride=1, padding=1, RELU=True)

        self.fusion_layers = nn.ModuleList([
            Block(cin=2 * cout, cout=cout, relu=True),
            denselayer(cin=2 * cout, cout=final_cout)
        ])

        self.activate = activate

    def forward(self, HSI, MSI):
        MSI = self.Upconv(MSI)

        assert (MSI.shape == HSI.shape)

        x = HSI
        for layer in self.fusion_layers:
            x = torch.cat([x, MSI], 1)
            x = layer(x)

        output = (x + MSI) if self.activate is None else (self.activate(x) + MSI)

        return output


class RefinedNet_v1(nn.Module):
    def __init__(self, cin, cout):
        super(RefinedNet_v1, self).__init__()
        self.denselayer0 = denselayer(cin=cin, cout=cout, RELU=True)
        self.denselayer1 = denselayer(cin=cin, cout=cout, RELU=True)

    def forward(self, HSI):
        x = self.denselayer0(HSI)
        x = self.denselayer1(x)
        x = HSI + x

        return x


class RefinedNet_v2(nn.Module):
    def __init__(self, cin, cout):
        super(RefinedNet_v2, self).__init__()
        self.block0 = DenseBlock(cin=cin, cout=2 * cout, attention=True)
        self.block1 = DenseBlock(cin=2 * cout, cout=2 * cout, attention=True)
        self.block2 = DenseBlock(cin=2 * cout, cout=2 * cout, attention=True)
        self.block3 = denselayer(cin=2 * cout, cout=cout, RELU=True)

    def forward(self, HSI):
        x = self.block0(HSI)
        x = x + self.block1(self.block2(x))
        x = HSI + self.block3(x)

        return x


class DenseBlock(nn.Module):
    def __init__(self, cin, cout, attention=False):
        super(DenseBlock, self).__init__()
        if attention:
            self.layers = nn.Sequential(
                BCR(kernel=3, cin=cin, cout=cout,
                    padding=1, BN=True, RELU=True),
                # nn.LeakyReLU(negative_slope=1e-1),
                Attention(channels=cout, hidden_size=cout // 2),
                BCR(kernel=1, cin=cout, cout=cout,
                    padding=0, BN=True, RELU=True),
                # nn.LeakyReLU(negative_slope=1e-1),
                Attention(channels=cout, hidden_size=cout // 2)
            )
        else:
            self.layers = nn.Sequential(
                BCR(kernel=3, cin=cin, cout=cout,
                    padding=1, BN=True, RELU=True),
                # nn.LeakyReLU(negative_slope=1e-1),
                BCR(kernel=1, cin=cout, cout=cout,
                    padding=0, BN=True, RELU=True),
                # nn.LeakyReLU(negative_slope=1e-1)
            )

    def forward(self, x):
        return self.layers(x)


class Mean_delta(nn.Module):
    def __init__(self, cin, cout, hidden):
        super(Mean_delta, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mean_delta_net = nn.Sequential(
            nn.Linear(in_features=cin, out_features=hidden, bias=True),
            nn.LeakyReLU(negative_slope=1e-2),
            nn.Linear(in_features=hidden, out_features=cout, bias=True),
            nn.Tanh()
        )

    def forward(self, x):
        x1 = self.pool(x)
        x1 = x1.view(x1.size(0), -1)
        x1 = self.mean_delta_net(x1)
        x1 = x + x1.view(x1.shape[0], x1.shape[1], 1, 1)

        return x1


class BRCR(nn.Module):
    def __init__(self, kernel, cin, cout, group=1, stride=1, RELU=True, padding=0, BN=False):
        super(BRCR, self).__init__()
        if BN:
            self.BRN = BatchRenormalization2D(num_features=cin)
        if stride > 0:
            self.conv = nn.Conv2d(in_channels=cin, out_channels=cout, kernel_size=kernel, groups=group, stride=stride,
                                  padding=padding)
        else:
            self.conv = nn.ConvTranspose2d(in_channels=cin, out_channels=cout, kernel_size=kernel, groups=group,
                                           stride=int(abs(stride)), padding=padding)
        self.act = nn.ReLU()

        if RELU:
            if BN:
                self.module = nn.Sequential(
                    self.BRN,
                    self.conv,
                    self.act
                )
            else:
                self.module = nn.Sequential(
                    self.conv,
                    self.act
                )
        else:
            if BN:
                self.module = nn.Sequential(
                    self.BRN,
                    self.conv
                )
            else:
                self.module = nn.Sequential(
                    self.conv
                )

    def forward(self, x):
        output = self.module(x)
        return output


class denselayer_BRN(nn.Module):
    def __init__(self, cin, cout, RELU=True):
        super(denselayer_BRN, self).__init__()
        self.layer0 = BRCR(kernel=3, cin=cin, cout=cout,
                           padding=1, RELU=True, BN=True)
        self.layer1 = BRCR(kernel=1, cin=cout, cout=cout, BN=True, RELU=RELU)

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        return x


# class RecNet_v6(nn.Module):
#     def __init__(self):
#         super(RecNet_v6, self).__init__()
#         self.stages = nn.ModuleList([
#             stage_v4(cin=3, cout=8, final=True, attention=True),
#             stage_v4(cin=8 + 3, cout=8, final=True, attention=True),
#             stage_v4(cin=8 + 3, cout=16, final=True, attention=True),
#             stage_v4(cin=16 + 3, cout=16, final=True, attention=True),
#             stage_v4(cin=16 + 3, cout=31, final=True, attention=True)
#         ])
#         self.pool = nn.AdaptiveAvgPool2d(1)
#
#         self.refine = RefinedNet_v1(cin=31, cout=31)
#
#     def forward(self, HSI, MSI):
#         MSI = MSI - self.pool(MSI)
#         MSI = [MSI]
#         ref = [
#             np.array(range(8)) * 4,
#             np.array(range(8)) * 4 + 2,
#             np.array(range(16)) * 2,
#             np.array(range(16)) * 2 + 1
#         ]
#
#         ref[1][-1] = 30
#         ref[2][-1] = 30
#         ref[3][-1] = 30
#
#         for index, s in enumerate(self.stages):
#             if index < 4:
#                 HSI_ = HSI[:, ref[index], :, :]
#             else:
#                 HSI_ = HSI
#
#             if index in [1, 2, 3, 4]:
#                 msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
#             else:
#                 msi_ = s(HSI_, MSI[index])
#
#             MSI.append(msi_)
#
#         refined_hsi = MSI[-1][:, :31, :, :] + HSI
#
#         refined_hsi = self.refine(refined_hsi)
#
#         return MSI, HSI, refined_hsi


class ResNet(nn.Module):
    def __init__(self):
        super(ResNet, self).__init__()
        self.stages = nn.ModuleList([
            FusionBlock(cin=3, cout=8, final_cout=8, activate=nn.Tanh()),
            FusionBlock(cin=8 + 3, cout=8, final_cout=8, activate=nn.Tanh()),
            FusionBlock(cin=8 + 3, cout=16, final_cout=16, activate=nn.Tanh()),
            FusionBlock(cin=16 + 3, cout=16,
                        final_cout=16, activate=nn.Tanh()),
            FusionBlock(cin=16 + 3, cout=31, final_cout=31, activate=nn.Tanh())
        ])

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.refine = RefinedNet_v1(cin=31, cout=31)

    def forward(self, HSI, MSI):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.array(range(8)) * 4,
            np.array(range(8)) * 4 + 2,
            np.array(range(16)) * 2,
            np.array(range(16)) * 2 + 1
        ]

        ref[1][-1] = 30
        ref[2][-1] = 30
        ref[3][-1] = 30

        for index, s in enumerate(self.stages):
            if index < 4:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3, 4]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI

        # refined_hsi = self.refine(refined_hsi - self.pool_1(refined_hsi)) + refined_hsi
        refined_hsi = self.refine(refined_hsi)

        return MSI, HSI, refined_hsi


class RecNet_v7(nn.Module):
    def __init__(self):
        super(RecNet_v7, self).__init__()
        self.stages = nn.ModuleList([
            stage_v4(cin=3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=31, final=True, attention=True)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.refine = nn.Sequential(
            denselayer_BRN(cin=31, cout=31, RELU=True),
            denselayer_BRN(cin=31, cout=31, RELU=True)
        )

    def forward(self, HSI, MSI):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.array(range(8)) * 4,
            np.array(range(8)) * 4 + 2,
            np.array(range(16)) * 2,
            np.array(range(16)) * 2 + 1
        ]

        ref[1][-1] = 30
        ref[2][-1] = 30
        ref[3][-1] = 30

        for index, s in enumerate(self.stages):
            if index < 4:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3, 4]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI

        refined_hsi = self.refine(refined_hsi) + refined_hsi

        return MSI, HSI, refined_hsi


class RecNet_v8(nn.Module):
    def __init__(self):
        super(RecNet_v8, self).__init__()
        self.stages = nn.ModuleList([
            stage_v4(cin=3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=31, final=True, attention=True),
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.refine = RefinedNet_v1(cin=31, cout=31)

    def forward(self, HSI, MSI):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.arange(8) * 4,
            np.arange(8) * 4 + 1,
            np.arange(8) * 4 + 2,
            np.arange(16) * 2,
            np.arange(16) * 2,
            np.arange(16) * 2 + 1
        ]

        ref[5][-1] = 30

        for index, s in enumerate(self.stages):
            if index < 6:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3, 4, 5, 6]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI

        refined_hsi = self.refine(refined_hsi)

        return MSI, HSI, refined_hsi


class stage_v5(nn.Module):
    def __init__(self, cin, cout, final=False, attention=False):
        super(stage_v5, self).__init__()
        self.Upconv = BCR(kernel=3, cin=cin, cout=cout,
                          stride=1, padding=1, RELU=True)

        self.attention = attention
        f_cout = cout if final else (cout + 1)

        self.fusion_layer0 = nn.Sequential(
            BCR(kernel=3, cin=2 * cout, cout=2 *
                                             cout, padding=1, RELU=True, BN=True),
            BCR(kernel=1, cin=2 * cout, cout=1 *
                                             cout, padding=0, RELU=True, BN=True)
        )

        if self.attention:
            self.attention_layer = Attention(
                channels=2 * cout, hidden_size=cout)

            self.attention_layer1 = Attention(
                channels=2 * cout, hidden_size=cout)

        self.denselayer = denselayer(cin=2 * cout, cout=f_cout, RELU=False)

    def forward(self, HSI, MSI):
        MSI = self.Upconv(MSI)

        assert (MSI.shape == HSI.shape)
        x = torch.cat([HSI, MSI], 1)

        if self.attention:
            x = self.attention_layer(x)

        x = self.fusion_layer0(x)

        x = torch.cat([x, MSI], 1)

        if self.attention:
            x = self.attention_layer1(x)

        x = self.denselayer(x)

        output = torch.tanh(x) + MSI
        return output


class RecNet_v9(nn.Module):
    def __init__(self):
        super(RecNet_v9, self).__init__()
        self.stages = nn.ModuleList([
            stage_v5(cin=3, cout=8, final=True, attention=True),
            stage_v5(cin=8 + 3, cout=8, final=True, attention=True),
            stage_v5(cin=8 + 3, cout=16, final=True, attention=True),
            stage_v5(cin=16 + 3, cout=16, final=True, attention=True),
            stage_v5(cin=16 + 3, cout=31, final=True, attention=True)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.refine = nn.Sequential(
            denselayer_BRN(cin=31, cout=31, RELU=True),
            denselayer_BRN(cin=31, cout=31, RELU=True)
        )

    def forward(self, HSI, MSI):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.array(range(8)) * 4,
            np.array(range(8)) * 4 + 2,
            np.array(range(16)) * 2,
            np.array(range(16)) * 2 + 1
        ]

        ref[1][-1] = 30
        ref[2][-1] = 30
        ref[3][-1] = 30

        for index, s in enumerate(self.stages):
            if index < 4:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3, 4]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI

        refined_hsi = self.refine(refined_hsi) + refined_hsi

        return MSI, HSI, refined_hsi

# 最终版本网络 陈绘琳猜的
class RecNet_v6(nn.Module):
    def __init__(self):
        super(RecNet_v6, self).__init__()
        self.stages = nn.ModuleList([
            stage_v4(cin=3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=31, final=True, attention=True)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.refine = RefinedNet_v1(cin=31, cout=31)

    def forward(self, HSI, MSI):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.array(range(8)) * 4,
            np.array(range(8)) * 4 + 2,
            np.array(range(16)) * 2,
            np.array(range(16)) * 2 + 1
        ]

        ref[1][-1] = 30
        ref[2][-1] = 30
        ref[3][-1] = 30

        for index, s in enumerate(self.stages):
            if index < 4:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3, 4]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :31, :, :] + HSI

        refined_hsi = self.refine(refined_hsi)

        return MSI, HSI, refined_hsi


# IEEEGRSS dataset has 48 channels
class RecNet_v6_realdata(nn.Module):
    def __init__(self):
        super(RecNet_v6_realdata, self).__init__()
        self.stages = nn.ModuleList([
            stage_v4(cin=3, cout=8, final=True, attention=True),
            stage_v4(cin=8 + 3, cout=16, final=True, attention=True),
            stage_v4(cin=16 + 3, cout=24, final=True, attention=True),
            stage_v4(cin=24 + 3, cout=24, final=True, attention=True),
            stage_v4(cin=24 + 3, cout=48, final=True, attention=True)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.refine = RefinedNet_v1(cin=48, cout=48)

    def forward(self, HSI, MSI):
        MSI = MSI - self.pool(MSI)
        MSI = [MSI]
        ref = [
            np.arange(8) * 6,
            np.arange(16) * 3 + 2,
            np.arange(24) * 2,
            np.arange(24) * 2 + 1
        ]

        for index, s in enumerate(self.stages):
            if index < 4:
                HSI_ = HSI[:, ref[index], :, :]
            else:
                HSI_ = HSI

            if index in [1, 2, 3, 4]:
                msi_ = s(HSI_, torch.cat((MSI[index], MSI[0]), 1))
            else:
                msi_ = s(HSI_, MSI[index])

            MSI.append(msi_)

        refined_hsi = MSI[-1][:, :48, :, :] + HSI

        refined_hsi = self.refine(refined_hsi)

        return MSI, HSI, refined_hsi
