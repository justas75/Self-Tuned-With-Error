import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.functional as F

class ReshapeTo2D(nn.Module):

    def __init__(self):
        super(ReshapeTo2D, self).__init__()

    def forward(self,x):
        return torch.reshape(x, (x.shape[0], x.shape[1], x.shape[2]*x.shape[3]))

class ReshapeTo3D(nn.Module):
    def __init__(self):
        super(ReshapeTo3D, self).__init__()

    def forward(self,x):
        return  torch.reshape(x, (x.shape[0], x.shape[1], int(np.sqrt(x.shape[2])), int(np.sqrt(x.shape[2]))))

class TransDimen(nn.Module):
    def __init__(self):
        super(TransDimen, self).__init__()

    def forward(self,x):
        #print(x.shape)
        return torch.Tensor.permute(x,[0,2,1])

def PSNR_GPU(im_true, im_fake):
    im_true *= 255
    im_fake *= 255
    # 用于数字的四舍五入
    im_true = im_true.round()
    im_fake = im_fake.round()
    data_range = 255
    esp = 1e-12
    C = im_true.size()[0]
    H = im_true.size()[1]
    W = im_true.size()[2]
    Itrue = im_true.clone()
    Ifake = im_fake.clone()
    mse = nn.MSELoss(reduce=False)
    err = mse(Itrue, Ifake).sum() / (C*H*W)
    psnr = 10. * np.log((data_range**2)/(err.data + esp)) / np.log(10.)
    return psnr

def SAM_GPU(im_true, im_fake):
    C = im_true.size()[0]
    H = im_true.size()[1]
    W = im_true.size()[2]
    esp = 1e-12
    Itrue = im_true.clone()#.resize_(C, H*W)
    Ifake = im_fake.clone()#.resize_(C, H*W)
    nom = torch.mul(Itrue, Ifake).sum(dim=0)#.resize_(H*W)
    denominator = Itrue.norm(p=2, dim=0, keepdim=True).clamp(min=esp) * \
                  Ifake.norm(p=2, dim=0, keepdim=True).clamp(min=esp)
    denominator = denominator.squeeze()
    sam = torch.div(nom, denominator).acos()
    sam[sam != sam] = 0
    sam_sum = torch.sum(sam) / (H * W) / np.pi * 180
    return sam_sum


def PSNR_GPU_2(im_true, im_fake):
    im_true *= 255
    im_fake *= 255
    # 用于数字的四舍五入
    im_true = im_true.round()
    im_fake = im_fake.round()
    data_range = 255
    esp = 1e-12
    B = im_true.size()[0]
    C = im_true.size()[1]
    H = im_true.size()[2]
    W = im_true.size()[3]
    Itrue = im_true.clone()
    Ifake = im_fake.clone()
    mse = torch.nn.MSELoss(reduction='sum')
    err = mse(Itrue, Ifake) / (B *C*H*W)
    psnr = 10. * torch.log10((data_range**2) / (err + esp)) / torch.log10(torch.tensor(10.))
    return psnr

def SAM_GPU_2(im_true, im_fake):
    C = im_true.size()[1]
    H = im_true.size()[2]
    W = im_true.size()[3]
    esp = 1e-12
    Itrue = im_true.clone().view(C, -1)
    Ifake = im_fake.clone().view(C, -1)
    nom = torch.mul(Itrue, Ifake).sum(dim=0)
    denominator = Itrue.norm(p=2, dim=0, keepdim=True).clamp(min=esp) * \
                  Ifake.norm(p=2, dim=0, keepdim=True).clamp(min=esp)
    denominator = denominator.squeeze()
    sam = torch.div(nom, denominator).acos()
    sam[sam != sam] = 0
    sam_sum = torch.sum(sam) / (H * W) / torch.tensor(np.pi) * 180
    return sam_sum



def calculate_ssim_gpu(output, target, window_size=11, sigma=1.5, data_range=255):
    C = output.size(1)
    H = output.size(2)
    W = output.size(3)
    window = create_window(window_size, sigma, C).to(output.device)

    mu1 = torch.nn.functional.conv2d(output, window, padding=window_size//2, groups=C)
    mu2 = torch.nn.functional.conv2d(target, window, padding=window_size//2, groups=C)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.nn.functional.conv2d(output * output, window, padding=window_size//2, groups=C) - mu1_sq
    sigma2_sq = torch.nn.functional.conv2d(target * target, window, padding=window_size//2, groups=C) - mu2_sq
    sigma12 = torch.nn.functional.conv2d(output * target, window, padding=window_size//2, groups=C) - mu1_mu2

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    ssim = ssim_map.mean()

    return ssim

def create_window(window_size, sigma, channel):
    gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    window = torch.outer(gauss, gauss).unsqueeze(0).unsqueeze(0)
    window = window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def waveband_loss(output_tensor):
    B, C, H, W = output_tensor.shape
    padding = 2

    pad_front = output_tensor[:, 1:padding + 1, :, :].flip(1)
    pad_back = output_tensor[:, -padding - 1:-1, :, :].flip(1)
    padded_output = torch.cat([pad_front, output_tensor, pad_back], dim=1)

    # 计算相邻波段的平均值
    neighbor_avg = (padded_output[:, 0:-4, :, :] + padded_output[:, 1:-3, :, :] +
                    padded_output[:, 3:-1, :, :] + padded_output[:, 4:, :, :]) / 4.0

    # 根据公式计算损失
    valid_output = padded_output[:, 2:-2, :, :]  # 跳过填充的波段
    diff = valid_output - neighbor_avg
    relative_diff = diff / (neighbor_avg + 1e-6)  # 避免除以零

    # 对于每个波段，加1后取对数，然后平方
    log_diff = torch.log(torch.abs(relative_diff) + 1)
    squared_loss = torch.square(log_diff)
    squared_loss = squared_loss.mean(dim=[1])
    # 对每个batch的H和W维度求平均，得到每个batch的平均损失
    per_batch_loss = squared_loss.mean(dim=[1, 2])

    # 对不同batch的损失求平均，得到最终的损失值
    loss = per_batch_loss.mean(dim=0)

    return loss

class L_Dspec(nn.Module):
    def __init__(self,in_channel,out_channel,P_init):
        super(L_Dspec, self).__init__()
        self.in_channle = in_channel
        self.out_channel = out_channel
        self.P = nn.Parameter(P_init)

    def forward(self,input):
        S = input.shape
        out = torch.reshape(input,[S[0],S[1],S[2]*S[3]])
        out = torch.matmul(self.P,out)

        return torch.reshape(out,[S[0],self.out_channel,S[2],S[3]])

class Apply(nn.Module):
    def __init__(self, what, dim, *args):
        super(Apply, self).__init__()
        self.dim = dim
        self.what = what

    def forward(self, input):
        inputs = []
        for i in range(input.size(self.dim)):
            inputs.append(self.what(input.narrow(self.dim, i, 1)))
        return torch.cat(inputs, dim=self.dim)

    def __len__(self):
        return len(self._modules)

class FineNet_SelfAtt(nn.Module):

    def __init__(self):
        super(FineNet_SelfAtt, self).__init__()
        self.Conv1 = nn.Conv2d(31, 31, 3, 1, 1)
        self.Conv2 = nn.Conv2d(31, 31, 3, 1, 1)
        self.Conv3 = nn.Conv2d(31, 31, 3, 1, 1)
        self.Conv4 = nn.Conv2d(31, 31, 3, 1, 1)
        self.Conv5 = nn.Conv2d(31, 31, 3, 1, 1)
        self.Relu = nn.ReLU()
        self.Sig = nn.Sigmoid()

    def forward(self, x):
        out = self.Conv1(x)
        out = self.Conv2(self.Relu(out))
        out = self.Conv3(self.Relu(out))

        Z = self.Conv5(self.Relu(out))
        M = self.Sig(self.Conv4(self.Relu(out)))

        out = M*out + (1-M)*Z

        return out + x

class B_Sesan(nn.Module):

    def __init__(self):
        super(B_Sesan, self).__init__()
        self.deConv = nn.ConvTranspose2d(31, 31, 3, stride=1, padding=0)
        self.depthwise = nn.Conv2d(31, 31, kernel_size=3, padding=1, groups=31)
        self.LeakyRelu = nn.LeakyReLU()
        self.Sig = nn.Sigmoid()

    def forward(self, x):
        out = self.deConv(x)
        out = self.depthwise(self.LeakyRelu(out))
        out = self.LeakyRelu(out)
        return out

class B_Sesan2(nn.Module):
    def __init__(self):
        super(B_Sesan2, self).__init__()
        self.deConv = nn.ConvTranspose2d(31, 31, kernel_size=3, stride=3, padding=0)
        # self.deConv = nn.ConvTranspose2d(31, 31, kernel_size=3, stride=47, padding=0)
        self.depthwise = nn.Conv2d(31, 31, kernel_size=3, padding=1, groups=31)
        self.LeakyRelu = nn.LeakyReLU()
        self.Sig = nn.Sigmoid()

    def forward(self, x):
        out = self.deConv(x)
        out = self.depthwise(self.LeakyRelu(out))
        out = self.LeakyRelu(out)
        return out

class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # 卷积神经网络
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.MaxPool2d(kernel_size=(1, 2)),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.MaxPool2d(kernel_size=(1, 2))   # 原始的模型使用的是 平均池化
        )
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(16*40*9, 120),  # 这里把第三个卷积当作是全连接层了
            nn.Linear(120, 84),
            nn.Linear(84, 10)
        )
        self.Relu = nn.LeakyReLU()
    def forward(self, x):
        x = self.features(x) # 输出1 1 48 48  -> 1 16 40 9 特征图
        x = torch.flatten(x, 1) # 展平 （1， 16*40*9）
        logits = self.classifier(x) # 输出 1 5760
        probas = self.Relu(logits)
        probas = torch.unsqueeze(probas, dim=2) # 1 31 1

        return probas

class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.conv2(out)
        out += residual
        out = self.relu2(out)
        return out

class DeblurNet(nn.Module):
    def __init__(self, patch_size=5):
        super(DeblurNet, self).__init__()
        self.conv1 = nn.Conv2d(31, 64, kernel_size=3, padding=1)
        self.resblock1 = ResidualBlock(64)
        self.conv2 = nn.Conv2d(64, 31, kernel_size=3, padding=1)
        self.resblock2 = ResidualBlock(31)
        self.conv3 = nn.Conv2d(31, 31, kernel_size=1)
        self.Relu = nn.ReLU()
        self.LeakyRelu = nn.LeakyReLU()
    def forward(self, x):
        out = self.LeakyRelu(self.conv1(x))
        out = self.resblock1(out)
        out = self.LeakyRelu(self.conv2(out))
        out = self.resblock2(out)
        out = self.LeakyRelu(self.conv3(out))
        out = nn.functional.avg_pool2d(out, 5)
        return out


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class ResNetBlock(nn.Module):
    """Residual block with two convolutional layers"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.conv_block(x)
        x += shortcut
        x = F.relu(x)
        return x


class DeblurNet3(nn.Module):
    def __init__(self, n_channels = 31, n_classes = 31):
        super(DeblurNet3, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = DoubleConv(64, 128)
        self.down2 = DoubleConv(128, 256)
        self.down3 = ResNetBlock(256, 512)  # 最后一个下采样卷积使用残差块
        self.up1 = ResNetBlock(512, 256)  # 第一个上采样卷积使用残差块
        self.up2 = DoubleConv(256, 128)
        self.up3 = DoubleConv(128, 64)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

        # 下采样层
        self.pool = nn.MaxPool2d(2)
        # 上采样层
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)
        x2 = self.pool(x1)
        x2 = self.down1(x2)
        x3 = self.pool(x2)
        x3 = self.down2(x3)
        x4 = self.pool(x3)
        x4 = self.down3(x4)

        # Decoder path
        x = self.upsample(x4)
        x = self.up1(x)
        x = self.upsample(x)
        x = self.up2(x)
        x = self.upsample(x)
        x = self.up3(x)
        logits = self.outc(x)

        # 将输出调整到目标大小
        output = F.interpolate(logits, size=(14, 220), mode='bilinear', align_corners=True)
        return output


class DeblurNet4(nn.Module):
    def __init__(self, in_channels=31, out_channels=31):
        super(DeblurNet4, self).__init__()
        self.upsample = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = ResNetBlock(256, 512)

        self.dec4 = ResNetBlock(512, 256)
        self.dec3 = DoubleConv(256, 128)
        self.dec2 = DoubleConv(128, 64)
        self.dec1 = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)

        self.final_conv = nn.Conv2d(out_channels, out_channels, kernel_size=5, stride=5, padding=0)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        # 4倍插值
        x = self.upsample(x)

        # 编码器
        x1 = self.enc1(x)
        x2 = self.pool(x1)
        x2 = self.enc2(x2)
        x3 = self.pool(x2)
        x3 = self.enc3(x3)
        x4 = self.pool(x3)
        x4 = self.enc4(x4)

        # 解码器
        x = self.dec4(x4)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec1(x)

        # 最终卷积层
        x = self.pool(x)
        x = self.pool(x)
        x = self.final_conv(x)
        return x

class DeblurNet5(nn.Module):
    def __init__(self, in_channels=31, out_channels=31):
        super(DeblurNet5, self).__init__()
        self.upsample = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = ResNetBlock(256, 512)

        self.dec4 = ResNetBlock(512, 256)
        self.dec3 = DoubleConv(256, 128)
        self.dec2 = DoubleConv(128, 64)
        self.dec1 = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        self.final_conv_1 = nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=4, padding=0)
        self.final_conv = nn.Conv2d(out_channels, out_channels, kernel_size=5, stride=5, padding=0)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        # 4倍插值
        x = self.upsample(x)

        # 编码器
        x1 = self.enc1(x)
        x2 = self.pool(x1)
        x2 = self.enc2(x2)
        x3 = self.pool(x2)
        x3 = self.enc3(x3)
        x4 = self.pool(x3)
        x4 = self.enc4(x4)

        # 解码器
        x = self.dec4(x4)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec1(x)

        # 最终卷积层
        x = nn.functional.leaky_relu(self.final_conv_1(x))
        x = self.final_conv(x)
        return x

class DeblurNet6(nn.Module):
    def __init__(self, in_channels=31, out_channels=31):
        super(DeblurNet6, self).__init__()
        self.upsample = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = ResNetBlock(256, 512)

        self.dec4 = ResNetBlock(512, 256)
        self.dec3 = DoubleConv(256, 128)
        self.dec2 = DoubleConv(128, 64)
        self.dec1 = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        self.final_conv_1 = nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=4, padding=0)
        self.final_conv = nn.Conv2d(out_channels, out_channels, kernel_size=5, stride=5, padding=0)
        self.pool = nn.MaxPool2d(2, 2)
        self.pool2 = nn.MaxPool2d(4, 4)
        self.pool3 = nn.MaxPool2d(5, 5)


    def forward(self, x):
        # 4倍插值
        x = self.upsample(x)

        # 编码器
        x1 = self.enc1(x)
        x2 = self.pool(x1)
        x2 = self.enc2(x2)
        x3 = self.pool(x2)
        x3 = self.enc3(x3)
        x4 = self.pool(x3)
        x4 = self.enc4(x4)

        # 解码器
        x = self.dec4(x4)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec1(x)

        # 最终卷积层
        x = self.pool2(x)
        x = self.pool3(x)

        return x

class DeblurNet7(nn.Module):
    def __init__(self, in_channels=31, out_channels=31):
        super(DeblurNet7, self).__init__()
        self.upsample = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = ResNetBlock(256, 512)

        self.dec4 = ResNetBlock(512, 256)
        self.dec3 = DoubleConv(256, 128)
        self.dec2 = DoubleConv(128, 64)
        self.dec1 = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        self.final_conv_1 = nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=4, padding=0)
        self.final_conv = nn.Conv2d(out_channels, out_channels, kernel_size=5, stride=5, padding=0)
        self.pool = nn.MaxPool2d(2, 2)
        self.pool2 = nn.MaxPool2d(4, 4)
        self.pool3 = nn.MaxPool2d(5, 5)
        self.Relu = nn.ReLU()

    def forward(self, x):
        # 4倍插值
        x = self.upsample(x)

        # 编码器
        x1 = self.enc1(x)
        x2 = self.pool(x1)
        x2 = self.enc2(x2)
        x3 = self.pool(x2)
        x3 = self.enc3(x3)
        x4 = self.pool(x3)
        x4 = self.enc4(x4)

        # 解码器
        x = self.dec4(x4)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.dec1(x)

        # 最终卷积层
        x = self.pool2(x)
        x = self.pool3(x)
        x = self.Relu(x)
        return x
class MyNet(nn.Module):
    def __init__(self):
        super(MyNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(256*3*3, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 31)

    def forward(self, x):

        x = nn.functional.leaky_relu(self.conv1(x))
        x = self.pool1(x)
        x = nn.functional.leaky_relu(self.conv2(x))
        x = self.pool2(x)
        x = nn.functional.leaky_relu(self.conv3(x))
        x = self.pool3(x)
        x = nn.functional.leaky_relu(self.conv4(x))
        # x = self.pool4(x)
        x = nn.functional.leaky_relu(self.conv5(x))
        x = self.pool5(x)#([1, 256, 12, 12])
        # print("x1: ",x.size())
        # x = x.view(-1, 256*6*6)
        x = torch.flatten(x, 1)#([1, 36864])
        # print("x2: ", x.size())
        x = nn.functional.leaky_relu(self.fc1(x))
        x = nn.functional.leaky_relu(self.fc2(x))
        x = self.fc3(x) #[1, 31]
        # print("x3: ", x.size())
        x = torch.unsqueeze(x, dim=2) #1 31 1
        # print("x4: ", x.size())
        # input()
        return x;

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.conv7 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv8 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.conv9 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.conv10 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv11 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.conv12 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.conv13 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(512 * 3 * 3, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, 31)
        self.fc4 = nn.Linear(31, 1)
        self.leakyrelu = nn.LeakyReLU()

    def forward(self, x):
        x = self.pool1(self.leakyrelu(self.conv2(self.leakyrelu(self.conv1(x)))))
        x = self.pool2(self.leakyrelu(self.conv4(self.leakyrelu(self.conv3(x)))))
        x = self.pool3(self.leakyrelu(self.conv7(self.leakyrelu(self.conv6(self.leakyrelu(self.conv5(x)))))))
        x = self.pool4(self.leakyrelu(self.conv10(self.leakyrelu(self.conv9(self.leakyrelu(self.conv8(x)))))))
        x = (self.leakyrelu(self.conv13(self.leakyrelu(self.conv12(self.leakyrelu(self.conv11(x)))))))

        x = x.view(-1, 512 * 3 * 3) #torch.Size([1, 512, 3, 3]) ->[1 4608]
        # print(x.size())
        x = self.leakyrelu(self.fc1(x))
        # print("x.size()1 ", x.size())
        x = self.leakyrelu(self.fc2(x))
        x = self.leakyrelu(self.fc3(x))
        # x = self.fc4(x) #
        x = torch.unsqueeze(x, dim=2)
        # print(x.size()) # 1 31 1
        # input()
        return x

class CosineSimilarityLoss(nn.Module):
    def __init__(self):
        super(CosineSimilarityLoss, self).__init__()

    def forward(self, input, target):
        # 归一化操作，使得输入和目标在通道维度上的 L2 范数为 1
        input_norm = F.normalize(input, p=2, dim=1)
        target_norm = F.normalize(target, p=2, dim=1)

        # 计算输入和目标之间的余弦相似度
        # 这里使用 sum 而不是 dot，因为输入是多维的
        cosine_similarity = torch.sum(input_norm * target_norm, dim=1)

        # 计算所有像素位置的平均余弦相似度
        cosine_similarity_mean = cosine_similarity.mean(dim=[1, 2])

        # 损失定义为 1 减去平均余弦相似度，因此当向量更相似时（余弦相似度接近 1），损失应更低
        loss = 1 - cosine_similarity_mean

        # 返回损失的均值（如果你想要的是每个样本的损失，则不需要调用 .mean()）
        return loss.mean()



class DeformConv2d(nn.Module):
    def __init__(self, inc = 1, outc = 1, kernel_size=3, padding=1, stride=1, bias=None, modulation=False):
        """
        Args:
            modulation (bool, optional): If True, Modulated Defomable Convolution (Deformable ConvNets v2).
        """
        super(DeformConv2d, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        self.conv = nn.Conv2d(inc, outc, kernel_size=kernel_size, stride=kernel_size, bias=bias)

        self.p_conv = nn.Conv2d(inc, 2*kernel_size*kernel_size, kernel_size=3, padding=1, stride=stride)
        nn.init.constant_(self.p_conv.weight, 0)
        self.p_conv.register_backward_hook(self._set_lr)

        self.modulation = modulation
        if modulation:
            self.m_conv = nn.Conv2d(inc, kernel_size*kernel_size, kernel_size=3, padding=1, stride=stride)
            nn.init.constant_(self.m_conv.weight, 0)
            self.m_conv.register_backward_hook(self._set_lr)

    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        grad_input = (grad_input[i] * 0.1 for i in range(len(grad_input)))
        grad_output = (grad_output[i] * 0.1 for i in range(len(grad_output)))

    def forward(self, x):

        offset = self.p_conv(x)

        offset_FC = offset
        if self.modulation:
            m = torch.sigmoid(self.m_conv(x))

        dtype = offset.data.type()
        ks = self.kernel_size
        N = offset.size(1) // 2

        if self.padding:
            x = self.zero_padding(x)

        # (b, 2N, h, w)
        p = self._get_p(offset, dtype)

        # (b, h, w, 2N)
        p = p.contiguous().permute(0, 2, 3, 1)
        q_lt = p.detach().floor()
        q_rb = q_lt + 1

        q_lt = torch.cat([torch.clamp(q_lt[..., :N], 0, x.size(2)-1), torch.clamp(q_lt[..., N:], 0, x.size(3)-1)], dim=-1).long()
        q_rb = torch.cat([torch.clamp(q_rb[..., :N], 0, x.size(2)-1), torch.clamp(q_rb[..., N:], 0, x.size(3)-1)], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)

        # clip p
        p = torch.cat([torch.clamp(p[..., :N], 0, x.size(2)-1), torch.clamp(p[..., N:], 0, x.size(3)-1)], dim=-1)

        # bilinear kernel (b, h, w, N)
        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))

        # (b, c, h, w, N)
        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        # (b, c, h, w, N)
        x_offset = g_lt.unsqueeze(dim=1) * x_q_lt + \
                   g_rb.unsqueeze(dim=1) * x_q_rb + \
                   g_lb.unsqueeze(dim=1) * x_q_lb + \
                   g_rt.unsqueeze(dim=1) * x_q_rt

        # modulation
        if self.modulation:
            m = m.contiguous().permute(0, 2, 3, 1)
            m = m.unsqueeze(dim=1)
            m = torch.cat([m for _ in range(x_offset.size(1))], dim=1)
            x_offset *= m

        x_offset = self._reshape_x_offset(x_offset, ks)
        out = self.conv(x_offset)

        # print("DCN time: ", time_end-time_st)
        return out

    #返回了一个卷积核内部的坐标网格，以卷积核中心p_0为原点。如果是 3×3 卷积核的话，横纵坐标刻度应该都是 [-1, 0, 1]，这是相对卷积核中心的相对坐标
    def _get_p_n(self, N, dtype):
        p_n_x, p_n_y = torch.meshgrid(
            torch.arange(-(self.kernel_size-1)//2, (self.kernel_size-1)//2+1),
            torch.arange(-(self.kernel_size-1)//2, (self.kernel_size-1)//2+1))
        # (2N, 1)
        # print("N ", N)
        # print("p_n_x.size(): ", p_n_x.size())
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        # print("torch.flatten(p_n_x).size(): ", torch.flatten(p_n_x).size())
        # print("2*N", 2*N)
        p_n = p_n.view(1, 2*N, 1, 1).type(dtype)
        # print("p_n.size():", p_n.size())
        return p_n

    '''
    返回了所有卷积核中心p_0在 input feature map 上的绝对坐标值
    p_0的个数刚好等于 output feature map 的元素个数
    '''
    def _get_p_0(self, h, w, N, dtype):
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h*self.stride+1, self.stride),
            torch.arange(1, w*self.stride+1, self.stride))
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0 = torch.cat([p_0_x, p_0_y], 1).type(dtype)

        return p_0

    def _get_p(self, offset, dtype):
        N, h, w = offset.size(1)//2, offset.size(2), offset.size(3)

        # (1, 2N, 1, 1)
        p_n = self._get_p_n(N, dtype)
        # (1, 2N, h, w)
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + p_n + offset
        return p

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        # (b, c, h*w)
        x = x.contiguous().view(b, c, -1)

        # (b, h, w, N)
        index = q[..., :N]*padded_w + q[..., N:]  # offset_x*w + offset_y
        # (b, c, h*w*N)
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)

        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)

        return x_offset

    @staticmethod
    def _reshape_x_offset(x_offset, ks):
        b, c, h, w, N = x_offset.size()
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat([x_offset[..., s:s+ks].contiguous().view(b, c, h, w*ks) for s in range(0, N, ks)], dim=-1)
        x_offset = x_offset.contiguous().view(b, c, h*ks, w*ks)

        return x_offset

class DeformConv2d2(nn.Module):
    def __init__(self, inc = 1, outc = 1, kernel_size=3, padding=1, stride=1, bias=None, modulation=False):
        """
        Args:
            modulation (bool, optional): If True, Modulated Defomable Convolution (Deformable ConvNets v2).
        """
        super(DeformConv2d2, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        self.conv = nn.Conv2d(inc, outc, kernel_size=kernel_size, stride=kernel_size, bias=bias)
        self.conv2 = nn.Conv2d(inc, outc, kernel_size=kernel_size,padding=1, stride=stride, bias=bias)
        self.p_conv = nn.Conv2d(inc, 2*kernel_size*kernel_size, kernel_size=3, padding=1, stride=stride)
        nn.init.constant_(self.p_conv.weight, 0)
        self.p_conv.register_backward_hook(self._set_lr)

        self.modulation = modulation
        if modulation:
            self.m_conv = nn.Conv2d(inc, kernel_size*kernel_size, kernel_size=3, padding=1, stride=stride)
            nn.init.constant_(self.m_conv.weight, 0)
            self.m_conv.register_backward_hook(self._set_lr)

    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        grad_input = (grad_input[i] * 0.1 for i in range(len(grad_input)))
        grad_output = (grad_output[i] * 0.1 for i in range(len(grad_output)))

    def forward(self, x):



        offset = self.p_conv(x)
        out_res = self.conv2(x)

        offset_FC = offset
        if self.modulation:
            m = torch.sigmoid(self.m_conv(x))

        dtype = offset.data.type()
        ks = self.kernel_size
        N = offset.size(1) // 2

        if self.padding:
            out_res = self.zero_padding(out_res)

        # (b, 2N, h, w)
        p = self._get_p(offset, dtype)

        # (b, h, w, 2N)
        p = p.contiguous().permute(0, 2, 3, 1)
        q_lt = p.detach().floor()
        q_rb = q_lt + 1

        q_lt = torch.cat([torch.clamp(q_lt[..., :N], 0, out_res.size(2)-1), torch.clamp(q_lt[..., N:], 0, out_res.size(3)-1)], dim=-1).long()
        q_rb = torch.cat([torch.clamp(q_rb[..., :N], 0, out_res.size(2)-1), torch.clamp(q_rb[..., N:], 0, out_res.size(3)-1)], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)

        # clip p
        p = torch.cat([torch.clamp(p[..., :N], 0, out_res.size(2)-1), torch.clamp(p[..., N:], 0, out_res.size(3)-1)], dim=-1)

        # bilinear kernel (b, h, w, N)
        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))

        # (b, c, h, w, N)
        x_q_lt = self._get_x_q(out_res, q_lt, N)
        x_q_rb = self._get_x_q(out_res, q_rb, N)
        x_q_lb = self._get_x_q(out_res, q_lb, N)
        x_q_rt = self._get_x_q(out_res, q_rt, N)

        # (b, c, h, w, N)
        x_offset = g_lt.unsqueeze(dim=1) * x_q_lt + \
                   g_rb.unsqueeze(dim=1) * x_q_rb + \
                   g_lb.unsqueeze(dim=1) * x_q_lb + \
                   g_rt.unsqueeze(dim=1) * x_q_rt

        # modulation
        if self.modulation:
            m = m.contiguous().permute(0, 2, 3, 1)
            m = m.unsqueeze(dim=1)
            m = torch.cat([m for _ in range(x_offset.size(1))], dim=1)
            x_offset *= m

        x_offset = self._reshape_x_offset(x_offset, ks)
        out = self.conv(x_offset)

        # print("DCN time: ", time_end-time_st)
        return out

    #返回了一个卷积核内部的坐标网格，以卷积核中心p_0为原点。如果是 3×3 卷积核的话，横纵坐标刻度应该都是 [-1, 0, 1]，这是相对卷积核中心的相对坐标
    def _get_p_n(self, N, dtype):
        p_n_x, p_n_y = torch.meshgrid(
            torch.arange(-(self.kernel_size-1)//2, (self.kernel_size-1)//2+1),
            torch.arange(-(self.kernel_size-1)//2, (self.kernel_size-1)//2+1))
        # (2N, 1)
        # print("N ", N)
        # print("p_n_x.size(): ", p_n_x.size())
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        # print("torch.flatten(p_n_x).size(): ", torch.flatten(p_n_x).size())
        # print("2*N", 2*N)
        p_n = p_n.view(1, 2*N, 1, 1).type(dtype)
        # print("p_n.size():", p_n.size())
        return p_n

    '''
    返回了所有卷积核中心p_0在 input feature map 上的绝对坐标值
    p_0的个数刚好等于 output feature map 的元素个数
    '''
    def _get_p_0(self, h, w, N, dtype):
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h*self.stride+1, self.stride),
            torch.arange(1, w*self.stride+1, self.stride))
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0 = torch.cat([p_0_x, p_0_y], 1).type(dtype)

        return p_0

    def _get_p(self, offset, dtype):
        N, h, w = offset.size(1)//2, offset.size(2), offset.size(3)

        # (1, 2N, 1, 1)
        p_n = self._get_p_n(N, dtype)
        # (1, 2N, h, w)
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + p_n + offset
        return p

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        # (b, c, h*w)
        x = x.contiguous().view(b, c, -1)

        # (b, h, w, N)
        index = q[..., :N]*padded_w + q[..., N:]  # offset_x*w + offset_y
        # (b, c, h*w*N)
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)

        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)

        return x_offset

    @staticmethod
    def _reshape_x_offset(x_offset, ks):
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat([x_offset[..., s:s+ks].contiguous().view(b, c, h, w*ks) for s in range(0, N, ks)], dim=-1)
        x_offset = x_offset.contiguous().view(b, c, h*ks, w*ks)

        return x_offset

#预估色散网络
class B_Sesan(nn.Module):

    def __init__(self):
        super(B_Sesan, self).__init__()
        self.deConv = nn.ConvTranspose2d(31, 31, 3, stride=1, padding=0)
        self.depthwise = nn.Conv2d(31, 31, kernel_size=3, padding=1, groups=31)
        self.LeakyRelu = nn.LeakyReLU(inplace=False)
        self.Sig = nn.Sigmoid()

    def forward(self, x):
        out = self.deConv(x) #[1 31 3 3]

        out = self.depthwise(self.LeakyRelu(out)) #[1 31 3 3]

        out = self.LeakyRelu(out)
        return out
class Pred_d(nn.Module):
    def __init__(self):
        super(Pred_d, self).__init__()
        self.d = torch.rand(31).cuda()
        self.d.requires_grad = True
        self.__parameters = dict(d=self.d)
        self.___gpu = True
        # self.linear = nn.Linear(1, 1)

    def forward(self, x, y, zuobiao_x):
        with torch.no_grad():
            # y[0, 0, 6:37, (23 + self.d).long() + 0] = x[0, :, 0, 0]
            for i in range(3):
                for j in range(3):
                    y[0, 0, 6:37+i, (23+self.d).long()+j] = x[0, :, i, j]

        return y
    def parameters(self):
        for name, param in self.__parameters.items():
            yield param
    def cuda(self):
        if not self.___gpu:
            self.d = self.d.cuda().detach().requires_grad_(True)  # 把a传输到gpu
            self.__parameters = dict(d=self.d)  # 更新参数
            self.___gpu = True  # 更新标志，表示参数已经传输到gpu了
        # 返回self，以支持链式调用
        return self
    def cpu(self):
        if self.___gpu:
            self.d = self.d.cpu().detach().requires_grad_(True)
            self.__parameters = dict(d=self.d)
            self.___gpu = False
        return self


def Trans_Ylable_to_LRHSI(CCD0):

    LRHSI = torch.zeros([1, 31, CCD0.size()[1]//31, CCD0.size()[2]], requires_grad=True).type(torch.cuda.FloatTensor)
    for i in range(31):
        LRHSI[:, i, :, :] = CCD0[0,  30-i:CCD0.size()[1]:31, :]
    # pritn(CCD0[0,0,23])
    return LRHSI

def get_CCD_form_LRHSI(D_HSI):
    begin_x = 36
    begin_y = 23
    C = D_HSI.size()[1]
    H = D_HSI.size()[2]
    W = D_HSI.size()[3]
    CCD = torch.zeros([1, 1, H * 48, W * 48], requires_grad=True).type(torch.cuda.FloatTensor)
    for channel in range(C):
        CCD[0, 0, begin_x - channel:begin_x + H * 48 - channel:48, begin_y:begin_y + W * 48:48] = D_HSI[0, channel, :, :]
    return CCD

def get_CCD_form_deConv_LRHSI(D_HSI):
    begin_x = 36
    begin_y = 23
    C = D_HSI.size()[1]
    H = D_HSI.size()[2]
    W = D_HSI.size()[3]
    CCD = torch.zeros([1, 1, 64 * 48, 64 * 48], requires_grad=True).type(torch.cuda.FloatTensor)
    H_CCD = CCD.size()[2]
    W_CCD = CCD.size()[3]
    for channel in range(C):
        for i in range(0, 3):
            for j in range(0, 3):
                CCD[0, 0, begin_x - channel + i-1:48*64:48, begin_y+j-1:48*64:48] = D_HSI[0, channel, i:64*3:3, j:64*3:3]
    return CCD

def get_CCD_form_deConv_LRHSI2(D_HSI):
    begin_x = 36
    begin_y = 23
    C = D_HSI.size()[1]
    H = D_HSI.size()[2]
    W = D_HSI.size()[3]
    H_CCD = H //3 * 48
    W_CCD = W //3 * 48
    CCD = torch.zeros([1, 1, H_CCD, W_CCD], requires_grad=True).type(torch.cuda.FloatTensor)
    H_CCD = CCD.size()[2]
    W_CCD = CCD.size()[3]
    for channel in range(C):
        for i in range(0, 3):
            for j in range(0, 3):
                CCD[0, 0, begin_x - channel + i-1:H_CCD:48, begin_y+j-1:W_CCD:48] = D_HSI[0, channel, i:H:3, j:W:3]
    return CCD

def Trans_CCD_to_LRHSI(CCD0):
    st_x = 23
    st_y = 36
    LRHSI = torch.zeros([1, 31, CCD0.size()[2]//48, CCD0.size()[3]//48], requires_grad=True).type(torch.cuda.FloatTensor)
    for i in range(31):
        LRHSI[:, i, :, :] = CCD0[0, 0,  st_y-i:CCD0.size()[3]:48, st_x:CCD0.size()[2]:48]
    return LRHSI
