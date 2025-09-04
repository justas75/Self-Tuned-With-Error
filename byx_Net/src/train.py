# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 4/26/21 6:49 PM
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : main.py
#   @Software   : PyCharm
#   @Description:
# ================================================
import argparse
import itertools

import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_normal as x_init
from torch.utils.data import DataLoader
from torchnet.logger import VisdomPlotLogger, VisdomLogger
from torchvision.utils import make_grid

from skimage import metrics as skm
import HsiRecNet
# from datasets import SRDataset
from dataset3 import SRDataset
from loss import ArccosLoss
import SpeNet

now = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime(time.time()))


def xavier_init_(model):
    for name, param in model.named_parameters():
        if 'weight' in name:
            x_init(param)


def freeze_bn(model):
    for module in model.modules():
        if isinstance(module, torch.nn.modules.BatchNorm2d):
            module.eval()


def save_model(epoch, Renet, path):
    model_state_dict = {'model_state_dict': Renet.state_dict()}
    ckpt_path = os.path.join(path, 'save_model' + now)
    os.makedirs(ckpt_path, exist_ok=True)
    torch.save(model_state_dict, ckpt_path + '/dicr_{}.pkl'.format(epoch))


def load_model(model, model_dict):
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in model_dict.items():
        name = k
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict['model_state_dict'])
    model.eval()
    return model


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def adjust_learning_rate(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def compute_alpha(epoch, end_epoch, other=0.0, scale=1.0):
    if epoch < end_epoch:
        alpha = scale * (1 - epoch / end_epoch)
    else:
        alpha = other

    return alpha


class Model(object):
    def __init__(self, args, model: nn.Module, optim, extend={"last_epoch": -1}):
        self.args = args
        self.batch_size = args.batch_size
        self.test_batch_size = args.test_batch_size
        self.num_workers = args.num_workers
        self.init_lr = args.lr
        self.envname = args.envname
        self.local_rank = args.local_rank
        self.n_epochs = args.n_epochs

        self.dataset_name = args.name
        self.scale = args.scale
        self.patch_size = args.patch_size
        self.input_large = args.input_large
        self.data_path = args.data_path
        self.trainable = args.trainable
        self.device = torch.device('cuda:{}'.format(self.local_rank))
        self.model = model
        if self.args.n_GPUs > 1:
            self.model = nn.parallel.DataParallel(self.model, device_ids=list(range(self.args.n_GPUs)))
        self.model = self.model.cuda().to(self.device)

        self.optimizer = optim

        # MaeLoss = torch.nn.L1Loss()
        loss_dict = {
            "MAE": torch.nn.L1Loss(),
            # "MSE": torch.nn.MSELoss(),
            # "Smooth": torch.nn.SmoothL1Loss(),
            "Arccos": ArccosLoss()
        }

        # self.loss = loss.to(self.device)
        self.loss_dict = loss_dict
        for key in list(loss_dict):
            self.loss_dict[key] = self.loss_dict[key].to(self.device)

        self.config = {'server': args.addr, 'port': args.port}
        self.ssim_best = 0
        self.psnr_best = 0
        self.psnr_best_model = self.model.state_dict()
        self.ssim_best_model = self.model.state_dict()
        self.ckpt_path = args.ckpt_path
        self._setup_and_init()

        if self.trainable:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, self.T_max,
                                                                        eta_min=1e-5, last_epoch=extend['last_epoch'])
            # self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=100 * 40, T_mult=2,
            #                                                                       eta_min=0, last_epoch=-1)
            # self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.1, last_epoch=-1)

    def _setup_and_init(self):
        setup_seed(50)
        torch.cuda.set_device(self.local_rank)
        # visdom
        self.Loss_logger = VisdomPlotLogger('line', opts={'title': 'train_loss', 'xlabel': 'epoch', 'ylabel': 'loss'},
                                            port=self.config['port'],
                                            env=self.envname, win='train_loss',
                                            server=self.config['server'])

        self.Loss_logger1 = VisdomPlotLogger('line', opts={'title': 'train_loss1', 'xlabel': 'epoch', 'ylabel': 'loss'},
                                             port=self.config['port'],
                                             env=self.envname, win='train_loss1',
                                             server=self.config['server'])

        self.Loss_logger2 = VisdomPlotLogger('line', opts={'title': 'train_loss2', 'xlabel': 'epoch', 'ylabel': 'loss'},
                                             port=self.config['port'],
                                             env=self.envname, win='train_loss2',
                                             server=self.config['server'])

        self.Loss_logger3 = VisdomPlotLogger('line', opts={'title': 'train_loss3', 'xlabel': 'epoch', 'ylabel': 'loss'},
                                             port=self.config['port'],
                                             env=self.envname, win='train_loss3',
                                             server=self.config['server'])

        self.Losst_logger = VisdomPlotLogger('line', opts={'title': 'test_loss'}, port=self.config['port'],
                                             env=self.envname, win='test_loss', server=self.config['server'])
        self.Lossm_logger = VisdomPlotLogger('line', opts={'title': 'SSIM_t2'}, port=self.config['port'],
                                             env=self.envname, win='SSIM', server=self.config['server'])
        self.PSNR_logger = VisdomPlotLogger('line', opts={'title': 'PSNR'}, port=self.config['port'],
                                            env=self.envname, win='PSNR', server=self.config['server'])
        self.train_logger = VisdomLogger('image', opts={'title': 'reconstruction image2'},
                                         port=self.config['port'], win='rec_image',
                                         env=self.envname, server=self.config['server'])
        self.test_logger = VisdomLogger('image', opts={'title': 'Residual image2'}, port=self.config['port'],
                                        env=self.envname, win='res_image', server=self.config['server'])

        self.Lr_logger = VisdomPlotLogger('line', opts={'title': 'learning_rate'}, port=self.config['port'],
                                          env=self.envname, win='lr', server=self.config['server'])

        if self.trainable:
            train_dataset = SRDataset(self.args, True)
            self.trainset = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                       num_workers=self.num_workers, pin_memory=True, drop_last=True)
            data_len = train_dataset.__len__()
            self.T_max = (data_len // (1 * self.batch_size)) * self.n_epochs

            test_dataset = SRDataset(self.args, False)
            self.testset = DataLoader(test_dataset, batch_size=self.test_batch_size, shuffle=False,
                                      num_workers=self.num_workers, pin_memory=True, drop_last=True)
        else:
            test_dataset = SRDataset(self.args, False)
            self.testset = DataLoader(test_dataset, batch_size=self.test_batch_size, shuffle=False,
                                      num_workers=self.num_workers, pin_memory=True, drop_last=True)

    def train(self):
        b_r = 0

        for epoch in range(self.n_epochs):
            batch = 0
            loss_ = []
            loss1_ = []
            loss2_ = []
            loss3_ = []

            loss_t = []
            ssim_log = []
            HSI = None
            for lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p in self.trainset:
                batch += 1
                b_r = max(batch, b_r)
                self.model.train()
                lr_hsi_st = lr_hsi_st.cuda().float()
                # 将低分辨率光谱图像通过线性插值 得到高分辨率的
                hsi_resize = torch.nn.functional.interpolate(lr_hsi_st,
                                                             scale_factor=(self.scale, self.scale), mode='bilinear')

                hsi_resize = hsi_resize.clamp(min=0, max=1.0)

                hr_hsi_st = hr_hsi_st.cuda().float()
                hsi_resize = torch.sqrt(hsi_resize)
                hr_hsi_st = torch.sqrt(hr_hsi_st)

                hsi = hsi_resize
                hr_rgb_t = hr_rgb_t.cuda().to(self.device)

                hsi_1, hsi, refined = self.model(hsi_resize.to(self.device), hr_rgb_t)

                hsi_2 = hsi_1[-1][:, : 31, :, :]
                fout = hsi_2 + hsi
                HSI = hsi

                self.optimizer.zero_grad()
                # hsi_g_ = hr_hsi_st - hsi

                loss1 = self.loss_dict['MAE'](fout.to(self.device), hr_hsi_st.to(self.device))
                loss2 = self.loss_dict['MAE'](refined.to(self.device), hr_hsi_st.to(self.device))
                loss3 = self.loss_dict['Arccos']((refined * refined).to(self.device),
                                                 (hr_hsi_st * hr_hsi_st).to(self.device))

                loss = loss1 + loss2

                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)

                self.optimizer.step()
                self.scheduler.step()

                loss_.append(loss.item())
                loss1_.append(loss1.item())
                loss2_.append(loss2.item())
                loss3_.append(loss3.item())

                del loss1
                del loss2
                del loss3

                del loss

                print('[Epoch:{}/{}][batch:{}/{}][loss:{}][learning rate:{}]'.format(epoch, self.n_epochs, batch, b_r,
                                                                                     loss_[-1],
                                                                                     self.optimizer.state_dict()[
                                                                                         'param_groups'][0]['lr']))

            a = np.random.randint(0, 31, fout.shape[0])
            a_ = np.array(range(fout.shape[0]))
            output = fout.detach().cpu()[a_, a, :, :] * 255
            output = output[:, None, :, :]
            output = torch.cat([output, output, output], 1)
            refined_output = (refined * refined).detach().cpu()[a_, a, :, :] * 255
            refined_output = refined_output[:, None, :, :]
            refined_output = torch.cat([refined_output, refined_output, refined_output], 1)

            hsi_output = HSI.detach().cpu()[a_, a, :, :] * 255
            hsi_output = hsi_output[:, None, :, :]
            hsi_output = torch.cat([hsi_output, hsi_output, hsi_output], 1)
            output = torch.cat([output, refined_output, hsi_output], 0)
            output_ = make_grid(output, nrow=int(10)).numpy()

            if self.local_rank == 0:
                self.train_logger.log(output_)
                self.Loss_logger.log(epoch, np.mean(np.array(loss_)))
                self.Loss_logger1.log(epoch, np.mean(np.array(loss1_)))
                self.Loss_logger2.log(epoch, np.mean(np.array(loss2_)))
                self.Loss_logger3.log(epoch, np.mean(np.array(loss3_)))

            lr = self.optimizer.state_dict()['param_groups'][0]['lr']
            if self.local_rank == 0:
                self.Lr_logger.log(epoch, np.array([lr]))
            psnr_g = []
            with torch.no_grad():
                for lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p in self.testset:
                    self.model.eval()
                    # hr_hsi_st = hr_hsi_st.cuda().float()
                    hr_hsi_p = hr_hsi_p.cuda().float()
                    lr_hsi_st = lr_hsi_st.cuda().float()
                    lr_hsi_st = torch.nn.functional.interpolate(lr_hsi_st, scale_factor=(self.scale, self.scale),
                                                                mode='bilinear').clamp(min=0, max=1.0)
                    lr_hsi_st = torch.sqrt(lr_hsi_st)
                    hr_hsi_st = torch.sqrt(hr_hsi_st)

                    hr_rgb_t = hr_rgb_t.cuda().to(self.device)

                    hsi_1, HSI, refined = self.model(lr_hsi_st.to(self.device), hr_rgb_t)

                    fout = refined
                    loss = self.loss_dict['MAE'](fout, hr_hsi_st.cuda().float())
                    loss_t.append(loss.item())
                    hsi_g_ = hr_hsi_p.int().detach().cpu().numpy()
                    hsi_g_[hsi_g_ > 2 ** 16 - 1] = 2 ** 16 - 1

                    fout_ = (fout * fout * (2 ** 16)).int().detach().cpu().numpy()
                    fout_[fout_ > 2 ** 16 - 1] = 2 ** 16 - 1
                    fout_[fout_ < 0] = 0

                    for i in range(31):
                        psnr_g.append(
                            skm.peak_signal_noise_ratio(hsi_g_[0, i, :, :], fout_[0, i, :, :], data_range=2 ** 16 - 1))
                    fout_0 = np.transpose(fout_, (0, 2, 3, 1))[0, :, :, :]
                    hsi_g_0 = np.transpose(hsi_g_, (0, 2, 3, 1))[0, :, :, :]
                    ssim = skm.structural_similarity(fout_0 * 1.0 / (2 ** 16 - 1), hsi_g_0 * 1.0 / (2 ** 16 - 1),
                                                     multichannel=True)
                    ssim_log.append(ssim)
            ssim_ = np.mean(np.array(ssim_log))
            psnr_ = np.mean(np.array(psnr_g))
            if self.local_rank == 0:
                self.PSNR_logger.log(epoch, psnr_)
                self.Losst_logger.log(epoch, np.mean(np.array(loss_t)))
                self.Lossm_logger.log(epoch, ssim_)

            if self.ssim_best < ssim_:
                self.ssim_best = ssim_
                del self.ssim_best_model
                if self.args.n_GPUs > 1:
                    self.ssim_best_model = self.model.module.state_dict()
                else:
                    self.ssim_best_model = self.model.state_dict()

            if self.psnr_best < psnr_:
                self.psnr_best = psnr_
                del self.psnr_best_model
                if self.args.n_GPUs > 1:
                    self.psnr_best_model = self.model.module.state_dict()
                else:
                    self.psnr_best_model = self.model.state_dict()

            a = np.random.randint(0, 31, fout.shape[0])
            a_ = np.array(range(fout.shape[0]))
            output = (fout * fout).detach().cpu()[a_, a, :, :] * 225
            output = output[:, None, :, :]
            output = torch.cat([output, output, output], 1)
            output_ = make_grid(output, nrow=int(10)).numpy()
            if self.local_rank == 0:
                self.test_logger.log(output_)
            if epoch % 100 == 0:
                if self.args.n_GPUs > 1:
                    save_model(epoch, self.model.module, path=self.ckpt_path)
                else:
                    save_model(epoch, self.model, path=self.ckpt_path)

        p1 = os.path.join(self.ckpt_path, 'ssim_best')
        if not os.path.exists(p1):
            os.makedirs(p1, exist_ok=True)
        torch.save(self.ssim_best_model, os.path.join(p1, 'dicr_{:6f}.pkl'.format(self.ssim_best)))
        print("save best PSNR model ({:6f}) sucessfully! ".format(self.psnr_best))
        p2 = os.path.join(self.ckpt_path, 'psnr_best')
        if not os.path.exists(p2):
            os.makedirs(p2, exist_ok=True)
        torch.save(self.psnr_best_model, os.path.join(p2, 'dicr_{:6f}.pkl'.format(self.psnr_best)))
        print("save best SSIM model ({:6f}) sucessfully!".format(self.ssim_best))


def train_model(args):
    spenet = HsiRecNet.RecNet_v6()
    # spenet = SpeNet.SpeNet()
    # xavier_init_(recNet)
    # spenet.load_state_dict(torch.load(args.ckpt_file, map_location='cpu'))
    # load_model(recNet, torch.load(args.ckpt_file))

    optimizer = torch.optim.Adam(itertools.chain(spenet.parameters()), lr=args.lr, betas=(args.b1, args.b2),
                                 weight_decay=5e-5)
    # optimizer = torch.optim.SGD(itertools.chain(recNet.parameters()), lr=args.lr, momentum=0.9, weight_decay=1e-5)
    # optimizer = torch.optim.Adagrad(itertools.chain(recNet.parameters()), lr_decay=args.lr, weight_decay=0)
    model = Model(args, spenet, optimizer)
    model.train()


def main():
    parse = argparse.ArgumentParser()
    parse.add_argument('--n_epochs', type=int, default=2000, help='number of epochs of training')
    parse.add_argument('--batch_size', type=int, default=30, help='size of the batches')
    parse.add_argument('--test_batch_size', type=int, default=1, help='size of test batches')
    parse.add_argument('--lr', type=float, default=1e-3, help='learing rate of network')
    parse.add_argument('--b1', type=float, default=0.9, help='adam:decay of first order momentum of gradient')
    parse.add_argument('--b2', type=float, default=0.999, help='adam: decay of first order momentum of gradient')
    parse.add_argument('--envname', type=str, default='Bnet_s32_cavespe1',
                       help='adam: decay of first order momentum of gradient')
    parse.add_argument('--addr', type=str, default='localhost', help='http server internet address of visdom')
    parse.add_argument('--port', type=int, default=8097, help='http server port of visdom')
    parse.add_argument('--ckpt_path', type=str, default='../data/cave32_bnet', help='checkpoint path of model')
    parse.add_argument('--ckpt_file', type=str, default='/home/byx/pytorch_projects/hsi_resolution_v3/data/psnr_best/dicr_45.766063.pkl')
    parse.add_argument('--local_rank', type=int, default=0, help='GPU index')
    parse.add_argument('--num_workers', type=int, default=20, help='number of thread of dataloader')  # 10
    parse.add_argument('--trainable', type=bool, default=True, help='it is True if training model')
    # dataset options
    parse.add_argument('--name', type=str, default='cave')
    parse.add_argument('--scale', type=int, default=32)  # 32
    parse.add_argument('--patch_size', type=int, default=128)  # 128
    parse.add_argument('--input_large', type=bool, default=False)
    parse.add_argument('--data_path', type=str,
                       default='../data/cave_spenet_1.hdf5')

    parse.add_argument('--n_GPUs', type=int, default=2, help='count of GPUs') #2
    parse.add_argument('--GPU_index', type=str, default='0,1', help='GPU index') #'0,1'

    args = parse.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.GPU_index
    # args.GPU_indexes = list(range(args.n_GPUs))

    train_model(args)


if __name__ == '__main__':
    main()
