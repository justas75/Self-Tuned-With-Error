# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 2021/5/2 17:06
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : test.py
#   @Software   : PyCharm
#   @Description:
# ================================================
import argparse
import os
import random
import time

import cv2
import numpy as np
import scipy.io as scio
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

import HsiRecNet
import dataset3 as datasets
# import torch.utils.data.Dataloader as Dataloader
import metrics

import torch
from thop import profile

now = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime(time.time()))

test_pics = ['balloons', 'clay', 'egyptian_statue', 'fake_and_real_beers',
             'fake_and_real_lemons', 'fake_and_real_peppers', 'fake_and_real_tomatoes', 'hairs',
             'real_and_fake_apples', 'real_and_fake_peppers', 'stuffed_toys', 'thread_spools']


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class Model(object):
    def __init__(self, args, model: nn.Module):
        self.args = args
        self.scale = args.scale
        self.patch_size = args.patch_size
        self.local_rank = args.local_rank
        self.device = torch.device('cuda:{}'.format(self.local_rank))
        self.model = model.cuda().to(self.device)
        setup_seed(50)

    def predict(self, lr_hsi, rgb):
        with torch.no_grad():
            self.model.eval()
            lr_hsi = lr_hsi.cuda().float()
            lr_hsi = torch.nn.functional.interpolate(lr_hsi, scale_factor=(self.scale, self.scale), mode='bilinear')
            lr_hsi = torch.sqrt(lr_hsi)
            rgb = rgb.cuda().to(self.device)

            _, _, refined = self.model(lr_hsi.to(self.device), rgb)

            # refined = refined.clamp(min=0.0, max=1.0)

            # convert ndarray on cpu
            fout = (refined * refined * (2 ** 16)).int().detach().cpu().numpy()
            # fout = fout.astype(np.uint16)
            # format from tensor to ndarray
            fout_ = np.transpose(fout, (0, 2, 3, 1))

        return fout_

    @staticmethod
    def _prepare(lr_hsi, rgb):
        _lr_hsi = datasets.preprocessing_hsi(lr_hsi)
        _rgb = rgb / 255

        _lr_hsi_t, _rgb_t = datasets.np2Tensor(_lr_hsi, _rgb)

        return _lr_hsi_t, _rgb_t

    def read_images(self, path):
        pass

    def test(self, pred_hsi, gt_hsi, data_range=2 ** 16 - 1):
        # 0-65535
        pred_hsi[pred_hsi > 2 ** 16 - 1] = 2 ** 16 - 1
        # pred_hsi[pred_hsi < 0] = 0

        pred_hsi = pred_hsi.astype(np.uint16)

        a_psnr = metrics.APSNR(pred_hsi, gt_hsi, data_range=data_range)
        a_ssim = metrics.ASSIM(pred_hsi, gt_hsi, data_range=data_range)
        sam = metrics.SAM(pred_hsi, gt_hsi)
        ergas = metrics.ERGAS(pred_hsi, gt_hsi, self.scale)

        return [a_psnr, a_ssim, sam, ergas]

    @staticmethod
    def store(pred_hsi, path, name, ext='.png'):
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)

        # pred_hsi[pred_hsi > 2 ** 16 - 1] = 2 ** 16 - 1
        # pred_hsi[pred_hsi < 0] = 0
        for i in range(pred_hsi.shape[-1]):
            pred_hsi_ = pred_hsi[:, :, i].astype(np.uint16)
            cv2.imwrite(os.path.join(path, name + '_{}'.format(i)) + ext, pred_hsi_)

    def num_parameters(self):
        param_count = 0
        for param in self.model.parameters():
            param_count += param.view(-1).size()[0]
        return param_count

    def compute_flops(self):
        hsi_inputs = torch.randn(1, 31, 512, 512).cuda().to(self.device)
        rgb_inputs = torch.randn(1, 3, 512, 512).cuda().to(self.device)
        flops, params = profile(self.model, inputs=(hsi_inputs, rgb_inputs,))
        print('flops: ', flops, 'params: ', params)


def test(args):
    if not os.path.exists(args.data_path):
        raise Exception('Error: %s does not exis!\n' % args.data_path)

    recnet = HsiRecNet.RecNet_v6()

    recnet.load_state_dict(torch.load(args.ckpt_path), strict=True)

    model = Model(args, recnet)

    print("The number of parameters of Model: {}".format(model.num_parameters()))
    model.compute_flops()

    test_dataset = datasets.SRDataset(args, trainable=False)
    test_set = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, pin_memory=True, drop_last=True,
                                           num_workers=1)

    total_time = 0
    count = 0
    for j in range(1):
        for i, (lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p) in tqdm(enumerate(test_set), desc="image",
                                                                            total=len(test_pics), ncols=80):
            start_time = time.time()
            # hr_rgb_t = hr_rgb_t[:, [2, 1, 0], :, :]
            pred_hsi = model.predict(lr_hsi_st, hr_rgb_t)
            end_time = time.time()

            total_time += (end_time - start_time)
            count += 1

            hr_hsi_np = hr_hsi_p.int().detach().cpu().numpy()
            hr_hsi_np = np.transpose(hr_hsi_np, (0, 2, 3, 1))

            pred_hsi[pred_hsi > 2 ** 16 - 1] = 2 ** 16 - 1

            # filename = os.path.join(args.output_path, test_pics[i] + '.mat')
            # scio.savemat(filename, {
            #     'pred_hsi': pred_hsi[0, ...],
            #     'gt_hsi': hr_hsi_np[0, ...]
            # })

    avg_time = total_time / count

    print("avg_time: %s" % avg_time)


if __name__ == '__main__':
    parse = argparse.ArgumentParser('test network...')
    parse.add_argument('--ckpt_path', type=str, default="/home/byx/pytorch_projects/hsi_resolution_v3/data/psnr_best/dicr_46.743809.pkl",
                       help='checkpoint path of model')
    parse.add_argument('--local_rank', type=int, default=4, help='GPU index')

    parse.add_argument('--name', type=str, default='cave')
    parse.add_argument('--scale', type=int, default=32)
    parse.add_argument('--patch_size', type=int, default=128)
    parse.add_argument('--input_large', type=bool, default=False)
    parse.add_argument('--data_path', type=str, default="/home/byx/pytorch_projects/hsi_resolution_v3/data/cave_spenet_1.hdf5")
    parse.add_argument('--output_path', type=str, default='../data/reconstruct_mat')

    args = parse.parse_args()

    test(args)
