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

import numpy as np
import torch
import torch.nn as nn
import cv2
import datasets as datasets

import torch.nn.functional as F
# import torch.utils.data.Dataloader as Dataloader
import metrics
import SpeNet
import HsiRecNet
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
            rgb = rgb.cuda().to(self.device)

            _, _, refined = self.model(lr_hsi.to(self.device), rgb)

            # convert ndarray on cpu
            fout = (refined * refined * (2 ** 16 - 1)).int().detach().cpu().numpy()
            # fout = fout.astype(np.uint16)
            # format from tensor to ndarray
            fout_ = np.transpose(fout, (0, 2, 3, 1))

        return fout_

    @staticmethod
    def _prepare(lr_hsi, rgb):
        _lr_hsi = datasets.preprocessing_hsi(lr_hsi)
        _rgb = rgb / 255.0

        _lr_hsi_t, _rgb_t = datasets.np2Tensor(_lr_hsi, _rgb)

        return _lr_hsi_t, _rgb_t

    def read_images(self, path):
        pass

    def test(self, pred_hsi, gt_hsi, data_range=65535):
        # 0-65535
        # pred_hsi[pred_hsi > 2 ** 16 - 1] = 2 ** 16 - 1
        # pred_hsi[pred_hsi < 0] = 0

        # pred_hsi = pred_hsi.astype(np.uint16)

        a_psnr = metrics.APSNR(pred_hsi, gt_hsi, data_range=data_range)
        a_ssim = metrics.ASSIM(pred_hsi, gt_hsi, data_range=data_range)
        sam = metrics.SAM(pred_hsi, gt_hsi)
        ergas = metrics.ERGAS(pred_hsi, gt_hsi, self.scale)

        return [a_psnr, a_ssim, sam, ergas]

    @staticmethod
    def store(pred_hsi, path, name, ext='.png'):
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)

        pred_hsi[pred_hsi > 2 ** 16 - 1] = 2 ** 16 - 1
        pred_hsi[pred_hsi < 0] = 0
        for i in range(pred_hsi.shape[-1]):
            pred_hsi_ = pred_hsi[:, :, i].astype(np.uint16)
            cv2.imwrite(os.path.join(path, name + '_{}'.format(i)) + ext, pred_hsi_)

    def num_parameters(self):
        param_count = 0
        for param in self.model.parameters():
            param_count += param.view(-1).size()[0]
        return param_count


def test(args):
    if not os.path.exists(args.data_path):
        raise Exception('Error: %s does not exis!\n' % args.data_path)

    # spenet = SpeNet.SpeNet()
    spenet = HsiRecNet.RecNet_v6()
    checkpoint = torch.load(args.ckpt_path, map_location='cpu')
    # spenet.load_state_dict(checkpoint['model_state_dict'])
    spenet.load_state_dict(torch.load(args.ckpt_path), strict=True)


    model = Model(args, spenet)

    print("The number of parameters of Model: {}".format(model.num_parameters()))

    test_dataset = datasets.SRDataset(args, trainable=False)
    test_set = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, pin_memory=True, drop_last=True,
                                           num_workers=1)

    psnr = []
    ssim = []
    sam = []
    ergas = []
    total_time = 0
    count = 0
    for j in range(1):
        for i, (lr_hsi_st, hr_hsi_st, hr_rgb_t, lr_hsi_p, hr_hsi_p) in enumerate(test_set):
            start_time = time.time()
            pred_hsi = model.predict(lr_hsi_st, hr_rgb_t)
            end_time = time.time()

            total_time += (end_time - start_time)
            count += 1

            hr_hsi_np = hr_hsi_p.detach().numpy()
            hr_hsi_np = np.transpose(hr_hsi_np, (0, 2, 3, 1))
            hr_hsi_np = hr_hsi_np.astype(np.uint16)
            # lr_hsi_np = lr_hsi_p.detach().numpy()
            # lr_hsi_np = np.transpose(lr_hsi_np, (0, 2, 3, 1))
            test_result = model.test(pred_hsi[0, ...], hr_hsi_np[0, ...], data_range=2 ** 16 - 1)
            psnr.append(test_result[0])
            ssim.append(test_result[1])
            sam.append(test_result[2])
            ergas.append(test_result[3])
            # 保存实验结果
            # out_path = os.path.join(args.output_path, test_pics[i])
            # GT_path = os.path.join(args.GT_path, test_pics[i])
            # model.store(pred_hsi[0, ...], path=out_path, name=test_pics[i])
            # model.store(hr_hsi_np[0, ...], path=GT_path, name=test_pics[i])
    APSNR = np.array(psnr).mean(-1)
    ASSIM = np.array(ssim).mean(-1)
    SAM = np.array(sam).mean(-1)
    ERGAS = np.array(ergas).mean(-1)
    avg_time = total_time / count

    print("APSNR: {:6f}, ASSIM: {:6f}, SAM: {:6f}, ERGAS: {:6f}".format(APSNR, ASSIM, SAM, ERGAS))
    print("avg_time: %s" % avg_time)


if __name__ == '__main__':
    parse = argparse.ArgumentParser('test network...')
    parse.add_argument('--ckpt_path', type=str, default= "/home/byx/pytorch_projects/hsi_resolution_v3/data/psnr_best/dicr_46.550240.pkl",
                       help='checkpoint path of model')
    parse.add_argument('--local_rank', type=int, default=1, help='GPU index')

    parse.add_argument('--name', type=str, default='cave')
    parse.add_argument('--scale', type=int, default=32)
    parse.add_argument('--patch_size', type=int, default=128)
    parse.add_argument('--input_large', type=bool, default=False)
    parse.add_argument('--data_path', type=str, default="/home/byx/pytorch_projects/hsi_resolution_v3/data/cave_spenet_1.hdf5")
    parse.add_argument('--output_path', type=str, default='../data/real_spectral_data/reconstuct_cave_X32_bnet')
    parse.add_argument('--GT_path', type=str, default='../data/real_spectral_data/cave')
    args = parse.parse_args()

    test(args)

    print("ok")