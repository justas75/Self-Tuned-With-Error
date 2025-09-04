# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 2021/5/28 9:23
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : loss.py
#   @Software   : PyCharm
#   @Description:
# ================================================
import torch
import torch.nn as nn


class ArccosLoss(nn.Module):
    def __init__(self):
        super(ArccosLoss, self).__init__()

    def forward(self, pred, label):
        assert pred.shape == label.shape

        b, c, h, w = label.shape

        pred = pred.view(b, c, -1)
        label = label.view(b, c, -1)

        mid_result = pred * label
        mid_result1 = pred * pred
        mid_result2 = label * label

        mid_result = torch.sum(mid_result, dim=1, keepdim=True)
        mid_result1 = torch.sum(mid_result1, dim=1, keepdim=True)
        mid_result2 = torch.sum(mid_result2, dim=1, keepdim=True)

        mid_result1 = torch.sqrt(mid_result1)
        mid_result2 = torch.sqrt(mid_result2)
        mid_result = mid_result / (mid_result1 * mid_result2 + 1e-6)
        result = torch.arccos(mid_result)
        mean = torch.mean(result)

        return mean


def test_arccosLoss():
    one = torch.tensor(range(2 * 3 * 4 * 4)).reshape((2, 3, 4, 4)) / 96
    two = torch.ones([2, 3, 4, 4])

    arccosLoss = ArccosLoss()

    result = arccosLoss(one, two)


if __name__ == '__main__':
    test_arccosLoss()