# ================================================
# -*- coding: utf-8 -*-
#   @Time       : 2021/4/29 10:46
#   @Author     : baoyixing
#   @Email      : yixingBao@outlook.com
#   @FileName   : metrics.py
#   @Software   : PyCharm
#   @Description:
# ================================================

import skimage.metrics as skm
import numpy as np


def RMSE(x, ref):
    assert x.shape == ref.shape

    if len(x.shape) == 3:
        channels = x.shape[2]
    else:
        channels = 1
        x = np.reshape(x, (x.shape[0], x.shape[1], 1))
        ref = np.reshape(ref, (ref.shape[0], ref.shape[1], 1))

    x = x.astype(np.float32)
    ref = ref.astype(np.float32)

    def _single_rmse(img1, img2):
        diff = img1 - img2
        mse = np.mean(np.square(diff))
        return np.sqrt(mse)

    rmse_sum = 0
    for band in range(channels):
        rmse_sum += _single_rmse(x[:, :, band], ref[:, :, band])

    # rmse = round(rmse_sum, 2)
    return rmse_sum


def APSNR(x, ref, data_range=2 ** 16 - 1):
    """
     Average Signal-to-Noise Ratio (PSNR)

    :param x: image, a ndarray(H * W * C)
    :param ref: reference image, a ndarray(H * W * C)
    :param data_range: The data range of the input image (distance between minimum and maximum possible values).
                        By default, this is estimated from the image data-type.
    :return: average PSNR
    """
    assert x.shape == ref.shape
    psnr_ = []
    for i in np.arange(x.shape[-1]):
        p = skm.peak_signal_noise_ratio(ref[:, :, i], x[:, :, i], data_range=data_range)
        psnr_.append(p)

    A_psnr = np.array(psnr_).mean(-1)

    return A_psnr


def ASSIM(x, ref, data_range=65535):
    """
    Average Structural Similarity Index (ASSIM)

    :param x:image, a ndarray(H * W * C)
    :param ref:reference image, a ndarray(H * W * C)
    :param data_range:The data range of the input image (distance between minimum and maximum possible values).
                        By default, this is estimated from the image data-type.

    :return: Average SSIM
    """
    assert x.shape == ref.shape
    A_ssim = skm.structural_similarity(ref * (1.0 / data_range), x * (1.0 / data_range), multichannel=True)
    return A_ssim


def SAM(x, ref):
    assert x.shape == ref.shape
    x = x.astype(np.int64)
    ref = ref.astype(np.int64)
    x_ = x.reshape((x.shape[0] * x.shape[1], x.shape[-1]))
    ref_ = ref.reshape((ref.shape[0] * x.shape[1], ref.shape[-1]))
    dot_result = x_ * ref_
    x2 = x_ * x_
    ref2 = ref_ * ref_
    dot_result = np.sum(dot_result, axis=1)
    x2 = np.sum(x2, axis=1)
    ref2 = np.sum(ref2, axis=1)
    result = dot_result / (np.sqrt(x2) * np.sqrt(ref2) + 1e-8)
    result = np.arccos(result)

    result_m = result.mean()
    anger_sum = 180 * result_m / np.pi
    return anger_sum


def ERGAS(x, ref, r):
    assert x.shape == ref.shape
    x = x.astype(np.int64)
    ref = ref.astype(np.int64)

    err2 = (x - ref) * (x - ref)
    mse = err2.mean(axis=0).mean(axis=0)
    x_mean = x.mean(axis=0).mean(axis=0)
    x2 = x_mean * x_mean

    mse = mse / (x2 + 1e-8)
    mid_result = mse.mean()
    result = 100 / r * np.sqrt(mid_result)
    return result

# def ERGAS(hr, ref, lr, r):
#     assert hr.shape == ref.shape
#
#     inner_sum = 0
#     for channel in range(hr.shape[2]):
#         band_img0 = hr[:, :, channel]
#         band_img1 = ref[:, :, channel]
#         band_img2 = lr[:, :, channel]
#
#         rmse_value = RMSE(band_img0, band_img1)
#         m = np.mean(band_img2)
#         inner_sum += np.power((rmse_value / m), 2)
#
#     mean_sum = inner_sum / hr.shape[2]
#
#     ergas = 100 / r * np.sqrt(mean_sum)
#
#     return ergas

#
# def SAM(x_true, x_pred):
#     """calculate method in PSGAN code"""
#
#     assert x_true.ndim == 3 and x_true.shape == x_pred.shape
#     dot_sum = np.sum(x_true * x_pred, axis=2)
#     norm_true = np.linalg.norm(x_true, axis=2)
#     norm_pred = np.linalg.norm(x_pred, axis=2)
#
#     res = np.arccos(dot_sum / norm_pred / norm_true)
#     is_nan = np.nonzero(np.isnan(res))
#     for (x, y) in zip(is_nan[0], is_nan[1]):
#         res[x, y] = 0
#
#     sam = np.mean(res) * 180 / np.pi
#     return sam
