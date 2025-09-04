import torch
import torch.nn.functional as F


def waveband_loss(output_tensor):
    B, C, H, W = output_tensor.shape
    padding = 2
    pad_front = output_tensor[:, 1:padding + 1, :, :].flip(1)
    pad_back = output_tensor[:, -padding - 1:-1, :, :].flip(1)

    # 将原始张量和填充部分拼接起来
    padded_output = torch.cat([pad_front, output_tensor, pad_back], dim=1)
    # 在通道维度上进行镜像填充
    # padded_output = F.pad(output_tensor, (0, 0, 0, 0, 2, 2),  "reflect")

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


# 假设 output_tensor 是网络的输出
B, C, H, W = 2, 10, 5, 5  # Batch size, Channels, Height, Width
output_tensor = torch.randn(B, C, H, W, requires_grad=True)

# 计算损失
loss = waveband_loss(output_tensor)
print(loss)

# 损失后向传播
loss.backward()