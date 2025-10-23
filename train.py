from torch import nn, optim
import torch
from torch.utils.data import DataLoader
import random
import os
from UNet import UNet

from torchvision.utils import save_image
from data import MyDataset
from tqdm import tqdm
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# 权重文件路径
weight_path = 'param/UNet_1.pth'

data_path = r'C:\Users\pc\Desktop\DataSet\Retinal_blood_vessels\train'  # 眼底血管
# save_path = 'train_image_1'

if __name__ == '__main__':
    data_loader = DataLoader(MyDataset(data_path), batch_size=1, shuffle=True)
    net = UNet().cuda()
    if os.path.exists(weight_path):
        print('成功加载权重！')
    else:
        print('未成功加载权重')
    # 使用 SGD 优化器，学习率设置为0.01
    base_lr = 1e-3
    optimizer = optim.Adam(net.parameters(), lr=base_lr, weight_decay=1e-8)
    # 损失函数使用 BCELoss
    loss_fun = nn.BCELoss()
    previous_loss_average = None  # 用于存储前一次的损失值
    loss_threshold = 0.0001  # 设置损失值累计下降的阈值
    accumulated_loss = None  # 用于存储当前epcho的累计的损失值
    accumulated_loss_average = None  # 用于存储当前epcho的累计的损失值的平均值
    accumulated_loss_num = 0
    max_epoch = 10
    max_iterations = max_epoch * len(data_loader)
    iterator = tqdm(range(max_epoch), ncols=70)
    iter_num = 0
    loss_reduce_times = 0
    loss_increase_times = 0
    losses = []  # 用于记录每个 epoch 的损失值

    for epoch_num in iterator:
        epoch_loss = 0
        for i, (image, GT_image) in enumerate(data_loader):
            image, GT_image = image.to(device), GT_image.to(device)
            # image = torch.mean(image, dim=1, keepdim=True)
            # GT_image = torch.mean(GT_image, dim=1, keepdim=True)
            # 前向传播
            out_image = net(image)
            # 计算训练损失
            train_loss = loss_fun(out_image, GT_image)
            epoch_loss += train_loss.item()
            # 梯度清零
            optimizer.zero_grad()
            # 反向传播
            train_loss.backward()
            # 更新优化器
            optimizer.step()

        epoch_loss /= len(data_loader)
        losses.append(epoch_loss)
        print(f'epoch -- {epoch_num} : Loss = {epoch_loss}')
        # print(f'accumulated_loss_average_sum = {accumulated_loss_average}')
        # print(f'previous_loss_average_sum = {previous_loss_average}')
        if (epoch_num + 1) % 2 == 0:
            # torch.save(net.state_dict(), 'paramlung/PMUNet/PMUNet_%d.pth' % ((epoch_num + 1) / 2))
            print(f'Transunet1_%d.pth权重文件已保存' % ((epoch_num + 1) / 2))

    # 绘制损失曲线
    plt.plot(range(max_epoch), losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('UNet3Plus-liver')

    # 创建 loss 文件夹
    if not os.path.exists('loss'):
        os.makedirs('loss')

    # 保存损失曲线图片
    plt.savefig('loss/3D/UNet3Plus_3D.png')
    plt.show()