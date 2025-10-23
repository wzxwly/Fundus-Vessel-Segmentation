import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import pandas as pd
from data import MyDataset
from UNet import UNet
import os
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 检测GPU是否可用
weight_path = 'param/UNet_22.pth'  # 权重保存路径
data_path = r'images'  # 测试集数据路径
save_path = 'test_image'  # 测试结果图像保存路径

os.makedirs(save_path, exist_ok=True)
def dice_coefficient(prediction, target):
    smooth = 1.0
    prediction = prediction.contiguous()
    target = target.contiguous()
    intersection = (prediction * target).sum(dim=2).sum(dim=2)  # 计算预测结果与目标的交集
    dice = (2. * intersection + smooth) / (
                prediction.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)  # 计算Dice系数
    return dice.mean()


if __name__ == '__main__':
    test_data_loader = DataLoader(MyDataset(data_path), batch_size=1, shuffle=False)
    net = UNet().to(device)
    net.load_state_dict(torch.load(weight_path))
    net.eval()

    total_loss = 0.0
    total_dice = 0.0
    num_batches = len(test_data_loader)

    dice_scores = []

    with torch.no_grad():
        for i, (image, GT_image) in enumerate(test_data_loader):
            image, GT_image = image.to(device), GT_image.to(device)
            out_image = net(image)
            test_loss = nn.BCELoss()(out_image, GT_image)
            test_dice = dice_coefficient(out_image, GT_image)
            total_loss += test_loss.item()
            total_dice += test_dice.item()

            dice_scores.append(test_dice.item())
            print(
                f'Batch [{i + 1}/{num_batches}], Test Loss: {test_loss.item():.6f}, Dice Coefficient: {test_dice.item():.6f}')

            _image = image[0]
            _GT_image = GT_image[0]
            _out_image = out_image[0]
            # img = torch.stack([_image, _GT_image, _out_image], dim=0)  # 将输入图像、真实标签、预测图像堆叠在一起
            save_image(_out_image, f'{save_path}/{i}.png')

    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches

    print(f'Average Test Loss: {avg_loss:.4f}')
    print(f'Average Dice Coefficient: {avg_dice:.4f}')

