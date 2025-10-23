import os.path
from torch.utils.data import Dataset
from torchvision import transforms
from utils import *
transform = transforms.Compose([
    transforms.ToTensor()
])
class MyDataset(Dataset):
    def __init__(self, path):
        self.path = path
        self.name = os.listdir(os.path.join(path, 'output'))

    def __len__(self):
        return len(self.name)
    def __getitem__(self, index):
        GT_name = self.name[index]
        GT_path = os.path.join(self.path, 'output', GT_name)
        image_path = os.path.join(self.path, "input", GT_name)
        GT_image = keep_image_size_open(GT_path)
        image = keep_image_size_open(image_path)
        return transform(image), transform(GT_image)
