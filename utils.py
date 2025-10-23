from PIL import Image
def keep_image_size_open(path, size=(256, 256)):
    img = Image.open(path)  # 打开指定路径下的图像文件
    temp = max(img.size)  # 取图像宽高中的较大值作为临时变量temp
    mask = Image.new('RGB', (temp, temp), (0, 0, 0))  # 创建一个RGB模式的黑色背景图像，尺寸为(temp, temp)
    # mask = Image.new('L', (temp, temp), 0)  # 创建一个RGB模式的黑色背景图像，尺寸为(temp, temp)
    mask.paste(img, (0, 0))  # 将打开的图像img粘贴到背景图像mask的左上角(0, 0)位置
    mask = mask.resize(size)  # 调整背景图像mask的大小为指定的size尺寸
    return mask  # 返回处理后的图像mask

def keep_image_size_open2(path, size=(128, 128)):
    img = Image.open(path)  # 打开指定路径下的图像文件
    temp = max(img.size)  # 取图像宽高中的较大值作为临时变量temp
    mask = Image.new('RGB', (temp, temp), (0, 0, 0))  # 创建一个RGB模式的黑色背景图像，尺寸为(temp, temp)
    # mask = Image.new('L', (temp, temp), 0)  # 创建一个RGB模式的黑色背景图像，尺寸为(temp, temp)
    mask.paste(img, (0, 0))  # 将打开的图像img粘贴到背景图像mask的左上角(0, 0)位置
    mask = mask.resize(size)  # 调整背景图像mask的大小为指定的size尺寸
    return mask  # 返回处理后的图像mask

def keep_image_size_open3(path, size=(256, 256)):
    img = Image.open(path)  # 打开指定路径下的图像文件
    temp = max(img.size)  # 取图像宽高中的较大值作为临时变量temp
    # mask = Image.new('RGB', (temp, temp), (0, 0, 0))  # 创建一个RGB模式的黑色背景图像，尺寸为(temp, temp)
    mask = Image.new('L', (temp, temp), 0)  # 创建一个RGB模式的黑色背景图像，尺寸为(temp, temp)
    mask.paste(img, (0, 0))  # 将打开的图像img粘贴到背景图像mask的左上角(0, 0)位置
    mask = mask.resize(size)  # 调整背景图像mask的大小为指定的size尺寸
    return mask  # 返回处理后的图像mask
