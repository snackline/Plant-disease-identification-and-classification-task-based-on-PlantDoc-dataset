import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from utils.config import config

class PlantDiseaseDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        
        print(f"加载数据从: {data_dir}")
        
        # 收集所有样本
        for class_name in os.listdir(data_dir):
            class_dir = os.path.join(data_dir, class_name)
            if os.path.isdir(class_dir):
                clean_name = class_name.strip()
                if clean_name not in self.class_to_idx:
                    self.class_to_idx[clean_name] = len(self.class_to_idx)
                
                class_idx = self.class_to_idx[clean_name]
                image_count = 0
                
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_dir, img_name)
                        self.samples.append((img_path, class_idx))
                        image_count += 1
                
                print(f"  {clean_name}: {image_count} 张图片")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
    
        try:
            # 尝试打开和转换图像
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            return image, label
            
        except Exception as e:
            print(f"⚠️ 跳过损坏的图像文件: {img_path}, 错误: {e}")
            # 返回一个占位符图像
            if self.transform:
                # 创建一个黑色图像作为占位符
                placeholder = Image.new('RGB', (224, 224), color='black')
                return self.transform(placeholder), label
            else:
                # 如果没有变换，返回张量
                return torch.zeros(3, 224, 224), label

def get_data_loaders():
    """获取数据加载器"""
    # 数据变换
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # 加载数据
    train_dataset = PlantDiseaseDataset(config.train_dir, transform=train_transform)
    test_dataset = PlantDiseaseDataset(config.test_dir, transform=val_transform)
    
    # 分割训练集和验证集
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=2)
    
    class_names = list(train_dataset.dataset.class_to_idx.keys())
    
    print(f"训练样本: {len(train_dataset)}")
    print(f"验证样本: {len(val_dataset)}")
    print(f"测试样本: {len(test_dataset)}")
    print(f"类别数量: {len(class_names)}")
    
    return train_loader, val_loader, test_loader, class_names