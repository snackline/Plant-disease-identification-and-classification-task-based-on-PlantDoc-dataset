import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import torch.nn.functional as F
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd

print("🌱 植物病害分类 - 完整深度学习版本")
print(f"使用设备: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
print("=" * 60)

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
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

class PlantDiseaseModel:
    def __init__(self, num_classes=27, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.num_classes = num_classes
        self.models = {}
        self.history = {}
        
    def create_model(self, model_name='resnet50'):
        """创建模型"""
        if model_name == 'resnet50':
            model = models.resnet50(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        elif model_name == 'efficientnet':
            model = models.efficientnet_b0(pretrained=True)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
        elif model_name == 'mobilenet':
            model = models.mobilenet_v2(pretrained=True)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
        else:
            raise ValueError(f"不支持的模型: {model_name}")
        
        return model.to(self.device)
    
    def train_model(self, model, train_loader, val_loader, model_name, num_epochs=20):
        """训练模型"""
        print(f"\n训练 {model_name}...")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
        
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        
        best_acc = 0.0
        
        for epoch in range(num_epochs):
            # 训练阶段
            model.train()
            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                running_corrects += torch.sum(preds == labels.data)
            
            epoch_loss = running_loss / len(train_loader.dataset)
            epoch_acc = running_corrects.double() / len(train_loader.dataset)
            
            # 验证阶段
            val_loss, val_acc = self.validate_model(model, val_loader, criterion)
            
            train_losses.append(epoch_loss)
            train_accs.append(epoch_acc.cpu().numpy())
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            
            print(f'  Loss: {epoch_loss:.4f} / {val_loss:.4f} | Acc: {epoch_acc:.4f} / {val_acc:.4f}')
            
            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), f'best_{model_name}.pth')
            
            scheduler.step()
        
        self.history[model_name] = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'train_acc': train_accs,
            'val_acc': val_accs
        }
        
        return best_acc
    
    def validate_model(self, model, val_loader, criterion):
        """验证模型"""
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
        
        loss = running_loss / len(val_loader.dataset)
        acc = running_corrects.double() / len(val_loader.dataset)
        
        return loss, acc.cpu().numpy()
    
    def evaluate_model(self, model, test_loader, class_names):
        """评估模型"""
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(self.device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        # 计算指标
        accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
        cm = confusion_matrix(all_labels, all_preds)
        
        print(f"测试准确率: {accuracy:.4f}")
        print("\n分类报告:")
        print(classification_report(all_labels, all_preds, target_names=class_names))
        
        # 绘制混淆矩阵
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return accuracy, all_preds, all_labels
    
    def plot_training_history(self):
        """绘制训练历史"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        for model_name, history in self.history.items():
            epochs = range(1, len(history['train_loss']) + 1)
            
            ax1.plot(epochs, history['train_loss'], label=f'{model_name} Train')
            ax1.plot(epochs, history['val_loss'], label=f'{model_name} Val', linestyle='--')
            ax1.set_title('Training and Validation Loss')
            ax1.set_xlabel('Epochs')
            ax1.set_ylabel('Loss')
            ax1.legend()
            
            ax2.plot(epochs, history['train_acc'], label=f'{model_name} Train')
            ax2.plot(epochs, history['val_acc'], label=f'{model_name} Val', linestyle='--')
            ax2.set_title('Training and Validation Accuracy')
            ax2.set_xlabel('Epochs')
            ax2.set_ylabel('Accuracy')
            ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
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
    print("1. 加载数据集...")
    train_dataset = PlantDiseaseDataset("TRAIN", transform=train_transform)
    val_dataset = PlantDiseaseDataset("TRAIN", transform=val_transform)  # 实际应该分割
    test_dataset = PlantDiseaseDataset("TEST", transform=val_transform)
    
    # 简单分割训练集和验证集
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
    
    class_names = list(train_dataset.dataset.class_to_idx.keys())
    
    print(f"训练样本: {len(train_dataset)}")
    print(f"验证样本: {len(val_dataset)}")
    print(f"测试样本: {len(test_dataset)}")
    print(f"类别数量: {len(class_names)}")
    
    # 创建模型训练器
    trainer = PlantDiseaseModel(num_classes=len(class_names))
    
    # 测试不同模型
    models_to_test = ['resnet50', 'efficientnet', 'mobilenet']
    results = {}
    
    for model_name in models_to_test:
        print(f"\n2. 创建和训练 {model_name}...")
        model = trainer.create_model(model_name)
        best_acc = trainer.train_model(model, train_loader, val_loader, model_name, num_epochs=15)
        results[model_name] = best_acc
        
        print(f"  {model_name} 最佳验证准确率: {best_acc:.4f}")
    
    # 评估最佳模型
    print(f"\n3. 评估最佳模型...")
    best_model_name = max(results, key=results.get)
    print(f"选择最佳模型: {best_model_name} (准确率: {results[best_model_name]:.4f})")
    
    best_model = trainer.create_model(best_model_name)
    best_model.load_state_dict(torch.load(f'best_{best_model_name}.pth'))
    
    test_accuracy, preds, labels = trainer.evaluate_model(best_model, test_loader, class_names)
    
    # 绘制训练历史
    print(f"\n4. 绘制训练曲线...")
    trainer.plot_training_history()
    
    # 保存结果
    print(f"\n5. 保存结果...")
    result_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Validation_Accuracy': [f"{acc:.4f}" for acc in results.values()],
        'Test_Accuracy': [f"{test_accuracy:.4f}" if model == best_model_name else '-' for model in results.keys()]
    })
    
    result_df.to_csv('model_results.csv', index=False)
    print(result_df)
    
    print(f"\n🎉 项目完成!")
    print(f"最佳模型: {best_model_name}")
    print(f"测试准确率: {test_accuracy:.4f}")
    print(f"结果已保存到: model_results.csv")

if __name__ == "__main__":
    main()