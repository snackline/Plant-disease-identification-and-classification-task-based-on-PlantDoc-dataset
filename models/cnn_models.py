import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from tqdm import tqdm
import numpy as np
from utils.config import config

class PlantDiseaseModel:
    def __init__(self, num_classes=27, device=None):
        self.device = device or config.device
        self.num_classes = num_classes
        self.models = {}
        self.history = {}
        
    def create_model(self, model_name='resnet50'):
        """创建模型"""
        if model_name == 'resnet50':
            model = models.resnet50(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        elif model_name == 'resnet18':  # 添加resnet18支持
            model = models.resnet18(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        elif model_name == 'resnet34':  # 添加resnet34支持
            model = models.resnet34(pretrained=True)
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
        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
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
                torch.save(model.state_dict(), f'{config.model_save_dir}/best_{model_name}.pth')
            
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

def train_cnn_models():
    """训练所有CNN模型"""
    from data.data_loader import get_data_loaders
    from utils.visualization import plot_training_history, evaluate_model
    
    print("🌱 植物病害分类 - CNN模型训练")
    print(f"使用设备: {config.device}")
    print("=" * 60)
    
    # 获取数据
    train_loader, val_loader, test_loader, class_names = get_data_loaders()
    
    # 创建模型训练器
    trainer = PlantDiseaseModel(num_classes=len(class_names))
    
    # 测试不同模型
    models_to_test = ['resnet50', 'efficientnet', 'mobilenet']
    results = {}
    
    for model_name in models_to_test:
        print(f"\n创建和训练 {model_name}...")
        model = trainer.create_model(model_name)
        best_acc = trainer.train_model(model, train_loader, val_loader, model_name, config.num_epochs)
        results[model_name] = best_acc
        print(f"  {model_name} 最佳验证准确率: {best_acc:.4f}")
    
    # 评估最佳模型
    print(f"\n评估最佳模型...")
    best_model_name = max(results, key=results.get)
    print(f"选择最佳模型: {best_model_name} (准确率: {results[best_model_name]:.4f})")
    
    best_model = trainer.create_model(best_model_name)
    best_model.load_state_dict(torch.load(f'{config.model_save_dir}/best_{best_model_name}.pth'))
    
    test_accuracy = evaluate_model(best_model, test_loader, class_names)
    
    # 绘制训练历史
    print(f"\n绘制训练曲线...")
    plot_training_history(trainer.history)
    
    return {
        'results': results,
        'best_model': best_model_name,
        'test_accuracy': test_accuracy,
        'history': trainer.history
    }