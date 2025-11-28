import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from utils.config import config
from data.data_loader import PlantDiseaseDataset, get_data_loaders
from models.cnn_models import PlantDiseaseModel

class AblationStudy:
    """消融实验类"""
    
    def __init__(self):
        self.results = {}
    
    def data_augmentation_ablation(self):
        """数据增强消融实验"""
        print("🔬 数据增强消融实验")
        print("=" * 50)
        
        # 不同的数据增强策略
        augmentation_strategies = {
            'baseline': transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            'basic_aug': transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            'advanced_aug': transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop((224, 224)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        }
        
        strategy_results = {}
        
        for strategy_name, transform in augmentation_strategies.items():
            print(f"\n测试数据增强策略: {strategy_name}")
            
            # 获取数据
            train_loader, val_loader, test_loader, class_names = get_data_loaders()
            
            # 创建模型
            trainer = PlantDiseaseModel(num_classes=len(class_names))
            model = trainer.create_model('resnet50')
            
            # 训练模型（减少epoch快速测试）
            best_acc = trainer.train_model(model, train_loader, val_loader, 'resnet50', num_epochs=10)
            
            strategy_results[strategy_name] = best_acc
            print(f"  {strategy_name} 验证准确率: {best_acc:.4f}")
        
        # 绘制结果
        self._plot_ablation_results(strategy_results, '数据增强策略', 'Data Augmentation Strategies')
        
        self.results['data_augmentation'] = strategy_results
        return strategy_results
    
    def backbone_ablation(self):
        """骨干网络消融实验"""
        print("\n🔬 骨干网络消融实验")
        print("=" * 50)
        
        backbones = ['resnet18', 'resnet50', 'efficientnet', 'mobilenet']
        backbone_results = {}
        
        for backbone in backbones:
            print(f"\n测试骨干网络: {backbone}")
            
            # 获取数据
            train_loader, val_loader, test_loader, class_names = get_data_loaders()
            
            # 创建模型
            trainer = PlantDiseaseModel(num_classes=len(class_names))
            model = trainer.create_model(backbone)
            
            # 训练模型
            best_acc = trainer.train_model(model, train_loader, val_loader, backbone, num_epochs=10)
            
            backbone_results[backbone] = best_acc
            print(f"  {backbone} 验证准确率: {best_acc:.4f}")
        
        # 绘制结果
        self._plot_ablation_results(backbone_results, '骨干网络', 'Backbone Networks')
        
        self.results['backbone'] = backbone_results
        return backbone_results
    
    def optimizer_ablation(self):
        """优化器消融实验"""
        print("\n🔬 优化器消融实验")
        print("=" * 50)
        
        optimizers_config = {
            'SGD': {'optimizer': optim.SGD, 'lr': 0.01, 'momentum': 0.9},
            'Adam': {'optimizer': optim.Adam, 'lr': 0.001},
            'AdamW': {'optimizer': optim.AdamW, 'lr': 0.001}
        }
        
        optimizer_results = {}
        
        for opt_name, config in optimizers_config.items():
            print(f"\n测试优化器: {opt_name}")
            
            # 获取数据
            train_loader, val_loader, test_loader, class_names = get_data_loaders()
            
            # 创建模型
            trainer = PlantDiseaseModel(num_classes=len(class_names))
            model = trainer.create_model('resnet50')
            
            # 自定义训练函数来测试不同优化器
            best_acc = self._train_with_optimizer(model, train_loader, val_loader, config, num_epochs=8)
            
            optimizer_results[opt_name] = best_acc
            print(f"  {opt_name} 验证准确率: {best_acc:.4f}")
        
        # 绘制结果
        self._plot_ablation_results(optimizer_results, '优化器', 'Optimizers')
        
        self.results['optimizer'] = optimizer_results
        return optimizer_results
    
    def _train_with_optimizer(self, model, train_loader, val_loader, optimizer_config, num_epochs=8):
        """使用特定优化器训练模型"""
        criterion = nn.CrossEntropyLoss()
        
        # 创建优化器
        if optimizer_config['optimizer'] == optim.SGD:
            optimizer = optimizer_config['optimizer'](
                model.parameters(), 
                lr=optimizer_config['lr'], 
                momentum=optimizer_config['momentum']
            )
        else:
            optimizer = optimizer_config['optimizer'](
                model.parameters(), 
                lr=optimizer_config['lr']
            )
        
        best_acc = 0.0
        
        for epoch in range(num_epochs):
            # 训练阶段
            model.train()
            running_corrects = 0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(config.device), labels.to(config.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                _, preds = torch.max(outputs, 1)
                running_corrects += torch.sum(preds == labels.data)
            
            epoch_acc = running_corrects.double() / len(train_loader.dataset)
            
            # 验证阶段
            model.eval()
            val_corrects = 0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(config.device), labels.to(config.device)
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    val_corrects += torch.sum(preds == labels.data)
            
            val_acc = val_corrects.double() / len(val_loader.dataset)
            
            if val_acc > best_acc:
                best_acc = val_acc.cpu().numpy()
        
        return best_acc
    
    def _plot_ablation_results(self, results, title_zh, title_en):
        """绘制消融实验结果"""
        strategies = list(results.keys())
        accuracies = list(results.values())
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(strategies, accuracies, color='lightblue', alpha=0.7)
        
        plt.ylabel('Validation Accuracy')
        plt.title(f'Ablation Study: {title_en}')
        plt.ylim(0, 1)
        
        # 在柱子上显示数值
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存图片
        filename = f"{title_en.lower().replace(' ', '_')}_ablation.png"
        plt.savefig(f'{config.figure_save_dir}/{filename}', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 消融实验图表保存: {filename}")
    
    def run_all_ablation_studies(self):
        """运行所有消融实验"""
        print("🚀 开始运行所有消融实验")
        print("=" * 60)
        
        all_results = {}
        
        # 运行各个消融实验
        all_results['data_augmentation'] = self.data_augmentation_ablation()
        all_results['backbone'] = self.backbone_ablation()
        all_results['optimizer'] = self.optimizer_ablation()
        
        # 保存结果
        self._save_ablation_results(all_results)
        
        return all_results
    
    def _save_ablation_results(self, all_results):
        """保存消融实验结果"""
        # 创建汇总表格
        ablation_df = pd.DataFrame()
        
        for study_name, results in all_results.items():
            for strategy, accuracy in results.items():
                ablation_df = pd.concat([ablation_df, pd.DataFrame({
                    'Study': [study_name],
                    'Strategy': [strategy],
                    'Accuracy': [accuracy]
                })])
        
        # 保存到CSV
        ablation_df.to_csv('results/ablation_results.csv', index=False)
        
        # 创建总结报告
        summary_report = []
        for study_name, results in all_results.items():
            best_strategy = max(results, key=results.get)
            best_accuracy = results[best_strategy]
            summary_report.append({
                'Study': study_name,
                'Best Strategy': best_strategy,
                'Best Accuracy': f"{best_accuracy:.4f}"
            })
        
        summary_df = pd.DataFrame(summary_report)
        summary_df.to_csv('results/ablation_summary.csv', index=False)
        
        print("\n📊 消融实验总结:")
        print(summary_df.to_string(index=False))
        print(f"\n✅ 消融实验结果已保存到 results/ 目录")

def run_ablation_studies():
    """运行消融实验"""
    study = AblationStudy()
    return study.run_all_ablation_studies()