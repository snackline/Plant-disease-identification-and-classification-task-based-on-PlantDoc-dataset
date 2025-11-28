import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import sys
from tqdm import tqdm
from torchvision import transforms
# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from utils.config import config
from data.data_loader import get_data_loaders
from models.cnn_models import PlantDiseaseModel

class HyperparameterAnalyzer:
    """超参数敏感性分析类"""
    
    def __init__(self):
        self.results = {}
    
    def learning_rate_sensitivity(self):
        """学习率敏感性分析"""
        print("📊 学习率敏感性分析")
        print("=" * 50)
        
        # 测试不同的学习率
        learning_rates = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3]
        lr_results = {}
        
        for lr in learning_rates:
            print(f"\n测试学习率: {lr:.0e}")
            
            # 获取数据
            train_loader, val_loader, test_loader, class_names = get_data_loaders()
            
            # 创建模型
            trainer = PlantDiseaseModel(num_classes=len(class_names))
            model = trainer.create_model('resnet50')
            
            # 使用自定义训练函数测试不同学习率
            best_acc = self._train_with_learning_rate(model, train_loader, val_loader, lr, num_epochs=8)
            
            lr_results[f"{lr:.0e}"] = best_acc
            print(f"  学习率 {lr:.0e} 验证准确率: {best_acc:.4f}")
        
        # 绘制学习率敏感性曲线
        self._plot_learning_rate_sensitivity(lr_results)
        
        self.results['learning_rate'] = lr_results
        return lr_results
    
    def batch_size_sensitivity(self):
        """批次大小敏感性分析"""
        print("\n📊 批次大小敏感性分析")
        print("=" * 50)
        
        batch_sizes = [8, 16, 32, 64]
        bs_results = {}
        
        for batch_size in batch_sizes:
            print(f"\n测试批次大小: {batch_size}")
            
            # 获取数据（使用不同的批次大小）
            train_loader, val_loader, test_loader, class_names = self._get_data_loaders_with_batch_size(batch_size)
            
            # 创建模型
            trainer = PlantDiseaseModel(num_classes=len(class_names))
            model = trainer.create_model('resnet50')
            
            # 训练模型
            best_acc = self._train_with_batch_size(model, train_loader, val_loader, num_epochs=6)
            
            bs_results[f"bs_{batch_size}"] = best_acc
            print(f"  批次大小 {batch_size} 验证准确率: {best_acc:.4f}")
        
        # 绘制批次大小敏感性曲线
        self._plot_batch_size_sensitivity(bs_results)
        
        self.results['batch_size'] = bs_results
        return bs_results
    
    def optimizer_comparison(self):
        """优化器对比分析"""
        print("\n📊 优化器对比分析")
        print("=" * 50)
        
        optimizers_config = {
            'SGD_lr0.01': {'optimizer': optim.SGD, 'lr': 0.01, 'momentum': 0.9},
            'SGD_lr0.001': {'optimizer': optim.SGD, 'lr': 0.001, 'momentum': 0.9},
            'Adam_lr0.001': {'optimizer': optim.Adam, 'lr': 0.001},
            'Adam_lr0.0001': {'optimizer': optim.Adam, 'lr': 0.0001},
            'AdamW_lr0.001': {'optimizer': optim.AdamW, 'lr': 0.001},
        }
        
        optimizer_results = {}
        
        for opt_name, config in optimizers_config.items():
            print(f"\n测试优化器: {opt_name}")
            
            # 获取数据
            train_loader, val_loader, test_loader, class_names = get_data_loaders()
            
            # 创建模型
            trainer = PlantDiseaseModel(num_classes=len(class_names))
            model = trainer.create_model('resnet50')
            
            # 训练模型
            best_acc = self._train_with_optimizer(model, train_loader, val_loader, config, num_epochs=6)
            
            optimizer_results[opt_name] = best_acc
            print(f"  {opt_name} 验证准确率: {best_acc:.4f}")
        
        # 绘制优化器对比
        self._plot_optimizer_comparison(optimizer_results)
        
        self.results['optimizer'] = optimizer_results
        return optimizer_results
    
    def _train_with_learning_rate(self, model, train_loader, val_loader, lr, num_epochs=8):
        """使用特定学习率训练模型"""
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
        best_acc = 0.0  # 确保是Python浮点数
        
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
            val_acc_float = val_acc.cpu().numpy()  # 转换为numpy浮点数
            
            if val_acc_float > best_acc:
                best_acc = val_acc_float
        
        return best_acc
    
    def _get_data_loaders_with_batch_size(self, batch_size):
        """获取指定批次大小的数据加载器（修复多进程问题）"""
        from data.data_loader import PlantDiseaseDataset
        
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
        
        # 关键修复：设置 num_workers=0 禁用多进程
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        class_names = list(train_dataset.dataset.class_to_idx.keys())
        
        return train_loader, val_loader, test_loader, class_names
    
    
    def _train_with_batch_size(self, model, train_loader, val_loader, num_epochs=6):
        """使用特定批次大小训练模型"""
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        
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
            val_acc_float = val_acc.cpu().numpy()  # 转换为numpy浮点数
            
            if val_acc_float > best_acc:
                best_acc = val_acc_float
        
        return best_acc
    
    def _train_with_optimizer(self, model, train_loader, val_loader, optimizer_config, num_epochs=6):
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
            val_acc_float = val_acc.cpu().numpy()  # 转换为numpy浮点数
            
            if val_acc_float > best_acc:
                best_acc = val_acc_float
        
        return best_acc
    
    def _plot_learning_rate_sensitivity(self, lr_results):
        """绘制学习率敏感性曲线"""
        lr_values = [float(lr) for lr in lr_results.keys()]
        accuracies = list(lr_results.values())
        
        plt.figure(figsize=(10, 6))
        plt.semilogx(lr_values, accuracies, 'o-', linewidth=2, markersize=8)
        plt.xlabel('Learning Rate')
        plt.ylabel('Validation Accuracy')
        plt.title('Learning Rate Sensitivity Analysis')
        plt.grid(True, alpha=0.3)
        
        # 标记最佳学习率
        best_lr = max(lr_results, key=lr_results.get)
        best_acc = lr_results[best_lr]
        best_idx = list(lr_results.keys()).index(best_lr)
        plt.annotate(f'Best: {best_lr}\nAcc: {best_acc:.3f}', 
                    xy=(lr_values[best_idx], accuracies[best_idx]),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/learning_rate_sensitivity.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 学习率敏感性分析图表已保存")
    
    def _plot_batch_size_sensitivity(self, bs_results):
        """绘制批次大小敏感性曲线"""
        batch_sizes = [int(bs.split('_')[1]) for bs in bs_results.keys()]
        accuracies = list(bs_results.values())
        
        plt.figure(figsize=(10, 6))
        plt.plot(batch_sizes, accuracies, 's-', linewidth=2, markersize=8)
        plt.xlabel('Batch Size')
        plt.ylabel('Validation Accuracy')
        plt.title('Batch Size Sensitivity Analysis')
        plt.grid(True, alpha=0.3)
        plt.xscale('log')
        
        # 标记最佳批次大小
        best_bs = max(bs_results, key=bs_results.get)
        best_acc = bs_results[best_bs]
        best_idx = list(bs_results.keys()).index(best_bs)
        plt.annotate(f'Best: {batch_sizes[best_idx]}\nAcc: {best_acc:.3f}', 
                    xy=(batch_sizes[best_idx], accuracies[best_idx]),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))
        
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/batch_size_sensitivity.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 批次大小敏感性分析图表已保存")
    
    def _plot_optimizer_comparison(self, optimizer_results):
        """绘制优化器对比图"""
        optimizers = list(optimizer_results.keys())
        accuracies = list(optimizer_results.values())
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(optimizers, accuracies, color=['skyblue', 'lightblue', 'lightcoral', 'lightpink', 'lightgreen'], alpha=0.7)
        
        plt.xlabel('Optimizer Configuration')
        plt.ylabel('Validation Accuracy')
        plt.title('Optimizer Comparison Analysis')
        plt.ylim(0, 1)
        
        # 在柱子上显示数值
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/optimizer_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 优化器对比分析图表已保存")
    
    def run_all_hyperparameter_analyses(self):
        """运行所有超参数分析"""
        print("🚀 开始运行超参数敏感性分析")
        print("=" * 60)
        
        all_results = {}
        
        # 运行各个超参数分析
        all_results['learning_rate'] = self.learning_rate_sensitivity()
        all_results['batch_size'] = self.batch_size_sensitivity()
        all_results['optimizer'] = self.optimizer_comparison()
        
        # 保存结果
        self._save_hyperparameter_results(all_results)
        
        return all_results
    
    def _save_hyperparameter_results(self, all_results):
        """保存超参数分析结果"""
        # 创建汇总表格
        hyperparam_df = pd.DataFrame()
        
        for analysis_name, results in all_results.items():
            for param, accuracy in results.items():
                hyperparam_df = pd.concat([hyperparam_df, pd.DataFrame({
                    'Analysis': [analysis_name],
                    'Parameter': [param],
                    'Accuracy': [accuracy]
                })])
        
        # 保存到CSV
        hyperparam_df.to_csv('results/hyperparameter_analysis.csv', index=False)
        
        # 创建总结报告
        summary_report = []
        for analysis_name, results in all_results.items():
            best_param = max(results, key=results.get)
            best_accuracy = results[best_param]
            summary_report.append({
                'Analysis': analysis_name,
                'Best Parameter': best_param,
                'Best Accuracy': f"{best_accuracy:.4f}"
            })
        
        summary_df = pd.DataFrame(summary_report)
        summary_df.to_csv('results/hyperparameter_summary.csv', index=False)
        
        print("\n📊 超参数分析总结:")
        print(summary_df.to_string(index=False))
        print(f"\n✅ 超参数分析结果已保存到 results/ 目录")

def run_hyperparameter_analysis():
    """运行超参数分析"""
    analyzer = HyperparameterAnalyzer()
    return analyzer.run_all_hyperparameter_analyses()

# 如果直接运行这个文件，执行超参数分析
if __name__ == "__main__":
    run_hyperparameter_analysis()