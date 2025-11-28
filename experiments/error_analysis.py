import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd
import os
import sys
from PIL import Image

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from utils.config import config
from data.data_loader import get_data_loaders
from models.cnn_models import PlantDiseaseModel

class ErrorAnalyzer:
    """错误分析类"""
    
    def __init__(self):
        self.misclassified_samples = []
    
    def analyze_best_model_errors(self, model_name='resnet50'):
        """分析最佳模型的错误"""
        print(f"🔍 分析 {model_name} 模型的错误")
        print("=" * 50)
        
        # 获取数据
        train_loader, val_loader, test_loader, class_names = get_data_loaders()
        
        # 加载最佳模型
        trainer = PlantDiseaseModel(num_classes=len(class_names))
        model = trainer.create_model(model_name)
        model_path = f'{config.model_save_dir}/best_{model_name}.pth'
        
        if not os.path.exists(model_path):
            print(f"❌ 模型文件不存在: {model_path}")
            return
        
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        # 收集错误分类样本
        self._collect_misclassified_samples(model, test_loader, class_names)
        
        # 分析混淆矩阵
        self._analyze_confusion_matrix(model, test_loader, class_names)
        
        # 可视化错误样本
        self._visualize_misclassified_samples(class_names)
        
        # 分析错误模式
        self._analyze_error_patterns(class_names)
    
    def _collect_misclassified_samples(self, model, test_loader, class_names):
        """收集错误分类样本"""
        print("收集错误分类样本...")
        
        self.misclassified_samples = []
        
        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(test_loader):
                inputs = inputs.to(config.device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                
                # 找出错误分类的样本
                incorrect_mask = (preds.cpu() != labels)
                incorrect_indices = torch.where(incorrect_mask)[0]
                
                for idx in incorrect_indices:
                    sample_idx = batch_idx * test_loader.batch_size + idx.item()
                    true_label = labels[idx].item()
                    pred_label = preds[idx].item()
                    
                    self.misclassified_samples.append({
                        'sample_index': sample_idx,
                        'true_label': true_label,
                        'predicted_label': pred_label,
                        'true_class': class_names[true_label],
                        'predicted_class': class_names[pred_label],
                        'image': inputs[idx].cpu()
                    })
        
        print(f"找到 {len(self.misclassified_samples)} 个错误分类样本")
    
    def _analyze_confusion_matrix(self, model, test_loader, class_names):
        """分析混淆矩阵"""
        print("\n分析混淆矩阵...")
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(config.device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        # 计算混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        
        # 绘制详细的混淆矩阵
        plt.figure(figsize=(15, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'shrink': 0.8})
        plt.title('Confusion Matrix - Detailed Analysis', fontsize=16)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/detailed_confusion_matrix.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # 分析最易混淆的类别对
        self._analyze_confusing_pairs(cm, class_names)
    
    def _analyze_confusing_pairs(self, cm, class_names):
        """分析最易混淆的类别对"""
        print("\n分析最易混淆的类别对...")
        
        confusing_pairs = []
        
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                if i != j and cm[i, j] > 0:  # 只考虑有错误的类别对
                    confusing_pairs.append({
                        'true_class': class_names[i],
                        'predicted_class': class_names[j],
                        'error_count': cm[i, j],
                        'true_class_total': cm[i].sum()
                    })
        
        # 按错误数量排序
        confusing_pairs.sort(key=lambda x: x['error_count'], reverse=True)
        
        # 取前10个最易混淆的类别对
        top_confusing = confusing_pairs[:10]
        
        print("最易混淆的类别对 (前10):")
        print("=" * 80)
        for pair in top_confusing:
            error_rate = pair['error_count'] / pair['true_class_total']
            print(f"{pair['true_class']:25} → {pair['predicted_class']:25} | "
                  f"错误数: {pair['error_count']:2d} | 错误率: {error_rate:.3f}")
        
        # 保存到文件
        confusing_df = pd.DataFrame(top_confusing)
        confusing_df.to_csv('results/confusing_class_pairs.csv', index=False)
        
        # 可视化最易混淆的类别对
        self._plot_confusing_pairs(top_confusing)
    
    def _plot_confusing_pairs(self, confusing_pairs):
        """绘制最易混淆的类别对"""
        if not confusing_pairs:
            return
            
        pairs = [f"{p['true_class']}\n→\n{p['predicted_class']}" for p in confusing_pairs]
        error_counts = [p['error_count'] for p in confusing_pairs]
        error_rates = [p['error_count'] / p['true_class_total'] for p in confusing_pairs]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # 错误数量
        bars1 = ax1.bar(pairs, error_counts, color='lightcoral', alpha=0.7)
        ax1.set_title('Top Confusing Class Pairs - Error Counts', fontsize=14)
        ax1.set_ylabel('Error Count')
        ax1.tick_params(axis='x', rotation=45)
        
        for bar, count in zip(bars1, error_counts):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    f'{count}', ha='center', va='bottom')
        
        # 错误率
        bars2 = ax2.bar(pairs, error_rates, color='lightblue', alpha=0.7)
        ax2.set_title('Top Confusing Class Pairs - Error Rates', fontsize=14)
        ax2.set_ylabel('Error Rate')
        ax2.tick_params(axis='x', rotation=45)
        
        for bar, rate in zip(bars2, error_rates):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{rate:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/confusing_pairs_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def _visualize_misclassified_samples(self, class_names, num_samples=12):
        """可视化错误分类样本"""
        if not self.misclassified_samples:
            print("没有错误样本可可视化")
            return
        
        print(f"\n可视化 {min(num_samples, len(self.misclassified_samples))} 个错误样本...")
        
        # 选择一些有代表性的错误样本
        samples_to_show = self.misclassified_samples[:num_samples]
        
        # 创建可视化
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        axes = axes.ravel()
        
        for idx, sample in enumerate(samples_to_show):
            if idx >= len(axes):
                break
                
            # 反归一化图像
            image = sample['image']
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            image = image * std + mean
            image = torch.clamp(image, 0, 1)
            
            # 显示图像
            axes[idx].imshow(image.permute(1, 2, 0))
            axes[idx].set_title(f"True: {sample['true_class']}\nPred: {sample['predicted_class']}", 
                              fontsize=10, color='red')
            axes[idx].axis('off')
        
        # 隐藏多余的子图
        for idx in range(len(samples_to_show), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Misclassified Samples Analysis', fontsize=16)
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/misclassified_samples.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def _analyze_error_patterns(self, class_names):
        """分析错误模式"""
        if not self.misclassified_samples:
            return
            
        print("\n分析错误模式...")
        
        # 统计每个类别的错误情况
        error_stats = {}
        for class_name in class_names:
            error_stats[class_name] = {
                'total_errors_as_true': 0,
                'total_errors_as_pred': 0,
                'confusion_with': {}
            }
        
        for sample in self.misclassified_samples:
            true_class = sample['true_class']
            pred_class = sample['predicted_class']
            
            # 统计作为真实类别的错误
            error_stats[true_class]['total_errors_as_true'] += 1
            
            # 统计作为预测类别的错误
            error_stats[pred_class]['total_errors_as_pred'] += 1
            
            # 统计混淆关系
            if pred_class in error_stats[true_class]['confusion_with']:
                error_stats[true_class]['confusion_with'][pred_class] += 1
            else:
                error_stats[true_class]['confusion_with'][pred_class] = 1
        
        # 生成错误分析报告
        error_report = []
        for class_name, stats in error_stats.items():
            if stats['total_errors_as_true'] > 0:
                main_confusion = max(stats['confusion_with'].items(), 
                                   key=lambda x: x[1]) if stats['confusion_with'] else (None, 0)
                
                error_report.append({
                    'Class': class_name,
                    'Total_Errors': stats['total_errors_as_true'],
                    'Main_Confused_With': main_confusion[0] if main_confusion[0] else 'None',
                    'Main_Confusion_Count': main_confusion[1]
                })
        
        # 按错误数量排序
        error_report.sort(key=lambda x: x['Total_Errors'], reverse=True)
        
        error_df = pd.DataFrame(error_report)
        error_df.to_csv('results/error_analysis_report.csv', index=False)
        
        print("\n错误分析报告 (前10个错误最多的类别):")
        print("=" * 70)
        for i, report in enumerate(error_report[:10]):
            print(f"{i+1:2d}. {report['Class']:30} | 错误数: {report['Total_Errors']:3d} | "
                  f"主要混淆: {report['Main_Confused_With']:25}")

def run_error_analysis():
    """运行错误分析"""
    analyzer = ErrorAnalyzer()
    analyzer.analyze_best_model_errors('resnet50')  # 分析最佳模型
    return analyzer

# 如果直接运行这个文件，执行错误分析
if __name__ == "__main__":
    run_error_analysis()