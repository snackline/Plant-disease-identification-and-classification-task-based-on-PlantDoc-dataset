import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import torch
from utils.config import config
import os

def setup_chinese_font():
    """设置中文字体支持"""
    try:
        # 尝试使用系统中可能存在的支持中文的字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        print("✓ 中文字体设置成功")
    except:
        print("⚠️ 中文字体设置失败，图表可能无法正常显示中文")

# 在模块导入时自动设置
setup_chinese_font()

from utils.config import config

def plot_training_history(history):
    """绘制训练历史"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    for model_name, model_history in history.items():
        epochs = range(1, len(model_history['train_loss']) + 1)
        
        ax1.plot(epochs, model_history['train_loss'], label=f'{model_name} Train')
        ax1.plot(epochs, model_history['val_loss'], label=f'{model_name} Val', linestyle='--')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(epochs, model_history['train_acc'], label=f'{model_name} Train')
        ax2.plot(epochs, model_history['val_acc'], label=f'{model_name} Val', linestyle='--')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{config.figure_save_dir}/training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def evaluate_model(model, test_loader, class_names):
    """评估模型并绘制混淆矩阵"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(config.device)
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
    plt.savefig(f'{config.figure_save_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return accuracy

def compare_methods(all_results):
    """比较所有方法的性能"""
    import matplotlib.pyplot as plt
    import pandas as pd
    
    print("\n📊 方法比较分析")
    print("=" * 50)
    
    # 准备比较数据
    comparison_data = []
    
    # 收集传统方法结果
    if 'traditional' in all_results:
        for method_name, metrics in all_results['traditional']['results'].items():
            comparison_data.append({
                'Method': f'Traditional_{method_name}',
                'Type': 'Traditional',
                'Train_Accuracy': metrics['train_accuracy'],
                'Test_Accuracy': metrics['test_accuracy']
            })
    
    # 收集CNN方法结果
    if 'cnn' in all_results:
        for method_name, val_accuracy in all_results['cnn']['results'].items():
            test_accuracy = all_results['cnn']['test_accuracy'] if method_name == all_results['cnn']['best_model'] else None
            comparison_data.append({
                'Method': f'CNN_{method_name}',
                'Type': 'CNN',
                'Train_Accuracy': val_accuracy,  # 使用验证准确率近似
                'Test_Accuracy': test_accuracy if test_accuracy else val_accuracy
            })
    
    # 创建比较DataFrame
    df = pd.DataFrame(comparison_data)
    
    # 打印比较结果
    print("方法性能比较:")
    print(df.to_string(index=False))
    
    # 绘制比较图表
    plt.figure(figsize=(12, 6))
    
    # 只绘制有测试准确率的方法
    valid_methods = df[df['Test_Accuracy'].notna()]
    
    if len(valid_methods) > 0:
        # 柱状图比较
        methods = valid_methods['Method']
        test_accuracies = valid_methods['Test_Accuracy']
        
        colors = ['skyblue' if 'Traditional' in method else 'lightcoral' for method in methods]
        
        bars = plt.bar(methods, test_accuracies, color=colors, alpha=0.7)
        plt.title('不同方法的测试准确率比较')
        plt.xlabel('方法')
        plt.ylabel('测试准确率')
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, 1)
        
        # 在柱子上显示数值
        for bar, acc in zip(bars, test_accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='skyblue', label='传统方法'),
            Patch(facecolor='lightcoral', label='深度学习方法')
        ]
        plt.legend(handles=legend_elements)
        
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/method_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    return df

def plot_traditional_results(results, class_names):
    """绘制传统方法结果"""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # 绘制准确率比较
    methods = list(results.keys())
    train_accs = [results[method]['train_accuracy'] for method in methods]
    test_accs = [results[method]['test_accuracy'] for method in methods]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 训练和测试准确率比较
    x = np.arange(len(methods))
    width = 0.35
    
    ax1.bar(x - width/2, train_accs, width, label='训练准确率', alpha=0.7)
    ax1.bar(x + width/2, test_accs, width, label='测试准确率', alpha=0.7)
    
    ax1.set_xlabel('分类器')
    ax1.set_ylabel('准确率')
    ax1.set_title('传统方法训练vs测试准确率')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 只显示测试准确率
    ax2.bar(methods, test_accs, color='lightgreen', alpha=0.7)
    ax2.set_xlabel('分类器')
    ax2.set_ylabel('测试准确率')
    ax2.set_title('传统方法测试准确率比较')
    ax2.set_xticklabels(methods, rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # 在柱子上显示数值
    for i, acc in enumerate(test_accs):
        ax2.text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{config.figure_save_dir}/traditional_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 输出最佳传统方法
    best_traditional = max(results.items(), key=lambda x: x[1]['test_accuracy'])
    print(f"\n🎯 最佳传统方法: {best_traditional[0]} (测试准确率: {best_traditional[1]['test_accuracy']:.4f})")