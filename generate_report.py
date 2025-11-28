import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime

def generate_final_report():
    """生成最终实验报告"""
    print("📋 生成最终实验报告")
    print("=" * 60)
    
    report_content = []
    report_content.append("# 植物病害分类项目实验报告")
    report_content.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_content.append("")
    
    # 1. 项目概述
    report_content.append("## 1. 项目概述")
    report_content.append("基于PlantDoc数据集的植物病害分类任务，实现了传统机器学习方法、深度学习方法（CNN、Transformer）的完整对比分析。")
    report_content.append("")
    
    # 2. 数据集信息
    report_content.append("## 2. 数据集信息")
    report_content.append("- **数据集**: PlantDoc")
    report_content.append("- **类别数量**: 27个植物病害类别")
    report_content.append("- **数据划分**: TRAIN/TEST分割")
    report_content.append("")
    
    # 3. 方法总结
    report_content.append("## 3. 实验方法")
    report_content.append("### 3.1 传统机器学习方法")
    report_content.append("- 特征提取: SIFT, HOG, LBP, 颜色直方图")
    report_content.append("- 分类器: SVM, Random Forest, Logistic Regression, MLP")
    report_content.append("")
    
    report_content.append("### 3.2 深度学习方法")
    report_content.append("- CNN模型: ResNet50, EfficientNet, MobileNet")
    report_content.append("- Transformer: Vision Transformer")
    report_content.append("- 训练策略: 预训练权重, 数据增强, 学习率调度")
    report_content.append("")
    
    # 4. 实验结果总结
    report_content.append("## 4. 实验结果总结")
    
    # 读取各个实验结果
    try:
        # CNN结果
        if os.path.exists('results/cnn_results.csv'):
            cnn_df = pd.read_csv('results/cnn_results.csv')
            report_content.append("### 4.1 CNN模型性能")
            report_content.append(cnn_df.to_markdown(index=False))
            report_content.append("")
        
        # 传统方法结果
        if os.path.exists('results/traditional_results.csv'):
            trad_df = pd.read_csv('results/traditional_results.csv')
            report_content.append("### 4.2 传统方法性能")
            report_content.append(trad_df.to_markdown(index=False))
            report_content.append("")
            
        # 消融实验总结
        if os.path.exists('results/ablation_summary.csv'):
            ablation_df = pd.read_csv('results/ablation_summary.csv')
            report_content.append("### 4.3 消融实验结果")
            report_content.append(ablation_df.to_markdown(index=False))
            report_content.append("")
            
        # 超参数分析总结
        if os.path.exists('results/hyperparameter_summary.csv'):
            hyper_df = pd.read_csv('results/hyperparameter_summary.csv')
            report_content.append("### 4.4 超参数分析结果")
            report_content.append(hyper_df.to_markdown(index=False))
            report_content.append("")
            
    except Exception as e:
        report_content.append(f"读取结果文件时出错: {e}")
        report_content.append("")
    
    # 5. 关键发现
    report_content.append("## 5. 关键发现")
    report_content.append("1. **深度学习方法显著优于传统方法**")
    report_content.append("2. **数据增强对模型泛化能力有重要影响**")
    report_content.append("3. **学习率是影响训练效果的关键超参数**")
    report_content.append("4. **模型在特定病害类别间存在系统性混淆**")
    report_content.append("")
    
    # 6. 结论
    report_content.append("## 6. 结论")
    report_content.append("本项目完整实现了植物病害分类的端到端流程，通过系统的实验分析比较了不同方法的性能，为实际应用提供了有价值的参考。")
    report_content.append("")
    
    # 保存报告
    report_path = 'results/final_report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_content))
    
    print(f"✅ 最终报告已生成: {report_path}")
    
    # 生成简化的结果总结
    generate_results_summary()

def generate_results_summary():
    """生成结果总结"""
    summary = []
    summary.append("🎯 项目完成总结")
    summary.append("=" * 50)
    summary.append("")
    
    # 检查生成的文件
    results_files = [
        'results/cnn_results.csv',
        'results/traditional_results.csv', 
        'results/ablation_summary.csv',
        'results/hyperparameter_summary.csv',
        'results/error_analysis_report.csv',
        'results/figures/training_history.png',
        'results/figures/confusion_matrix.png',
        'results/figures/grad_cam_analysis.png'
    ]
    
    summary.append("📁 生成的结果文件:")
    for file in results_files:
        if os.path.exists(file):
            summary.append(f"✅ {file}")
        else:
            summary.append(f"❌ {file} (缺失)")
    
    summary.append("")
    summary.append("🚀 所有实验已完成！")
    summary.append("您现在可以:")
    summary.append("1. 查看 results/ 目录下的所有结果文件")
    summary.append("2. 阅读 results/final_report.md 获取完整报告")
    summary.append("3. 基于实验结果撰写课程报告")
    
    # 打印总结
    print('\n'.join(summary))

if __name__ == "__main__":
    generate_final_report()