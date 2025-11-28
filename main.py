import argparse
import pandas as pd
from models.cnn_models import train_cnn_models
from models.traditional_models import train_traditional_models
from models.transformer_models import train_transformer_models
from models.multimodal_models import run_multimodal_experiment  # 多模态模型
from experiments.ablation_studies import run_ablation_studies
from experiments.error_analysis import run_error_analysis
from experiments.hyperparameter_analysis import run_hyperparameter_analysis
from experiments.model_interpretability import run_model_interpretability
from utils.visualization import compare_methods

def main():
    parser = argparse.ArgumentParser(description='植物病害分类项目')
    parser.add_argument('--experiment', type=str, default='cnn', 
                       choices=['cnn', 'traditional', 'transformer', 'multimodal',  # 包含多模态
                               'ablation', 'error_analysis', 'hyperparameter', 
                               'interpretability', 'all'],
                       help='选择要运行的实验类型')
    args = parser.parse_args()
    
    print("🌱 植物病害分类项目")
    print("=" * 50)
    
    all_results = {}
    
    if args.experiment in ['traditional', 'all']:
        print("\n运行传统机器学习方法...")
        traditional_results = train_traditional_models()
        all_results['traditional'] = traditional_results
        
    if args.experiment in ['cnn', 'all']:
        print("\n运行CNN深度学习实验...")
        cnn_results = train_cnn_models()
        all_results['cnn'] = cnn_results
        
    if args.experiment in ['transformer', 'all']:
        print("\n运行Transformer模型...")
        transformer_results = train_transformer_models()
        if transformer_results:
            all_results['transformer'] = transformer_results
    
    if args.experiment in ['multimodal', 'all']:  # 多模态实验
        print("\n运行多模态模型实验...")
        multimodal_results = run_multimodal_experiment()
        if multimodal_results:
            all_results['multimodal'] = multimodal_results
    
    if args.experiment in ['ablation', 'all']:
        print("\n运行消融实验...")
        ablation_results = run_ablation_studies()
        all_results['ablation'] = ablation_results
    
    if args.experiment in ['error_analysis', 'all']:
        print("\n运行错误分析...")
        error_analysis = run_error_analysis()
        all_results['error_analysis'] = error_analysis
    
    if args.experiment in ['hyperparameter', 'all']:
        print("\n运行超参数敏感性分析...")
        hyperparameter_results = run_hyperparameter_analysis()
        all_results['hyperparameter'] = hyperparameter_results
    
    if args.experiment in ['interpretability', 'all']:
        print("\n运行模型可解释性分析...")
        interpretability_results = run_model_interpretability()
        all_results['interpretability'] = interpretability_results
    
    # 比较所有方法（只比较模型方法，不比较分析实验）
    model_methods = ['traditional', 'cnn', 'transformer', 'multimodal']
    available_methods = [method for method in model_methods if method in all_results]
    
    if len(available_methods) > 1:
        print(f"\n比较所有方法: {available_methods}")
        compare_methods(all_results)
    
    print(f"\n🎉 实验完成! 结果保存在 results/ 目录")

if __name__ == "__main__":
    main()