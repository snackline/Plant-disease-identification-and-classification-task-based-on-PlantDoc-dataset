import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from utils.config import config
from data.data_loader import get_data_loaders
from models.cnn_models import PlantDiseaseModel

class ModelInterpreter:
    """模型可解释性分析类"""
    
    def __init__(self):
        self.results = {}
    
    def grad_cam_analysis(self, model_name='resnet50'):
        """Grad-CAM热力图分析"""
        print("🔥 Grad-CAM热力图分析")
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
        
        # 选择一些样本进行可视化
        sample_indices = [0, 5, 10, 15, 20, 25]  # 选择几个样本
        
        print(f"对 {len(sample_indices)} 个样本进行Grad-CAM分析...")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, sample_idx in enumerate(sample_indices):
            if idx >= len(axes):
                break
                
            # 获取样本
            sample, true_label = test_loader.dataset[sample_idx]
            sample = sample.unsqueeze(0).to(config.device)
            
            # 生成Grad-CAM热力图
            heatmap, prediction = self._generate_grad_cam(model, sample, true_label)
            
            # 可视化
            self._visualize_grad_cam(sample, heatmap, true_label, prediction, 
                                   class_names, axes[idx])
        
        # 隐藏多余的子图
        for idx in range(len(sample_indices), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Grad-CAM Visualization - Model Attention', fontsize=16)
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/grad_cam_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Grad-CAM分析完成")
    
    def _generate_grad_cam(self, model, input_tensor, true_label):
        """生成Grad-CAM热力图"""
        # 获取最后一个卷积层的特征和梯度
        features = None
        gradients = None
        
        def forward_hook(module, input, output):
            nonlocal features
            features = output
        
        def backward_hook(module, grad_input, grad_output):
            nonlocal gradients
            gradients = grad_output[0]
        
        # 注册钩子（针对ResNet的最后一个卷积层）
        if hasattr(model, 'layer4'):
            # ResNet
            target_layer = model.layer4[-1].conv2
        elif hasattr(model, 'features'):
            # MobileNet
            target_layer = model.features[-1]
        else:
            print("⚠️ 无法确定目标层，跳过Grad-CAM")
            return None, None
        
        # 注册前向和后向钩子
        forward_handle = target_layer.register_forward_hook(forward_hook)
        backward_handle = target_layer.register_full_backward_hook(backward_hook)
        
        # 前向传播
        output = model(input_tensor)
        _, predicted = torch.max(output, 1)
        
        # 反向传播
        model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][predicted] = 1
        output.backward(gradient=one_hot)
        
        # 计算权重
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * features, dim=1, keepdim=True)
        cam = torch.relu(cam)  # ReLU激活
        
        # 归一化
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # 移除钩子
        forward_handle.remove()
        backward_handle.remove()
        
        return cam.squeeze().cpu().detach().numpy(), predicted.item()
    
    def _visualize_grad_cam(self, input_tensor, heatmap, true_label, prediction, class_names, ax):
        """可视化Grad-CAM结果"""
        if heatmap is None:
            ax.text(0.5, 0.5, 'Grad-CAM Failed', ha='center', va='center')
            ax.axis('off')
            return
        
        # 反归一化原始图像
        image = input_tensor.squeeze().cpu()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = image * std + mean
        image = torch.clamp(image, 0, 1)
        image = image.permute(1, 2, 0).numpy()
        
        # 调整热力图大小以匹配原始图像
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # 创建热力图覆盖
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        heatmap_colored = heatmap_colored / 255.0
        
        # 叠加图像和热力图
        alpha = 0.5
        overlayed = image * (1 - alpha) + heatmap_colored * alpha
        
        # 显示结果
        ax.imshow(overlayed)
        
        # 添加标题
        true_class = class_names[true_label]
        pred_class = class_names[prediction]
        status = "✓" if true_label == prediction else "✗"
        
        title_color = 'green' if true_label == prediction else 'red'
        ax.set_title(f'{status} True: {true_class}\nPred: {pred_class}', 
                    color=title_color, fontsize=10)
        ax.axis('off')
    
    def feature_visualization(self, model_name='resnet50'):
        """特征可视化"""
        print("\n🔍 特征可视化分析")
        print("=" * 50)
        
        # 获取数据
        train_loader, val_loader, test_loader, class_names = get_data_loaders()
        
        # 加载模型
        trainer = PlantDiseaseModel(num_classes=len(class_names))
        model = trainer.create_model(model_name)
        model_path = f'{config.model_save_dir}/best_{model_name}.pth'
        
        if not os.path.exists(model_path):
            print(f"❌ 模型文件不存在: {model_path}")
            return
        
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        # 收集特征
        print("收集特征表示...")
        features = []
        labels = []
        
        with torch.no_grad():
            for inputs, batch_labels in val_loader:
                inputs = inputs.to(config.device)
                
                # 获取特征（最后一个卷积层的输出）
                if hasattr(model, 'layer4'):
                    # ResNet的特征提取
                    x = model.conv1(inputs)
                    x = model.bn1(x)
                    x = model.relu(x)
                    x = model.maxpool(x)
                    
                    x = model.layer1(x)
                    x = model.layer2(x)
                    x = model.layer3(x)
                    x = model.layer4(x)
                    
                    # 全局平均池化
                    features_batch = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
                    features_batch = features_batch.view(features_batch.size(0), -1)
                    
                else:
                    # 其他模型，使用前向传播直到最后一个卷积层
                    features_batch = model(inputs)
                
                features.append(features_batch.cpu().numpy())
                labels.extend(batch_labels.numpy())
        
        features = np.vstack(features)
        labels = np.array(labels)
        
        # 使用PCA降维可视化
        self._visualize_features_pca(features, labels, class_names)
        
        # 使用t-SNE降维可视化
        self._visualize_features_tsne(features, labels, class_names)
        
        print("✅ 特征可视化完成")
    
    def _visualize_features_pca(self, features, labels, class_names):
        """使用PCA降维可视化特征"""
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        
        print("进行PCA降维...")
        
        # 标准化特征
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # PCA降维到2D
        pca = PCA(n_components=2, random_state=42)
        features_2d = pca.fit_transform(features_scaled)
        
        # 可视化
        plt.figure(figsize=(12, 8))
        
        # 选择一些类别进行可视化（避免太多类别导致图例混乱）
        unique_labels = np.unique(labels)
        if len(unique_labels) > 15:
            # 只显示样本数量最多的15个类别
            label_counts = [np.sum(labels == label) for label in unique_labels]
            top_labels = unique_labels[np.argsort(label_counts)[-15:]]
            mask = np.isin(labels, top_labels)
            features_2d_vis = features_2d[mask]
            labels_vis = labels[mask]
            class_names_vis = [class_names[i] for i in top_labels]
        else:
            features_2d_vis = features_2d
            labels_vis = labels
            class_names_vis = class_names
        
        # 绘制散点图
        scatter = plt.scatter(features_2d_vis[:, 0], features_2d_vis[:, 1], 
                             c=labels_vis, cmap='tab20', alpha=0.7, s=30)
        
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('Feature Visualization - PCA')
        plt.colorbar(scatter)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/feature_visualization_pca.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ PCA可视化完成，解释方差: {pca.explained_variance_ratio_.sum():.2%}")
    
    def _visualize_features_tsne(self, features, labels, class_names):
        """使用t-SNE降维可视化特征"""
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import StandardScaler
        
        print("进行t-SNE降维...")
        
        # 标准化特征
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # 如果特征太多，进行采样
        if len(features_scaled) > 1000:
            indices = np.random.choice(len(features_scaled), 1000, replace=False)
            features_sampled = features_scaled[indices]
            labels_sampled = labels[indices]
        else:
            features_sampled = features_scaled
            labels_sampled = labels
        
        # t-SNE降维
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        features_2d = tsne.fit_transform(features_sampled)
        
        # 可视化
        plt.figure(figsize=(12, 8))
        
        # 选择一些类别进行可视化
        unique_labels = np.unique(labels_sampled)
        if len(unique_labels) > 15:
            top_labels = unique_labels[np.argsort([np.sum(labels_sampled == label) for label in unique_labels])[-15:]]
            mask = np.isin(labels_sampled, top_labels)
            features_2d_vis = features_2d[mask]
            labels_vis = labels_sampled[mask]
            class_names_vis = [class_names[i] for i in top_labels]
        else:
            features_2d_vis = features_2d
            labels_vis = labels_sampled
            class_names_vis = class_names
        
        scatter = plt.scatter(features_2d_vis[:, 0], features_2d_vis[:, 1], 
                             c=labels_vis, cmap='tab20', alpha=0.7, s=30)
        
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.title('Feature Visualization - t-SNE')
        plt.colorbar(scatter)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/feature_visualization_tsne.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ t-SNE可视化完成")
    
    def confidence_analysis(self, model_name='resnet50'):
        """置信度分析"""
        print("\n📈 模型置信度分析")
        print("=" * 50)
        
        # 获取数据
        train_loader, val_loader, test_loader, class_names = get_data_loaders()
        
        # 加载模型
        trainer = PlantDiseaseModel(num_classes=len(class_names))
        model = trainer.create_model(model_name)
        model_path = f'{config.model_save_dir}/best_{model_name}.pth'
        
        if not os.path.exists(model_path):
            print(f"❌ 模型文件不存在: {model_path}")
            return
        
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        # 收集预测置信度
        correct_confidences = []
        incorrect_confidences = []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(config.device)
                outputs = model(inputs)
                probabilities = torch.softmax(outputs, dim=1)
                max_probs, predictions = torch.max(probabilities, 1)
                
                for i in range(len(labels)):
                    confidence = max_probs[i].cpu().numpy()
                    if predictions[i].cpu() == labels[i]:
                        correct_confidences.append(confidence)
                    else:
                        incorrect_confidences.append(confidence)
        
        # 可视化置信度分布
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.hist(correct_confidences, bins=30, alpha=0.7, color='green', label='Correct')
        plt.hist(incorrect_confidences, bins=30, alpha=0.7, color='red', label='Incorrect')
        plt.xlabel('Prediction Confidence')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        # 箱线图比较
        data = [correct_confidences, incorrect_confidences]
        plt.boxplot(data, labels=['Correct', 'Incorrect'])
        plt.ylabel('Confidence')
        plt.title('Confidence Comparison')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{config.figure_save_dir}/confidence_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # 输出统计信息
        print(f"正确预测的平均置信度: {np.mean(correct_confidences):.4f}")
        print(f"错误预测的平均置信度: {np.mean(incorrect_confidences):.4f}")
        print(f"正确预测的置信度标准差: {np.std(correct_confidences):.4f}")
        print(f"错误预测的置信度标准差: {np.std(incorrect_confidences):.4f}")
        
        print("✅ 置信度分析完成")
    
    def run_all_interpretability_analyses(self):
        """运行所有可解释性分析"""
        print("🚀 开始运行模型可解释性分析")
        print("=" * 60)
        
        # 运行各个分析
        self.grad_cam_analysis('resnet50')
        self.feature_visualization('resnet50')
        self.confidence_analysis('resnet50')
        
        print("\n🎉 模型可解释性分析完成！")
        print("生成的分析图表已保存到 results/figures/ 目录")

def run_model_interpretability():
    """运行模型可解释性分析"""
    interpreter = ModelInterpreter()
    interpreter.run_all_interpretability_analyses()
    return interpreter

# 如果直接运行这个文件，执行可解释性分析
if __name__ == "__main__":
    run_model_interpretability()