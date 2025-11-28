import torch
import torch.nn as nn
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import os
import sys
import numpy as np
from tqdm import tqdm

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from utils.config import config
from data.data_loader import PlantDiseaseDataset

class CLIPClassifier:
    """CLIP多模态分类器"""
    
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        self.device = config.device
        self.model_name = model_name
        self.model = None
        self.processor = None
        
    def load_model(self):
        """加载CLIP模型"""
        try:
            self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            print(f"✓ CLIP模型加载成功: {self.model_name}")
            return True
        except Exception as e:
            print(f"✗ CLIP模型加载失败: {e}")
            return False
    
    def create_text_descriptions(self, class_names):
        """为每个类别创建文本描述"""
        # 基础的提示词模板
        templates = [
            "a photo of a {}",
            "a picture of {}",
            "an image of {}",
            "a leaf with {}",
            "a plant disease: {}",
            "a crop affected by {}"
        ]
        
        text_descriptions = []
        for class_name in class_names:
            # 为每个类别生成多个文本描述
            class_descriptions = [template.format(class_name) for template in templates]
            text_descriptions.extend(class_descriptions)
        
        return text_descriptions, class_names * len(templates)
    
    def zero_shot_classification(self, data_dir, class_names):
        """零样本分类（不需要训练）"""
        print("🔍 CLIP零样本分类")
        print("=" * 50)
        
        if not self.load_model():
            return None
        
        # 创建文本描述
        text_descriptions, text_labels = self.create_text_descriptions(class_names)
        print(f"生成 {len(text_descriptions)} 个文本描述")
        
        # 加载测试数据
        dataset = PlantDiseaseDataset(data_dir)
        
        correct = 0
        total = 0
        all_predictions = []
        all_true_labels = []
        
        # 由于CLIP推理较慢，只测试部分样本
        test_samples = min(100, len(dataset))
        print(f"测试 {test_samples} 个样本...")
        
        for i in tqdm(range(test_samples)):
            try:
                image_path, true_label = dataset.samples[i]
                image = Image.open(image_path).convert('RGB')
                
                # 使用CLIP进行推理
                inputs = self.processor(
                    text=text_descriptions, 
                    images=image, 
                    return_tensors="pt", 
                    padding=True
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits_per_image = outputs.logits_per_image  # 图像-文本相似度
                    probs = logits_per_image.softmax(dim=1)
                
                # 获取预测结果（考虑多个提示词）
                predictions = probs.cpu().numpy().flatten()
                # 对每个类别的多个提示词取平均
                class_probs = []
                for j in range(len(class_names)):
                    class_mask = [idx for idx, label in enumerate(text_labels) if label == class_names[j]]
                    class_prob = predictions[class_mask].mean()
                    class_probs.append(class_prob)
                
                predicted_class_idx = np.argmax(class_probs)
                
                all_predictions.append(predicted_class_idx)
                all_true_labels.append(true_label)
                
                if predicted_class_idx == true_label:
                    correct += 1
                total += 1
                
            except Exception as e:
                print(f"处理样本 {image_path} 时出错: {e}")
                continue
        
        accuracy = correct / total if total > 0 else 0
        print(f"零样本分类准确率: {accuracy:.4f} ({correct}/{total})")
        
        return {
            'accuracy': accuracy,
            'predictions': all_predictions,
            'true_labels': all_true_labels,
            'class_names': class_names
        }
    
    def fine_tune_clip(self, train_dir, class_names, num_epochs=5):
        """微调CLIP模型"""
        print("🔄 微调CLIP模型")
        print("=" * 50)
        
        if not self.load_model():
            return None
        
        # 这里可以实现CLIP的微调逻辑
        # 由于CLIP微调需要较大的计算资源，这里先提供框架
        print("CLIP微调功能待实现...")
        
        return {
            'status': 'not_implemented',
            'message': 'CLIP微调需要大量计算资源，建议使用零样本分类'
        }

class MultimodalEnsemble:
    """多模态集成模型"""
    
    def __init__(self):
        self.clip_classifier = CLIPClassifier()
        self.vision_models = {}  # 可以集成其他视觉模型
    
    def ensemble_prediction(self, image_path, class_names):
        """多模态集成预测"""
        # 1. CLIP零样本预测
        clip_result = self._clip_prediction(image_path, class_names)
        
        # 2. 可以添加其他模型的预测
        # 3. 集成多个预测结果
        
        return clip_result
    
    def _clip_prediction(self, image_path, class_names):
        """CLIP单独预测"""
        if not self.clip_classifier.load_model():
            return None
        
        try:
            image = Image.open(image_path).convert('RGB')
            text_descriptions, text_labels = self.clip_classifier.create_text_descriptions(class_names)
            
            inputs = self.clip_classifier.processor(
                text=text_descriptions, 
                images=image, 
                return_tensors="pt", 
                padding=True
            ).to(self.clip_classifier.device)
            
            with torch.no_grad():
                outputs = self.clip_classifier.model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)
            
            predictions = probs.cpu().numpy().flatten()
            class_probs = []
            
            for i in range(len(class_names)):
                class_mask = [idx for idx, label in enumerate(text_labels) if label == class_names[i]]
                class_prob = predictions[class_mask].mean()
                class_probs.append(class_prob)
            
            predicted_class_idx = np.argmax(class_probs)
            confidence = np.max(class_probs)
            
            return {
                'predicted_class': class_names[predicted_class_idx],
                'confidence': confidence,
                'all_probs': class_probs
            }
            
        except Exception as e:
            print(f"CLIP预测失败: {e}")
            return None

def run_multimodal_experiment():
    """运行多模态实验"""
    print("🌐 多模态模型实验")
    print("=" * 50)
    
    # 获取类别名称
    dataset = PlantDiseaseDataset(config.train_dir)
    class_names = list(dataset.class_to_idx.keys())
    
    # 测试CLIP零样本分类
    clip_classifier = CLIPClassifier()
    results = clip_classifier.zero_shot_classification(config.test_dir, class_names)
    
    if results:
        print(f"\n🎯 CLIP零样本分类结果:")
        print(f"准确率: {results['accuracy']:.4f}")
        
        # 保存结果
        import pandas as pd
        result_df = pd.DataFrame({
            'Method': ['CLIP_Zero_Shot'],
            'Accuracy': [results['accuracy']]
        })
        result_df.to_csv('results/multimodal_results.csv', index=False)
        
        return results
    else:
        print("❌ 多模态实验失败")
        return None

# 如果直接运行这个文件
if __name__ == "__main__":
    run_multimodal_experiment()