import numpy as np
import cv2
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
import os
from tqdm import tqdm
from utils.config import config
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from utils.config import config
class TraditionalFeatureExtractor:
    """传统特征提取器"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=100)
        
    def extract_hog_features(self, image):
        """提取HOG特征"""
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
            
        # HOG参数
        win_size = (64, 64)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        features = hog.compute(gray)
        return features.flatten()
    
    def extract_sift_features(self, image, max_features=50):
        """提取SIFT特征"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        sift = cv2.SIFT_create()
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        
        if descriptors is not None:
            # 使用PCA降维或特征聚合
            if len(descriptors) > max_features:
                descriptors = descriptors[:max_features]
            # 展平特征
            features = descriptors.flatten()
            # 如果特征太多，进行截断
            if len(features) > 1000:
                features = features[:1000]
        else:
            features = np.zeros(128)  # SIFT特征维度为128
            
        return features
    
    def extract_lbp_features(self, image, radius=3, n_points=24):
        """提取LBP特征"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 简单的LBP实现
        height, width = gray.shape
        lbp = np.zeros_like(gray)
        
        for i in range(radius, height-radius):
            for j in range(radius, width-radius):
                center = gray[i, j]
                values = []
                for k in range(n_points):
                    theta = 2 * np.pi * k / n_points
                    x = i + radius * np.cos(theta)
                    y = j + radius * np.sin(theta)
                    x = int(round(x))
                    y = int(round(y))
                    values.append(gray[x, y] >= center)
                
                # 转换为二进制数
                binary = 0
                for idx, val in enumerate(values):
                    binary += val * (2 ** idx)
                lbp[i, j] = binary
        
        # 计算直方图
        hist, _ = np.histogram(lbp.ravel(), bins=256, range=[0, 256])
        return hist
    
    def extract_color_histogram(self, image, bins=32):
        """提取颜色直方图特征"""
        # HSV颜色空间
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hist_h = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).flatten()
        hist_s = cv2.calcHist([hsv], [1], None, [bins], [0, 256]).flatten()
        hist_v = cv2.calcHist([hsv], [2], None, [bins], [0, 256]).flatten()
        
        # 归一化
        hist_h = cv2.normalize(hist_h, hist_h).flatten()
        hist_s = cv2.normalize(hist_s, hist_s).flatten()
        hist_v = cv2.normalize(hist_v, hist_v).flatten()
        
        return np.hstack([hist_h, hist_s, hist_v])
    
    def extract_combined_features(self, image):
        """提取组合特征"""
        hog_feat = self.extract_hog_features(image)
        color_feat = self.extract_color_histogram(image)
        lbp_feat = self.extract_lbp_features(image)
        
        # 组合所有特征
        combined = np.hstack([hog_feat, color_feat, lbp_feat])
        return combined

class TraditionalClassifier:
    """传统分类器"""
    
    def __init__(self):
        self.feature_extractor = TraditionalFeatureExtractor()
        self.classifiers = {
            'SVM': SVC(kernel='rbf', C=1.0, probability=True),
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
            'MLP': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
        }
        self.feature_methods = ['hog', 'color', 'lbp', 'combined']
        
    def extract_features_from_dataset(self, data_dir, feature_method='combined', max_samples_per_class=200):
        """从数据集提取特征"""
        from data.data_loader import PlantDiseaseDataset
        
        dataset = PlantDiseaseDataset(data_dir)
        features = []
        labels = []
        
        print(f"提取特征从: {data_dir} (方法: {feature_method})")
        
        for img_path, label in tqdm(dataset.samples[:max_samples_per_class * len(dataset.class_to_idx)]):
            try:
                # 读取图像
                image = cv2.imread(img_path)
                if image is None:
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, (128, 128))
                
                # 提取特征
                if feature_method == 'hog':
                    feature = self.feature_extractor.extract_hog_features(image)
                elif feature_method == 'color':
                    feature = self.feature_extractor.extract_color_histogram(image)
                elif feature_method == 'lbp':
                    feature = self.feature_extractor.extract_lbp_features(image)
                else:  # combined
                    feature = self.feature_extractor.extract_combined_features(image)
                
                features.append(feature)
                labels.append(label)
                
            except Exception as e:
                print(f"处理图像 {img_path} 时出错: {e}")
                continue
        
        return np.array(features), np.array(labels), dataset.class_to_idx
    
    def train_and_evaluate(self):
        """训练和评估所有传统方法"""
        print("🌱 传统机器学习方法")
        print("=" * 50)
        
        # 提取特征
        print("1. 提取训练特征...")
        train_features, train_labels, class_names = self.extract_features_from_dataset(
            config.train_dir, feature_method='combined'
        )
        
        print("2. 提取测试特征...")
        test_features, test_labels, _ = self.extract_features_from_dataset(
            config.test_dir, feature_method='combined'
        )
        
        print(f"\n数据集统计:")
        print(f"  训练样本: {len(train_features)}")
        print(f"  测试样本: {len(test_features)}")
        print(f"  特征维度: {train_features.shape[1]}")
        print(f"  类别数量: {len(class_names)}")
        
        # 特征标准化
        print("\n3. 标准化特征...")
        train_features = self.feature_extractor.scaler.fit_transform(train_features)
        test_features = self.feature_extractor.scaler.transform(test_features)
        
        # 如果特征维度太高，使用PCA降维
        if train_features.shape[1] > 100:
            print("4. PCA降维...")
            train_features = self.feature_extractor.pca.fit_transform(train_features)
            test_features = self.feature_extractor.pca.transform(test_features)
            print(f"  降维后特征: {train_features.shape[1]}")
        
        results = {}
        
        # 训练和评估每个分类器
        for clf_name, classifier in self.classifiers.items():
            print(f"\n5. 训练 {clf_name}...")
            
            # 训练
            classifier.fit(train_features, train_labels)
            
            # 预测
            train_pred = classifier.predict(train_features)
            test_pred = classifier.predict(test_features)
            
            # 计算准确率
            train_acc = accuracy_score(train_labels, train_pred)
            test_acc = accuracy_score(test_labels, test_pred)
            
            results[clf_name] = {
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'classifier': classifier
            }
            
            print(f"  训练准确率: {train_acc:.4f}")
            print(f"  测试准确率: {test_acc:.4f}")
            
            # 保存模型
            model_path = os.path.join(config.model_save_dir, f'traditional_{clf_name}.pkl')
            joblib.dump(classifier, model_path)
            print(f"  ✓ 模型保存: {model_path}")
        
        print(f"\n6. 传统方法结果总结:")
        print("=" * 40)
        for clf_name, metrics in results.items():
            print(f"  {clf_name:20} | 训练: {metrics['train_accuracy']:.4f} | 测试: {metrics['test_accuracy']:.4f}")
        
        # 绘制结果
        from utils.visualization import plot_traditional_results
        plot_traditional_results(results, class_names)
        
        return results, class_names

def train_traditional_models():
    """训练传统机器学习模型"""
    classifier = TraditionalClassifier()
    results, class_names = classifier.train_and_evaluate()
    
    return {
        'results': results,
        'class_names': class_names
    }