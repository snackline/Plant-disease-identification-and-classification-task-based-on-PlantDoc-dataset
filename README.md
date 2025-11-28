# 植物病害分类项目

基于PlantDoc数据集的植物病害识别与分类系统。

## 项目特性

- ✅ 传统机器学习方法 (SIFT/HOG + SVM/RF)
- ✅ 深度学习方法 (CNN, Transformer)  
- ✅ 系统的实验分析 (消融实验, 错误分析)
- ✅ 模型可解释性 (Grad-CAM, 特征可视化)

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行所有实验
python main.py --experiment all

# 运行特定实验
python main.py --experiment cnn
python main.py --experiment traditional
python main.py --experiment ablation

结果查看
所有实验结果保存在 results/ 目录中。
