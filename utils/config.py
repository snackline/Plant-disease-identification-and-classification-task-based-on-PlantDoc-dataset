import torch
import os

class Config:
    # 获取项目根目录的绝对路径
    project_root = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(project_root)  # 向上一级到项目根目录
    
    # 数据路径 - TRAIN和TEST在data文件夹内
    data_path = os.path.join(project_root, "data")
    train_dir = os.path.join(data_path, "TRAIN")
    test_dir = os.path.join(data_path, "TEST")
    
    # 检查路径是否存在
    print(f"项目根目录: {project_root}")
    print(f"数据目录: {data_path} - {'存在' if os.path.exists(data_path) else '不存在'}")
    print(f"训练目录: {train_dir} - {'存在' if os.path.exists(train_dir) else '不存在'}")
    print(f"测试目录: {test_dir} - {'存在' if os.path.exists(test_dir) else '不存在'}")
    
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        print("❌ 错误: 找不到数据目录，请确保TRAIN和TEST文件夹在data目录内")
        # 列出data目录内容以便调试
        if os.path.exists(data_path):
            print(f"data目录内容: {os.listdir(data_path)}")
    
    # 模型参数
    num_classes = 27
    input_size = 224
    batch_size = 32
    
    # 训练参数
    num_epochs = 30
    learning_rate = 1e-4
    weight_decay = 1e-4
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 结果路径
    model_save_dir = os.path.join(project_root, "results", "models")
    figure_save_dir = os.path.join(project_root, "results", "figures")
    
    # 创建目录
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(figure_save_dir, exist_ok=True)

config = Config()