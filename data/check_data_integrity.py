import os
from PIL import Image
from tqdm import tqdm

def check_data_integrity():
    """检查数据完整性，找出损坏的图像文件"""
    print("🔍 检查数据完整性")
    print("=" * 50)
    
    data_dirs = ['./data/TRAIN', './data/TEST']
    corrupted_files = []
    
    for data_dir in data_dirs:
        if not os.path.exists(data_dir):
            print(f"❌ 目录不存在: {data_dir}")
            continue
            
        print(f"检查目录: {data_dir}")
        
        for class_name in os.listdir(data_dir):
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            print(f"  检查类别: {class_name}")
            
            for img_name in tqdm(os.listdir(class_dir)):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_dir, img_name)
                    
                    try:
                        # 尝试打开图像
                        with Image.open(img_path) as img:
                            img.verify()  # 验证图像完整性
                            # 尝试转换来进一步验证
                            img.convert('RGB')
                            
                    except Exception as e:
                        print(f"    ❌ 损坏文件: {img_path} - {e}")
                        corrupted_files.append(img_path)
    
    print(f"\n📊 检查完成!")
    print(f"发现 {len(corrupted_files)} 个损坏文件")
    
    if corrupted_files:
        print("\n损坏文件列表:")
        for file in corrupted_files:
            print(f"  {file}")
        
        # 保存损坏文件列表
        with open('corrupted_files.txt', 'w') as f:
            for file in corrupted_files:
                f.write(file + '\n')
        print(f"\n✅ 损坏文件列表已保存到: corrupted_files.txt")
    
    return corrupted_files

def remove_corrupted_files():
    """删除损坏的文件"""
    if os.path.exists('corrupted_files.txt'):
        with open('corrupted_files.txt', 'r') as f:
            corrupted_files = [line.strip() for line in f.readlines()]
        
        print(f"准备删除 {len(corrupted_files)} 个损坏文件...")
        
        removed_count = 0
        for file_path in corrupted_files:
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    print(f"🗑️ 已删除: {file_path}")
                    removed_count += 1
                except Exception as e:
                    print(f"❌ 删除失败: {file_path} - {e}")
        
        print(f"\n✅ 成功删除 {removed_count} 个损坏文件")
    else:
        print("❌ 未找到损坏文件列表")

if __name__ == "__main__":
    corrupted = check_data_integrity()
    
    if corrupted:
        response = input("\n是否要删除这些损坏文件? (y/n): ")
        if response.lower() == 'y':
            remove_corrupted_files()