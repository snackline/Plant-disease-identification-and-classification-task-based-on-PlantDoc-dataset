import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from utils.config import config
from data.data_loader import get_data_loaders

class SimpleTransformerModel(nn.Module):
    """简单的Transformer模型（不需要预训练权重）"""
    
    def __init__(self, num_classes=27, input_size=224, patch_size=16, dim=128, depth=4, heads=8):
        super(SimpleTransformerModel, self).__init__()
        
        self.patch_size = patch_size
        self.num_patches = (input_size // patch_size) ** 2
        self.patch_dim = 3 * patch_size * patch_size
        
        # Patch embedding
        self.patch_embed = nn.Linear(self.patch_dim, dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=0.1,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim // 2, num_classes)
        )
        
        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        
    def forward(self, x):
        # x shape: (batch, 3, 224, 224)
        batch_size = x.shape[0]
        
        # Create patches
        patches = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        patches = patches.contiguous().view(batch_size, 3, self.num_patches, self.patch_size, self.patch_size)
        patches = patches.permute(0, 2, 1, 3, 4).contiguous().view(batch_size, self.num_patches, -1)
        
        # Patch embedding
        x = self.patch_embed(patches)  # (batch, num_patches, dim)
        
        # Add cls token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (batch, num_patches + 1, dim)
        
        # Add positional embedding
        x = x + self.pos_embedding
        
        # Transformer
        x = x.permute(1, 0, 2)  # (num_patches + 1, batch, dim)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # (batch, num_patches + 1, dim)
        
        # Use cls token for classification
        x = x[:, 0]  # (batch, dim)
        
        # Classification
        x = self.classifier(x)
        
        return x

class SimpleTransformerTrainer:
    """简单Transformer训练器"""
    
    def __init__(self, num_classes=27):
        self.device = config.device
        self.num_classes = num_classes
        
    def create_model(self):
        """创建简单的Transformer模型"""
        model = SimpleTransformerModel(num_classes=self.num_classes)
        print(f"✓ 创建简单Transformer模型成功")
        print(f"  参数数量: {sum(p.numel() for p in model.parameters()):,}")
        return model.to(self.device)
    
    def train_model(self, model, train_loader, val_loader, num_epochs=20):
        """训练模型"""
        print(f"\n训练简单Transformer模型...")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        
        best_acc = 0.0
        
        for epoch in range(num_epochs):
            # 训练阶段
            model.train()
            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                running_corrects += torch.sum(preds == labels.data)
            
            epoch_loss = running_loss / len(train_loader.dataset)
            epoch_acc = running_corrects.double() / len(train_loader.dataset)
            
            # 验证阶段
            val_loss, val_acc = self.validate_model(model, val_loader, criterion)
            
            train_losses.append(epoch_loss)
            train_accs.append(epoch_acc.cpu().numpy())
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            
            print(f'  Loss: {epoch_loss:.4f} / {val_loss:.4f} | Acc: {epoch_acc:.4f} / {val_acc:.4f}')
            
            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), f'{config.model_save_dir}/best_simple_transformer.pth')
                print(f'    ↳ 保存最佳模型，验证准确率: {best_acc:.4f}')
            
            scheduler.step()
        
        history = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'train_acc': train_accs,
            'val_acc': val_accs
        }
        
        return best_acc, history
    
    def validate_model(self, model, val_loader, criterion):
        """验证模型"""
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
        
        loss = running_loss / len(val_loader.dataset)
        acc = running_corrects.double() / len(val_loader.dataset)
        
        return loss, acc.cpu().numpy()
    
    def evaluate_model(self, model, test_loader, class_names):
        """评估模型"""
        from utils.visualization import evaluate_model as base_evaluate
        return base_evaluate(model, test_loader, class_names)

def train_simple_transformer():
    """训练简单的Transformer模型"""
    print("🌱 简单Transformer模型训练")
    print("=" * 50)
    
    # 获取数据
    train_loader, val_loader, test_loader, class_names = get_data_loaders()
    
    # 创建训练器
    trainer = SimpleTransformerTrainer(num_classes=len(class_names))
    model = trainer.create_model()
    
    # 训练模型（减少epoch数快速测试）
    best_acc, history = trainer.train_model(model, train_loader, val_loader, num_epochs=10)
    
    # 评估模型
    print(f"\n评估简单Transformer模型...")
    model = trainer.create_model()
    model_path = f'{config.model_save_dir}/best_simple_transformer.pth'
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        test_accuracy = trainer.evaluate_model(model, test_loader, class_names)
    else:
        print(f"❌ 模型文件不存在: {model_path}")
        test_accuracy = 0.0
    
    # 绘制训练历史
    print(f"\n绘制训练曲线...")
    if history:
        try:
            from utils.visualization import plot_training_history
            plot_training_history({'simple_transformer': history})
            print("✅ 训练曲线绘制成功")
        except Exception as e:
            print(f"❌ 绘制训练曲线失败: {e}")
    
    return {
        'results': {'simple_transformer': best_acc},
        'best_model': 'simple_transformer',
        'test_accuracy': test_accuracy,
        'history': {'simple_transformer': history}
    }

# 保留原来的函数名以保持兼容性
def train_transformer_models():
    """训练Transformer模型（使用简单版本）"""
    return train_simple_transformer()