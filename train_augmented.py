#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XSS检测模型训练脚本 (增强版)
===========================
使用增强后的训练数据，提升模型对变异攻击的泛化能力

主要改进：
1. 使用增强后的训练数据 (包含变异攻击样本)
2. 增加数据增强策略
3. 调整训练参数
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm
import warnings
import math
import os

warnings.filterwarnings('ignore')


# ==================== 配置参数 ====================
class Config:
    # 使用增强后的数据
    train_path = 'data/train_augmented.csv'  # 增强后的训练数据
    test_path = 'data/test_v2.csv'
    
    # 如果增强数据不存在，回退到原始数据
    train_path_fallback = 'data/train_v2.csv'

    max_len = 200
    embedding_dim = 128
    llm_dim = 256
    num_filters = 128
    nhead = 4
    num_layers = 2

    batch_size = 32
    epochs = 15  # 增加训练轮数
    lr = 0.0005  # 降低学习率，更稳定的训练
    
    # 数据增强
    use_online_augmentation = True  # 在线数据增强


config = Config()


# ==================== 在线数据增强 ====================
class OnlineAugmenter:
    """在线数据增强器 - 训练时动态生成变异"""
    
    def __init__(self):
        self.transforms = [
            self.case_transform,
            self.whitespace_transform,
            self.quote_transform,
        ]
    
    def case_transform(self, text):
        """大小写变换"""
        if np.random.random() < 0.3:
            return ''.join([c.upper() if np.random.random() < 0.5 else c for c in text])
        return text
    
    def whitespace_transform(self, text):
        """空白字符变换"""
        if np.random.random() < 0.2:
            text = text.replace(' ', '\t', 1)
        return text
    
    def quote_transform(self, text):
        """引号变换"""
        if np.random.random() < 0.2:
            if '"' in text:
                text = text.replace('"', "'", 1)
            elif "'" in text:
                text = text.replace("'", '"', 1)
        return text
    
    def augment(self, text, label):
        """对攻击样本进行增强"""
        if label == 1 and np.random.random() < 0.5:  # 50%概率增强
            for transform in self.transforms:
                text = transform(text)
        return text


# ==================== 模型定义（与原来一致）====================

class LocalSemanticEncoder(nn.Module):
    """本地深层语义编码器"""
    def __init__(self, vocab_size, embed_dim=256, nhead=8, num_layers=4, max_len=200):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_encoding = self._create_pos_encoding(max_len, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, dim_feedforward=512,
            dropout=0.1, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.attention_pool = nn.Sequential(nn.Linear(embed_dim, 1), nn.Softmax(dim=1))
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU()
        )

    def _create_pos_encoding(self, max_len, embed_dim):
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)

    def forward(self, x):
        seq_len = x.size(1)
        embedded = self.embedding(x) + self.pos_encoding[:, :seq_len, :]
        encoded = self.transformer(embedded)
        attn_weights = self.attention_pool(encoded)
        pooled = torch.sum(encoded * attn_weights, dim=1)
        return self.output_proj(pooled)


class TripleBranchFusionModel(nn.Module):
    """三分支特征融合模型"""
    def __init__(self, vocab_size, embedding_dim=128, llm_dim=256, num_filters=128, nhead=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # CNN分支
        self.conv1 = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embedding_dim, num_filters, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(embedding_dim, num_filters, kernel_size=7, padding=3)
        self.cnn_pool = nn.AdaptiveMaxPool1d(1)
        self.cnn_bn = nn.BatchNorm1d(num_filters * 3)
        
        # Transformer分支
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=nhead, dim_feedforward=256, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.trans_pool = nn.AdaptiveAvgPool1d(1)
        
        # 语义分支
        self.semantic_fc = nn.Sequential(
            nn.Linear(llm_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU()
        )
        
        # 融合层
        fusion_input_dim = num_filters * 3 + embedding_dim + 128
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Dropout(0.5), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3)
        )
        
        self.classifier = nn.Linear(128, 2)
        self.relu = nn.ReLU()

    def forward(self, x_seq, x_semantic):
        embedded = self.embedding(x_seq)
        
        # CNN
        cnn_input = embedded.permute(0, 2, 1)
        pool1 = self.cnn_pool(self.relu(self.conv1(cnn_input))).squeeze(-1)
        pool2 = self.cnn_pool(self.relu(self.conv2(cnn_input))).squeeze(-1)
        pool3 = self.cnn_pool(self.relu(self.conv3(cnn_input))).squeeze(-1)
        cnn_features = self.cnn_bn(torch.cat([pool1, pool2, pool3], dim=1))
        
        # Transformer
        trans_out = self.transformer(embedded).permute(0, 2, 1)
        trans_features = self.trans_pool(trans_out).squeeze(-1)
        
        # Semantic
        semantic_features = self.semantic_fc(x_semantic)
        
        # Fusion
        fused = self.fusion(torch.cat([cnn_features, trans_features, semantic_features], dim=1))
        return self.classifier(fused)


class JointXSSDetector(nn.Module):
    """联合检测模型"""
    def __init__(self, vocab_size, config):
        super().__init__()
        self.semantic_encoder = LocalSemanticEncoder(
            vocab_size=vocab_size, embed_dim=config.llm_dim,
            nhead=8, num_layers=4, max_len=config.max_len
        )
        self.fusion_model = TripleBranchFusionModel(
            vocab_size=vocab_size, embedding_dim=config.embedding_dim,
            llm_dim=config.llm_dim, num_filters=config.num_filters,
            nhead=config.nhead, num_layers=config.num_layers
        )

    def forward(self, x):
        semantic_features = self.semantic_encoder(x)
        return self.fusion_model(x, semantic_features)


# ==================== 数据集 ====================
class XSSDataset(Dataset):
    def __init__(self, df, char_to_idx, max_len=200, augmenter=None, is_train=False):
        self.df = df
        self.char_to_idx = char_to_idx
        self.max_len = max_len
        self.augmenter = augmenter
        self.is_train = is_train

    def text_to_sequence(self, text):
        text = str(text)[:self.max_len]
        seq = [self.char_to_idx.get(c, 0) for c in text]
        if len(seq) < self.max_len:
            seq = seq + [0] * (self.max_len - len(seq))
        return seq

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row['payload'])
        label = int(row['label'])
        
        # 在线增强（仅训练时）
        if self.is_train and self.augmenter:
            text = self.augmenter.augment(text, label)
        
        seq = self.text_to_sequence(text)
        return (
            torch.tensor(seq, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )


# ==================== 主函数 ====================
def main():
    print("=" * 60)
    print("🚀 XSS检测模型训练 (增强版)")
    print("   使用增强数据 + 在线数据增强")
    print("=" * 60)

    # 1. 加载数据
    print("\n📂 [1/5] 加载数据...")
    
    # 检查增强数据是否存在
    if os.path.exists(config.train_path):
        train_path = config.train_path
        print(f"   ✅ 使用增强数据: {train_path}")
    elif os.path.exists(config.train_path_fallback):
        train_path = config.train_path_fallback
        print(f"   ⚠️ 增强数据不存在，使用原始数据: {train_path}")
        print(f"   建议先运行: python augment_training_data.py")
    else:
        print(f"   ❌ 未找到训练数据!")
        return
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(config.test_path)
    
    print(f"   训练集: {len(train_df)} 条 (攻击: {(train_df['label']==1).sum()}, 正常: {(train_df['label']==0).sum()})")
    print(f"   测试集: {len(test_df)} 条")

    # 2. 构建词表
    print("\n📝 [2/5] 构建字符词表...")
    all_text = ''.join(train_df['payload'].astype(str).tolist())
    chars = sorted(list(set(all_text)))
    char_to_idx = {c: i + 1 for i, c in enumerate(chars)}
    vocab_size = len(chars) + 1
    print(f"   词表大小: {vocab_size}")

    # 3. 创建数据加载器
    print("\n📊 [3/5] 创建数据加载器...")
    augmenter = OnlineAugmenter() if config.use_online_augmentation else None
    
    train_dataset = XSSDataset(train_df, char_to_idx, config.max_len, augmenter, is_train=True)
    test_dataset = XSSDataset(test_df, char_to_idx, config.max_len)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # 4. 创建模型
    print("\n🏗️ [4/5] 创建模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   设备: {device}")
    
    model = JointXSSDetector(vocab_size, config).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   参数量: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    # 5. 训练
    print("\n🎯 [5/5] 开始训练...")
    print("=" * 60)

    best_f1 = 0
    for epoch in range(config.epochs):
        model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}")
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # 验证
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(device)
                preds = torch.argmax(model(batch_x), dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(batch_y.numpy())

        f1 = f1_score(all_labels, all_preds, average='binary')
        acc = accuracy_score(all_labels, all_preds)
        
        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | Acc: {acc*100:.2f}% | F1: {f1*100:.2f}%")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), 'data/semantic_fusion_best.pth')
            print(f"   💾 保存最佳模型 (F1: {f1*100:.2f}%)")

    # 最终评估
    print("\n" + "=" * 60)
    print("📊 最终测试结果")
    print("=" * 60)

    model.load_state_dict(torch.load('data/semantic_fusion_best.pth'))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            preds = torch.argmax(model(batch_x), dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')
    
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    fpr = fp / (fp + tn) * 100
    fnr = fn / (fn + tp) * 100

    print(f"✅ 准确率: {accuracy*100:.2f}%")
    print(f"✅ 精确率: {precision*100:.2f}%")
    print(f"✅ 召回率: {recall*100:.2f}%")
    print(f"✅ F1分数: {f1*100:.2f}%")
    print(f"⚠️ 误报率: {fpr:.2f}%")
    print(f"⚠️ 漏报率: {fnr:.2f}%")
    print("=" * 60)
    
    print("\n💾 模型已保存到: data/semantic_fusion_best.pth")
    print("\n📋 下一步: 运行 python run_validation_exact.py 验证泛化能力")


if __name__ == '__main__':
    main()
