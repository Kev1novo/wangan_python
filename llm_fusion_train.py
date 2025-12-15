import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm
import warnings
import math

warnings.filterwarnings('ignore')


# ==================== 配置参数 ====================
class Config:
    train_path = 'data/train_v2.csv'
    test_path = 'data/test_v2.csv'

    max_len = 200
    embedding_dim = 128
    llm_dim = 256  # 本地语义特征维度
    num_filters = 128
    nhead = 4
    num_layers = 2

    batch_size = 32
    epochs = 10
    lr = 0.001


config = Config()


# ==================== 本地语义特征提取器（无需联网）====================
class LocalSemanticEncoder(nn.Module):
    """
    本地深层语义编码器 - 模拟LLM的语义理解能力
    使用多层Transformer + 位置编码 + 注意力池化
    """

    def __init__(self, vocab_size, embed_dim=256, nhead=8, num_layers=4, max_len=200):
        super().__init__()
        self.embed_dim = embed_dim

        # 字符嵌入
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # 位置编码
        self.pos_encoding = self._create_pos_encoding(max_len, embed_dim)

        # 深层Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 注意力池化（模拟[CLS] token）
        self.attention_pool = nn.Sequential(
            nn.Linear(embed_dim, 1),
            nn.Softmax(dim=1)
        )

        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

    def _create_pos_encoding(self, max_len, embed_dim):
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)

    def forward(self, x):
        # x: (batch, seq_len)
        seq_len = x.size(1)

        # 嵌入 + 位置编码
        embedded = self.embedding(x) + self.pos_encoding[:, :seq_len, :]

        # Transformer编码
        encoded = self.transformer(embedded)

        # 注意力池化
        attn_weights = self.attention_pool(encoded)  # (batch, seq_len, 1)
        pooled = torch.sum(encoded * attn_weights, dim=1)  # (batch, embed_dim)

        # 输出投影
        output = self.output_proj(pooled)

        return output


# ==================== 三分支融合模型 ====================
class TripleBranchFusionModel(nn.Module):
    """
    三分支特征融合模型
    - 语义分支：深层语义特征（本地Transformer）
    - CNN分支：局部语法特征（多尺度卷积）
    - Transformer分支：全局上下文特征
    """

    def __init__(self, vocab_size, embedding_dim=128, llm_dim=256,
                 num_filters=128, nhead=4, num_layers=2):
        super().__init__()

        # 共享嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # ========== CNN分支（多尺度局部特征）==========
        self.conv1 = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embedding_dim, num_filters, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(embedding_dim, num_filters, kernel_size=7, padding=3)
        self.cnn_pool = nn.AdaptiveMaxPool1d(1)
        self.cnn_bn = nn.BatchNorm1d(num_filters * 3)

        # ========== Transformer分支（全局上下文）==========
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.trans_pool = nn.AdaptiveAvgPool1d(1)

        # ========== 语义特征处理分支 ==========
        self.semantic_fc = nn.Sequential(
            nn.Linear(llm_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # ========== 特征融合层 ==========
        # CNN(128*3) + Transformer(128) + Semantic(128) = 640
        fusion_input_dim = num_filters * 3 + embedding_dim + 128

        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # ========== 分类器 ==========
        self.classifier = nn.Linear(128, 2)
        self.relu = nn.ReLU()

    def forward(self, x_seq, x_semantic):
        """
        x_seq: 字符序列 (batch, seq_len)
        x_semantic: 语义特征 (batch, llm_dim)
        """
        embedded = self.embedding(x_seq)

        # CNN分支
        cnn_input = embedded.permute(0, 2, 1)
        conv1_out = self.relu(self.conv1(cnn_input))
        conv2_out = self.relu(self.conv2(cnn_input))
        conv3_out = self.relu(self.conv3(cnn_input))

        pool1 = self.cnn_pool(conv1_out).squeeze(-1)
        pool2 = self.cnn_pool(conv2_out).squeeze(-1)
        pool3 = self.cnn_pool(conv3_out).squeeze(-1)
        cnn_features = torch.cat([pool1, pool2, pool3], dim=1)
        cnn_features = self.cnn_bn(cnn_features)

        # Transformer分支
        trans_out = self.transformer(embedded)
        trans_out = trans_out.permute(0, 2, 1)
        trans_features = self.trans_pool(trans_out).squeeze(-1)

        # 语义分支
        semantic_features = self.semantic_fc(x_semantic)

        # 特征融合
        fused = torch.cat([cnn_features, trans_features, semantic_features], dim=1)
        fused = self.fusion(fused)

        output = self.classifier(fused)
        return output


# ==================== 联合训练模型 ====================
class JointXSSDetector(nn.Module):
    """端到端联合训练模型"""

    def __init__(self, vocab_size, config):
        super().__init__()

        # 语义编码器（模拟LLM）
        self.semantic_encoder = LocalSemanticEncoder(
            vocab_size=vocab_size,
            embed_dim=config.llm_dim,
            nhead=8,
            num_layers=4,
            max_len=config.max_len
        )

        # 三分支融合模型
        self.fusion_model = TripleBranchFusionModel(
            vocab_size=vocab_size,
            embedding_dim=config.embedding_dim,
            llm_dim=config.llm_dim,
            num_filters=config.num_filters,
            nhead=config.nhead,
            num_layers=config.num_layers
        )

    def forward(self, x):
        # 提取深层语义特征
        semantic_features = self.semantic_encoder(x)
        # 三分支融合分类
        output = self.fusion_model(x, semantic_features)
        return output


# ==================== 数据集类 ====================
class XSSDataset(Dataset):
    def __init__(self, df, char_to_idx, max_len=200):
        self.payloads = df['payload'].apply(
            lambda x: self.text_to_sequence(str(x), char_to_idx, max_len)
        ).tolist()
        self.labels = df['label'].tolist()

    def text_to_sequence(self, text, char_to_idx, max_len):
        text = text[:max_len]
        seq = [char_to_idx.get(c, 0) for c in text]
        if len(seq) < max_len:
            seq = seq + [0] * (max_len - len(seq))
        return seq

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.payloads[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )


# ==================== 主训练函数 ====================
def main():
    print("=" * 60)
    print("🚀 深层语义 + CNN + Transformer 三分支融合模型")
    print("   （完全离线，无需下载外部模型）")
    print("=" * 60)

    # 1. 加载数据
    print("\n📂 [1/5] 加载数据...")
    train_df = pd.read_csv(config.train_path)
    test_df = pd.read_csv(config.test_path)
    print(f"   训练集: {len(train_df)} 条 | 测试集: {len(test_df)} 条")

    # 2. 构建字符词表
    print("\n📝 [2/5] 构建字符词表...")
    all_text = ''.join(train_df['payload'].astype(str).tolist())
    chars = sorted(list(set(all_text)))
    char_to_idx = {c: i + 1 for i, c in enumerate(chars)}
    vocab_size = len(chars) + 1
    print(f"   词表大小: {vocab_size}")

    # 3. 创建数据加载器
    print("\n📊 [3/5] 创建数据加载器...")
    train_dataset = XSSDataset(train_df, char_to_idx, config.max_len)
    test_dataset = XSSDataset(test_df, char_to_idx, config.max_len)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # 4. 创建模型
    print("\n🏗️ [4/5] 创建联合检测模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   使用设备: {device}")

    model = JointXSSDetector(vocab_size, config).to(device)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   总参数量: {total_params:,}")
    print(f"   可训练参数: {trainable_params:,}")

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

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}")
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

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
                outputs = model(batch_x)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(batch_y.numpy())

        f1 = f1_score(all_labels, all_preds, average='binary')
        acc = accuracy_score(all_labels, all_preds)

        print(f"Epoch {epoch + 1} | Loss: {avg_loss:.4f} | Acc: {acc * 100:.2f}% | F1: {f1 * 100:.2f}%")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), 'data/semantic_fusion_best.pth')
            print(f"   💾 保存最佳模型 (F1: {f1 * 100:.2f}%)")

    # 6. 最终评估
    print("\n" + "=" * 60)
    print("📊 最终测试结果")
    print("=" * 60)

    model.load_state_dict(torch.load('data/semantic_fusion_best.pth'))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')

    # 计算误报率和漏报率
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    fpr = fp / (fp + tn) * 100
    fnr = fn / (fn + tp) * 100

    print(f"✅ 准确率 (Accuracy):  {accuracy * 100:.2f}%")
    print(f"✅ 精确率 (Precision): {precision * 100:.2f}%")
    print(f"✅ 召回率 (Recall):    {recall * 100:.2f}%")
    print(f"✅ F1分数 (F1-Score):  {f1 * 100:.2f}%")
    print(f"⚠️ 误报率 (FPR):       {fpr:.2f}%")
    print(f"⚠️ 漏报率 (FNR):       {fnr:.2f}%")
    print("=" * 60)

    print(f"\n💾 模型已保存到: data/semantic_fusion_best.pth")


if __name__ == '__main__':
    main()