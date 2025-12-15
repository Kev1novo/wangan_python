import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings

warnings.filterwarnings('ignore')

print("🚀 开始训练 CNN + Transformer 特征融合模型...")

# ==================== 1. 数据加载 ====================
train_df = pd.read_csv('data/train_v2.csv')
test_df = pd.read_csv('data/test_v2.csv')
print(f"✅ 数据加载完成 | 训练集: {len(train_df)} | 测试集: {len(test_df)}")

# ==================== 2. 文本编码 ====================
all_text = ''.join(train_df['payload'].astype(str).tolist())
chars = sorted(list(set(all_text)))
char_to_idx = {c: i + 1 for i, c in enumerate(chars)}
vocab_size = len(chars) + 1
max_len = 200


def text_to_sequence(text, max_len=200):
    text = str(text)[:max_len]
    seq = [char_to_idx.get(c, 0) for c in text]
    if len(seq) < max_len:
        seq = seq + [0] * (max_len - len(seq))
    return seq


# ==================== 3. 数据集类 ====================
class XSSDataset(Dataset):
    def __init__(self, df):
        self.payloads = df['payload'].apply(lambda x: text_to_sequence(x, max_len)).tolist()
        self.labels = df['label'].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.payloads[idx]), torch.tensor(self.labels[idx])


train_dataset = XSSDataset(train_df)
test_dataset = XSSDataset(test_df)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


# ==================== 4. CNN + Transformer 融合模型 ====================
class CNNTransformerFusion(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, num_filters=128, nhead=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # CNN分支（提取局部特征）
        self.conv1 = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=1)
        self.cnn_pool = nn.AdaptiveMaxPool1d(1)

        # Transformer分支（提取全局特征）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.trans_pool = nn.AdaptiveAvgPool1d(1)

        # 特征融合层
        self.fusion = nn.Linear(num_filters + embedding_dim, 128)
        self.classifier = nn.Linear(128, 2)

        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()

    def forward(self, x):
        # 嵌入层
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)

        # CNN分支
        cnn_input = embedded.permute(0, 2, 1)  # (batch, embed_dim, seq_len)
        cnn_out = self.relu(self.conv1(cnn_input))
        cnn_out = self.relu(self.conv2(cnn_out))
        cnn_features = self.cnn_pool(cnn_out).squeeze(-1)  # (batch, num_filters)

        # Transformer分支
        trans_out = self.transformer(embedded)  # (batch, seq_len, embed_dim)
        trans_out = trans_out.permute(0, 2, 1)  # (batch, embed_dim, seq_len)
        trans_features = self.trans_pool(trans_out).squeeze(-1)  # (batch, embed_dim)

        # 特征融合
        fused = torch.cat([cnn_features, trans_features], dim=1)
        fused = self.dropout(self.relu(self.fusion(fused)))
        output = self.classifier(fused)

        return output


model = CNNTransformerFusion(vocab_size)
print(f"✅ CNN+Transformer融合模型创建完成")

# ==================== 5. 训练 ====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"📱 使用设备: {device}")

model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 10
print(f"\n{'=' * 50}")
print("开始训练...")
print(f"{'=' * 50}")

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f}")

# ==================== 6. 评估 ====================
print(f"\n{'=' * 50}")
print("模型评估中...")
print(f"{'=' * 50}")

model.eval()
all_preds = []
all_labels = []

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

print(f"\n{'=' * 50}")
print("📊 CNN + Transformer 融合模型 测试结果")
print(f"{'=' * 50}")
print(f"✅ 准确率 (Accuracy):  {accuracy * 100:.2f}%")
print(f"✅ 精确率 (Precision): {precision * 100:.2f}%")
print(f"✅ 召回率 (Recall):    {recall * 100:.2f}%")
print(f"✅ F1分数 (F1-Score):  {f1 * 100:.2f}%")
print(f"{'=' * 50}")

torch.save(model.state_dict(), 'data/cnn_transformer.pth')
print(f"\n💾 模型已保存到: data/cnn_transformer.pth")