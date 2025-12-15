import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings

warnings.filterwarnings('ignore')

print("🚀 开始训练CNN Baseline模型...")

# ==================== 1. 数据加载 ====================
train_df = pd.read_csv('data/train_v2.csv')
test_df = pd.read_csv('data/test_v2.csv')
print(f"✅ 数据加载完成 | 训练集: {len(train_df)} | 测试集: {len(test_df)}")

# ==================== 2. 文本编码 ====================
# 构建字符词典
all_text = ''.join(train_df['payload'].astype(str).tolist())
chars = sorted(list(set(all_text)))
char_to_idx = {c: i + 1 for i, c in enumerate(chars)}  # 0留给padding
vocab_size = len(chars) + 1
print(f"✅ 词典大小: {vocab_size}")

# 文本转索引
max_len = 200


def text_to_sequence(text, max_len=200):
    text = str(text)[:max_len]
    seq = [char_to_idx.get(c, 0) for c in text]
    # padding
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
print(f"✅ DataLoader创建完成")


# ==================== 4. CNN模型 ====================
class CNNClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, num_filters=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(num_filters, 2)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.embedding(x)  # (batch, seq_len, embed_dim)
        x = x.permute(0, 2, 1)  # (batch, embed_dim, seq_len)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


model = CNNClassifier(vocab_size)
print(f"✅ CNN模型创建完成")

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

# 计算指标
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average='binary')
recall = recall_score(all_labels, all_preds, average='binary')
f1 = f1_score(all_labels, all_preds, average='binary')

print(f"\n{'=' * 50}")
print("📊 CNN Baseline 测试结果")
print(f"{'=' * 50}")
print(f"✅ 准确率 (Accuracy):  {accuracy * 100:.2f}%")
print(f"✅ 精确率 (Precision): {precision * 100:.2f}%")
print(f"✅ 召回率 (Recall):    {recall * 100:.2f}%")
print(f"✅ F1分数 (F1-Score):  {f1 * 100:.2f}%")
print(f"{'=' * 50}")

# 保存模型
torch.save(model.state_dict(), 'data/cnn_baseline.pth')
print(f"\n💾 模型已保存到: data/cnn_baseline.pth")