#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XSS检测模型验证脚本 (精确匹配版)
================================
完全匹配 llm_fusion_train.py 中的模型结构
"""

import os
import json
import math
import torch
import torch.nn as nn
import glob
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')


# ==================== 精确复制训练代码中的模型结构 ====================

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

        # 注意力池化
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
        seq_len = x.size(1)
        embedded = self.embedding(x) + self.pos_encoding[:, :seq_len, :]
        encoded = self.transformer(embedded)
        attn_weights = self.attention_pool(encoded)
        pooled = torch.sum(encoded * attn_weights, dim=1)
        output = self.output_proj(pooled)
        return output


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

        # CNN分支
        self.conv1 = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embedding_dim, num_filters, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(embedding_dim, num_filters, kernel_size=7, padding=3)
        self.cnn_pool = nn.AdaptiveMaxPool1d(1)
        self.cnn_bn = nn.BatchNorm1d(num_filters * 3)

        # Transformer分支
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.trans_pool = nn.AdaptiveAvgPool1d(1)

        # 语义特征处理分支
        self.semantic_fc = nn.Sequential(
            nn.Linear(llm_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # 特征融合层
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

        # 分类器
        self.classifier = nn.Linear(128, 2)
        self.relu = nn.ReLU()

    def forward(self, x_seq, x_semantic):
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


class JointXSSDetector(nn.Module):
    """端到端联合训练模型 - 与训练代码完全一致"""

    def __init__(self, vocab_size, max_len=200, embedding_dim=128, llm_dim=256,
                 num_filters=128, nhead=4, num_layers=2):
        super().__init__()

        # 语义编码器
        self.semantic_encoder = LocalSemanticEncoder(
            vocab_size=vocab_size,
            embed_dim=llm_dim,
            nhead=8,
            num_layers=4,
            max_len=max_len
        )

        # 三分支融合模型
        self.fusion_model = TripleBranchFusionModel(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            llm_dim=llm_dim,
            num_filters=num_filters,
            nhead=nhead,
            num_layers=num_layers
        )

    def forward(self, x):
        semantic_features = self.semantic_encoder(x)
        output = self.fusion_model(x, semantic_features)
        return output


# ==================== 验证器 ====================

class XSSModelValidator:
    def __init__(self, model_path, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.vocab = None
        self.model = None
        self.max_len = 200  # 与训练时一致

    def build_vocab_from_training_data(self, train_path='../data/train_v2.csv'):
        """从训练数据构建词表 - 确保与训练时一致"""
        if os.path.exists(train_path):
            print(f"   📂 从训练数据加载词表: {train_path}")
            train_df = pd.read_csv(train_path)
            all_text = ''.join(train_df['payload'].astype(str).tolist())
            chars = sorted(list(set(all_text)))
            self.vocab = {c: i + 1 for i, c in enumerate(chars)}
            print(f"   ✅ 词表大小: {len(chars) + 1}")
            return True
        else:
            # 尝试其他路径
            alt_paths = [
                'data/train_v2.csv',
                '../data/train_v2.csv',
                r'E:\lunwen_python\data\train_v2.csv'
            ]
            for path in alt_paths:
                if os.path.exists(path):
                    print(f"   📂 从训练数据加载词表: {path}")
                    train_df = pd.read_csv(path)
                    all_text = ''.join(train_df['payload'].astype(str).tolist())
                    chars = sorted(list(set(all_text)))
                    self.vocab = {c: i + 1 for i, c in enumerate(chars)}
                    print(f"   ✅ 词表大小: {len(chars) + 1}")
                    return True

        print("   ⚠️ 未找到训练数据，使用测试数据构建词表（可能影响准确性）")
        return False

    def build_vocab_from_data(self, texts):
        """构建词表 - 先尝试从训练数据加载"""
        if self.build_vocab_from_training_data():
            return

        # 回退：从测试数据构建（不推荐）
        chars = set()
        for text in texts:
            chars.update(str(text))

        chars = sorted(list(chars))
        self.vocab = {c: i + 1 for i, c in enumerate(chars)}

        print(f"   测试集字符数: {len(chars)}")
        print(f"   模型词表大小: {self.saved_vocab_size}")

    def encode_text(self, text):
        """编码文本 - 处理词表不匹配"""
        text = str(text)[:self.max_len]
        seq = []
        for c in text:
            idx = self.vocab.get(c, 0)
            # 确保索引在模型词表范围内
            if idx >= self.saved_vocab_size:
                idx = 0  # 超出范围的映射到padding
            seq.append(idx)

        if len(seq) < self.max_len:
            seq = seq + [0] * (self.max_len - len(seq))
        return seq

    def load_model(self):
        """加载模型 - 从权重文件推断vocab_size"""
        print(f"\n📂 加载权重: {self.model_path}")
        state_dict = torch.load(self.model_path, map_location=self.device, weights_only=False)

        # 从embedding层权重推断vocab_size
        for key in state_dict.keys():
            if 'embedding.weight' in key:
                saved_vocab_size = state_dict[key].shape[0]
                print(f"   从模型推断词表大小: {saved_vocab_size}")
                break

        print(f"🔧 创建模型 (vocab_size={saved_vocab_size})...")

        self.model = JointXSSDetector(
            vocab_size=saved_vocab_size,
            max_len=self.max_len,
            embedding_dim=128,
            llm_dim=256,
            num_filters=128,
            nhead=4,
            num_layers=2
        )

        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.saved_vocab_size = saved_vocab_size

        print(f"✅ 模型加载成功!")
        print(f"   设备: {self.device}")

    def predict(self, texts):
        """批量预测"""
        self.model.eval()
        predictions = []
        probabilities = []

        with torch.no_grad():
            for text in texts:
                encoded = self.encode_text(text)
                x = torch.tensor([encoded], dtype=torch.long).to(self.device)
                output = self.model(x)
                prob = torch.softmax(output, dim=1)
                pred = output.argmax(dim=1).item()
                predictions.append(pred)
                probabilities.append(prob[0][1].item())

        return predictions, probabilities

    def evaluate(self, testset_path):
        """在测试集上评估"""
        # 先加载模型（获取vocab_size）
        self.load_model()

        print(f"\n📂 加载测试集: {testset_path}")

        with open(testset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        samples = data['data']
        metadata = data['metadata']

        print(f"   总样本数: {metadata['total_samples']}")
        print(f"   攻击样本: {metadata['attack_samples']}")
        print(f"   正常样本: {metadata['benign_samples']}")

        texts = [s['payload'] for s in samples]
        labels = [s['label'] for s in samples]
        categories = [s['category'] for s in samples]

        # 构建词表（基于测试数据，但限制在saved_vocab_size范围内）
        self.build_vocab_from_data(texts)

        # 预测
        print("\n🔍 开始预测...")
        predictions, probabilities = self.predict(texts)

        # 计算指标
        results = self._calc_metrics(labels, predictions, categories, probabilities, samples)
        return results

    def _calc_metrics(self, labels, predictions, categories, probabilities, samples):
        """计算评估指标"""
        results = {
            'overall': {
                'accuracy': accuracy_score(labels, predictions),
                'precision': precision_score(labels, predictions, zero_division=0),
                'recall': recall_score(labels, predictions, zero_division=0),
                'f1': f1_score(labels, predictions, zero_division=0),
            }
        }

        cm = confusion_matrix(labels, predictions)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            results['overall']['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0
            results['overall']['fnr'] = fn / (fn + tp) if (fn + tp) > 0 else 0

        # 分类别统计
        cat_results = defaultdict(lambda: {'total': 0, 'correct': 0, 'missed': []})
        for i, (lbl, pred, cat, prob) in enumerate(zip(labels, predictions, categories, probabilities)):
            cat_results[cat]['total'] += 1
            if lbl == pred:
                cat_results[cat]['correct'] += 1
            else:
                cat_results[cat]['missed'].append({
                    'payload': samples[i]['payload'][:70],
                    'prob': prob
                })

        for cat in cat_results:
            total = cat_results[cat]['total']
            correct = cat_results[cat]['correct']
            cat_results[cat]['rate'] = correct / total if total > 0 else 0

        results['by_category'] = dict(cat_results)
        return results

    def print_report(self, results):
        """打印报告"""
        print("\n" + "=" * 70)
        print("📊 模型验证报告 - 变异攻击测试集")
        print("=" * 70)

        overall = results['overall']
        print("\n📈 整体性能指标:")
        print("-" * 50)
        print(f"   准确率 (Accuracy):  {overall['accuracy'] * 100:.2f}%")
        print(f"   精确率 (Precision): {overall['precision'] * 100:.2f}%")
        print(f"   召回率 (Recall):    {overall['recall'] * 100:.2f}%")
        print(f"   F1分数 (F1-Score):  {overall['f1'] * 100:.2f}%")
        print(f"   误报率 (FPR):       {overall.get('fpr', 0) * 100:.2f}%")
        print(f"   漏报率 (FNR):       {overall.get('fnr', 0) * 100:.2f}%")

        print("\n📂 分类别检测率:")
        print("-" * 70)
        print(f"{'状态':<4} {'类别':<25} {'总数':>6} {'正确':>6} {'检测率':>10}")
        print("-" * 70)

        by_cat = results['by_category']
        sorted_cats = sorted(by_cat.items(), key=lambda x: x[1]['rate'])

        for cat, stats in sorted_cats:
            rate = stats['rate'] * 100
            icon = "✅" if rate >= 90 else "⚠️" if rate >= 70 else "❌"
            print(f"{icon}   {cat:<25} {stats['total']:>6} {stats['correct']:>6} {rate:>9.1f}%")

        # 漏检样本
        print("\n⚠️ 漏检样本示例:")
        print("-" * 70)
        has_missed = False
        for cat, stats in sorted_cats:
            if stats['missed'] and cat != 'benign':
                has_missed = True
                print(f"\n  📁 {cat} (漏检 {len(stats['missed'])} 个):")
                for m in stats['missed'][:3]:
                    print(f"     • {m['payload']}...")
                    print(f"       攻击概率: {m['prob']:.4f}")

        if not has_missed:
            print("   无漏检样本 ✅")

        # 评级
        f1 = overall['f1']
        fnr = overall.get('fnr', 0)

        if f1 >= 0.99 and fnr <= 0.01:
            grade = "A+ (优秀)"
        elif f1 >= 0.95 and fnr <= 0.05:
            grade = "A (良好)"
        elif f1 >= 0.90 and fnr <= 0.10:
            grade = "B (一般)"
        elif f1 >= 0.80:
            grade = "C (需改进)"
        else:
            grade = "D (较差)"

        print("\n" + "=" * 70)
        print(f"📋 综合评级: {grade}")
        print(f"   F1={f1 * 100:.1f}%, 漏报率={fnr * 100:.1f}%")
        print("=" * 70)

        return grade


def find_model():
    """查找模型文件"""
    patterns = ['data/*.pth', '../data/*.pth', '*.pth', r'E:\lunwen_python\data\*.pth']
    found = []
    for p in patterns:
        found.extend(glob.glob(p))
    found = list(set(found))

    if not found:
        return None

    # 优先选择 semantic_fusion_best
    for f in found:
        if 'semantic_fusion' in f:
            return f
    return found[0]


def main():
    print("=" * 70)
    print("🚀 XSS检测模型验证器 (精确匹配版)")
    print("   完全匹配 llm_fusion_train.py 中的模型结构")
    print("=" * 70)

    # 查找模型
    model_path = find_model()
    if model_path is None:
        print("❌ 未找到模型文件")
        return

    print(f"\n✅ 使用模型: {model_path}")

    # 测试集
    testset_path = 'data/advanced_xss_testset.json'
    if not os.path.exists(testset_path):
        print("\n⚠️ 测试集不存在，正在生成...")
        from advanced_xss_testset import AdvancedXSSGenerator
        AdvancedXSSGenerator().create_test_dataset()

    # 验证
    validator = XSSModelValidator(model_path)
    results = validator.evaluate(testset_path)
    grade = validator.print_report(results)

    # 保存结果
    os.makedirs('data', exist_ok=True)
    with open('data/validation_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'overall': results['overall'],
            'grade': grade,
            'by_category': {
                k: {'total': v['total'], 'correct': v['correct'], 'rate': v['rate']}
                for k, v in results['by_category'].items()
            }
        }, f, ensure_ascii=False, indent=2)

    print(f"\n💾 结果已保存: data/validation_results.json")


if __name__ == '__main__':
    main()