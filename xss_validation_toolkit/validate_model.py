#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XSS检测模型验证器
================
使用高级变异攻击样本验证模型的真实检测能力

功能:
1. 加载训练好的模型
2. 在变异攻击测试集上评估
3. 分类别分析检测效果
4. 生成详细报告
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


# ========== 模型定义（需与训练时一致） ==========
class SemanticBranch(nn.Module):
    """语义理解分支"""
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Linear(hidden_dim * 2, 128)
        
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        return self.fc(context)


class CNNBranch(nn.Module):
    """CNN局部特征分支"""
    def __init__(self, vocab_size, embed_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, 64, kernel_size=k, padding=k//2)
            for k in [3, 5, 7]
        ])
        self.fc = nn.Linear(64 * 3, 128)
        
    def forward(self, x):
        embedded = self.embedding(x).permute(0, 2, 1)
        conv_outputs = [torch.relu(conv(embedded)).max(dim=2)[0] for conv in self.convs]
        concat = torch.cat(conv_outputs, dim=1)
        return self.fc(concat)


class TransformerBranch(nn.Module):
    """Transformer全局特征分支"""
    def __init__(self, vocab_size, embed_dim=128, num_heads=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_encoding = nn.Parameter(torch.randn(1, 512, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, 128)
        
    def forward(self, x):
        seq_len = x.size(1)
        embedded = self.embedding(x) + self.pos_encoding[:, :seq_len, :]
        transformer_out = self.transformer(embedded)
        pooled = transformer_out.mean(dim=1)
        return self.fc(pooled)


class ThreeBranchFusionModel(nn.Module):
    """三分支融合模型"""
    def __init__(self, vocab_size, embed_dim=128):
        super().__init__()
        self.semantic = SemanticBranch(vocab_size, embed_dim)
        self.cnn = CNNBranch(vocab_size, embed_dim)
        self.transformer = TransformerBranch(vocab_size, embed_dim)
        
        # 自编码器去噪
        self.encoder = nn.Sequential(
            nn.Linear(128 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128)
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128 * 3)
        )
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )
        
    def forward(self, x):
        semantic_feat = self.semantic(x)
        cnn_feat = self.cnn(x)
        transformer_feat = self.transformer(x)
        
        fused = torch.cat([semantic_feat, cnn_feat, transformer_feat], dim=1)
        encoded = self.encoder(fused)
        decoded = self.decoder(encoded)
        
        output = self.classifier(encoded)
        return output, fused, decoded


# ========== 验证器 ==========
class XSSModelValidator:
    """XSS检测模型验证器"""
    
    def __init__(self, model_path, vocab_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.vocab = None
        self.model = None
        self.max_len = 256
        
    def build_vocab_from_data(self, texts):
        """从数据构建词表"""
        chars = set()
        for text in texts:
            chars.update(text)
        
        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        for i, char in enumerate(sorted(chars), start=2):
            self.vocab[char] = i
        
        return len(self.vocab)
    
    def load_vocab(self, vocab_path):
        """加载词表"""
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        return len(self.vocab)
    
    def encode_text(self, text):
        """编码文本"""
        if self.vocab is None:
            raise ValueError("Vocabulary not loaded!")
        
        encoded = [self.vocab.get(c, self.vocab.get('<UNK>', 1)) for c in text[:self.max_len]]
        
        # Padding
        if len(encoded) < self.max_len:
            encoded += [0] * (self.max_len - len(encoded))
        
        return encoded
    
    def load_model(self, vocab_size):
        """加载模型"""
        self.model = ThreeBranchFusionModel(vocab_size)
        
        # 加载权重
        checkpoint = torch.load(self.model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ 模型加载成功: {self.model_path}")
        print(f"   设备: {self.device}")
    
    def predict(self, texts):
        """批量预测"""
        self.model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for text in texts:
                encoded = self.encode_text(text)
                input_tensor = torch.tensor([encoded], dtype=torch.long).to(self.device)
                
                output, _, _ = self.model(input_tensor)
                prob = torch.softmax(output, dim=1)
                pred = output.argmax(dim=1).item()
                
                predictions.append(pred)
                probabilities.append(prob[0][1].item())  # 攻击概率
        
        return predictions, probabilities
    
    def evaluate_on_testset(self, testset_path):
        """在测试集上评估"""
        print(f"\n📂 加载测试集: {testset_path}")
        
        with open(testset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        samples = data['data']
        metadata = data['metadata']
        
        print(f"   总样本数: {metadata['total_samples']}")
        print(f"   攻击样本: {metadata['attack_samples']}")
        print(f"   正常样本: {metadata['benign_samples']}")
        
        # 准备数据
        texts = [s['payload'] for s in samples]
        labels = [s['label'] for s in samples]
        categories = [s['category'] for s in samples]
        
        # 构建词表（如果没有加载）
        if self.vocab is None:
            vocab_size = self.build_vocab_from_data(texts)
            print(f"   词表大小: {vocab_size}")
        else:
            vocab_size = len(self.vocab)
        
        # 加载模型（如果没有加载）
        if self.model is None:
            self.load_model(vocab_size)
        
        # 预测
        print("\n🔍 开始预测...")
        predictions, probabilities = self.predict(texts)
        
        # 计算整体指标
        results = self._calculate_metrics(labels, predictions, categories, probabilities, samples)
        
        return results
    
    def _calculate_metrics(self, labels, predictions, categories, probabilities, samples):
        """计算评估指标"""
        results = {}
        
        # 整体指标
        results['overall'] = {
            'accuracy': accuracy_score(labels, predictions),
            'precision': precision_score(labels, predictions, zero_division=0),
            'recall': recall_score(labels, predictions, zero_division=0),
            'f1': f1_score(labels, predictions, zero_division=0),
        }
        
        # 混淆矩阵
        tn, fp, fn, tp = confusion_matrix(labels, predictions).ravel()
        results['overall']['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0  # 误报率
        results['overall']['fnr'] = fn / (fn + tp) if (fn + tp) > 0 else 0  # 漏报率
        
        # 分类别统计
        category_results = defaultdict(lambda: {'total': 0, 'correct': 0, 'missed': []})
        
        for i, (label, pred, cat, prob) in enumerate(zip(labels, predictions, categories, probabilities)):
            category_results[cat]['total'] += 1
            if label == pred:
                category_results[cat]['correct'] += 1
            else:
                category_results[cat]['missed'].append({
                    'payload': samples[i]['payload'][:100] + '...' if len(samples[i]['payload']) > 100 else samples[i]['payload'],
                    'true_label': label,
                    'predicted': pred,
                    'probability': prob
                })
        
        # 计算分类别准确率
        for cat in category_results:
            total = category_results[cat]['total']
            correct = category_results[cat]['correct']
            category_results[cat]['accuracy'] = correct / total if total > 0 else 0
            category_results[cat]['detection_rate'] = correct / total if total > 0 else 0
        
        results['by_category'] = dict(category_results)
        
        return results
    
    def print_report(self, results):
        """打印评估报告"""
        print("\n" + "=" * 70)
        print("📊 模型验证报告 - 变异攻击测试集")
        print("=" * 70)
        
        # 整体指标
        overall = results['overall']
        print("\n📈 整体性能指标:")
        print("-" * 40)
        print(f"   准确率 (Accuracy):  {overall['accuracy']*100:.2f}%")
        print(f"   精确率 (Precision): {overall['precision']*100:.2f}%")
        print(f"   召回率 (Recall):    {overall['recall']*100:.2f}%")
        print(f"   F1分数 (F1-Score):  {overall['f1']*100:.2f}%")
        print(f"   误报率 (FPR):       {overall['fpr']*100:.2f}%")
        print(f"   漏报率 (FNR):       {overall['fnr']*100:.2f}%")
        
        # 分类别性能
        print("\n📂 分类别检测率:")
        print("-" * 70)
        print(f"{'类别':<25} {'总数':>8} {'正确':>8} {'检测率':>10}")
        print("-" * 70)
        
        by_category = results['by_category']
        sorted_categories = sorted(by_category.items(), 
                                   key=lambda x: x[1]['detection_rate'])
        
        for cat, stats in sorted_categories:
            rate = stats['detection_rate'] * 100
            status = "✅" if rate >= 90 else "⚠️" if rate >= 70 else "❌"
            print(f"{status} {cat:<23} {stats['total']:>8} {stats['correct']:>8} {rate:>9.1f}%")
        
        # 漏检样本分析
        print("\n⚠️ 漏检样本分析（每类最多显示3个）:")
        print("-" * 70)
        
        has_missed = False
        for cat, stats in sorted_categories:
            if stats['missed']:
                has_missed = True
                print(f"\n📁 {cat}:")
                for missed in stats['missed'][:3]:
                    print(f"   Payload: {missed['payload'][:60]}...")
                    print(f"   真实标签: {missed['true_label']}, 预测: {missed['predicted']}, "
                          f"攻击概率: {missed['probability']:.3f}")
        
        if not has_missed:
            print("   无漏检样本 ✅")
        
        # 性能评级
        print("\n" + "=" * 70)
        print("📋 综合评估:")
        print("-" * 70)
        
        f1 = overall['f1']
        fnr = overall['fnr']
        
        if f1 >= 0.99 and fnr <= 0.01:
            grade = "A+ (优秀)"
            comment = "模型在变异攻击上表现优异"
        elif f1 >= 0.95 and fnr <= 0.05:
            grade = "A (良好)"
            comment = "模型整体表现良好，部分变异攻击需要关注"
        elif f1 >= 0.90 and fnr <= 0.10:
            grade = "B (一般)"
            comment = "模型存在一定的漏检，需要进一步优化"
        elif f1 >= 0.80:
            grade = "C (需改进)"
            comment = "模型对变异攻击的泛化能力不足"
        else:
            grade = "D (较差)"
            comment = "模型严重过拟合，需要重新训练"
        
        print(f"   综合评级: {grade}")
        print(f"   评估意见: {comment}")
        
        # 建议
        weak_categories = [cat for cat, stats in by_category.items() 
                          if stats['detection_rate'] < 0.9 and cat != 'benign']
        
        if weak_categories:
            print(f"\n💡 改进建议:")
            print(f"   以下类型的攻击检测率较低，建议增加训练样本:")
            for cat in weak_categories[:5]:
                print(f"   - {cat}")
        
        print("=" * 70)
        
        return grade


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='XSS检测模型验证器')
    parser.add_argument('--model', type=str, default='data/semantic_fusion_best.pth',
                       help='模型文件路径')
    parser.add_argument('--testset', type=str, default='data/advanced_xss_testset.json',
                       help='测试集路径')
    parser.add_argument('--vocab', type=str, default=None,
                       help='词表文件路径（可选）')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.model):
        print(f"❌ 模型文件不存在: {args.model}")
        print("请先运行训练脚本生成模型")
        return
    
    if not os.path.exists(args.testset):
        print(f"❌ 测试集不存在: {args.testset}")
        print("正在生成测试集...")
        from advanced_xss_testset import AdvancedXSSGenerator
        generator = AdvancedXSSGenerator()
        generator.create_test_dataset()
    
    # 创建验证器
    validator = XSSModelValidator(args.model, args.vocab)
    
    # 评估
    results = validator.evaluate_on_testset(args.testset)
    
    # 打印报告
    grade = validator.print_report(results)
    
    # 保存结果
    output_path = 'data/validation_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        # 清理不可序列化的内容
        clean_results = {
            'overall': results['overall'],
            'by_category': {
                k: {
                    'total': v['total'],
                    'correct': v['correct'],
                    'accuracy': v['accuracy'],
                    'missed_count': len(v['missed'])
                }
                for k, v in results['by_category'].items()
            },
            'grade': grade
        }
        json.dump(clean_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 详细结果已保存到: {output_path}")


if __name__ == '__main__':
    main()
