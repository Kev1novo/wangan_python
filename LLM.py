import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np


class LLMFeatureExtractor:
    """
    使用预训练语言模型提取语义特征
    可选模型：
    - microsoft/codebert-base (代码理解)
    - bert-base-uncased (通用语义)
    - roberta-base (增强版BERT)
    """

    def __init__(self, model_name='microsoft/codebert-base', device='cpu'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def extract_features(self, texts, max_length=128):
        """提取文本的语义特征向量"""
        features = []
        for text in texts:
            inputs = self.tokenizer(
                str(text),
                return_tensors='pt',
                max_length=max_length,
                truncation=True,
                padding='max_length'
            ).to(self.device)

            outputs = self.model(**inputs)
            # 使用[CLS]token的输出作为句子表示
            cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            features.append(cls_embedding.squeeze())

        return np.array(features)


class TripleBranchFusionModel(nn.Module):
    """
    三分支特征融合模型
    - LLM分支：深层语义特征
    - CNN分支：局部语法特征
    - Transformer分支：全局上下文特征
    """

    def __init__(self, vocab_size, embedding_dim=128, llm_dim=768,
                 num_filters=128, nhead=4, num_layers=2):
        super().__init__()

        # 字符嵌入层（用于CNN和Transformer分支）
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # ========== CNN分支（局部特征）==========
        self.conv1 = nn.Conv1d(embedding_dim, num_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(num_filters, num_filters, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(num_filters, num_filters, kernel_size=7, padding=3)
        self.cnn_pool = nn.AdaptiveMaxPool1d(1)
        self.cnn_bn = nn.BatchNorm1d(num_filters * 3)

        # ========== Transformer分支（全局特征）==========
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.trans_pool = nn.AdaptiveAvgPool1d(1)

        # ========== LLM特征处理分支 ==========
        self.llm_fc = nn.Sequential(
            nn.Linear(llm_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # ========== 特征融合层 ==========
        # CNN(128*3) + Transformer(128) + LLM(128) = 640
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

    def forward(self, x_seq, x_llm):
        """
        x_seq: 字符序列输入 (batch, seq_len)
        x_llm: LLM预提取的语义特征 (batch, llm_dim)
        """
        # 字符嵌入
        embedded = self.embedding(x_seq)  # (batch, seq_len, embed_dim)

        # ========== CNN分支 ==========
        cnn_input = embedded.permute(0, 2, 1)  # (batch, embed_dim, seq_len)
        conv1_out = self.relu(self.conv1(cnn_input))
        conv2_out = self.relu(self.conv2(cnn_input))
        conv3_out = self.relu(self.conv3(cnn_input))

        # 多尺度特征池化
        pool1 = self.cnn_pool(conv1_out).squeeze(-1)
        pool2 = self.cnn_pool(conv2_out).squeeze(-1)
        pool3 = self.cnn_pool(conv3_out).squeeze(-1)
        cnn_features = torch.cat([pool1, pool2, pool3], dim=1)
        cnn_features = self.cnn_bn(cnn_features)

        # ========== Transformer分支 ==========
        trans_out = self.transformer(embedded)
        trans_out = trans_out.permute(0, 2, 1)
        trans_features = self.trans_pool(trans_out).squeeze(-1)

        # ========== LLM分支 ==========
        llm_features = self.llm_fc(x_llm)

        # ========== 特征融合 ==========
        fused = torch.cat([cnn_features, trans_features, llm_features], dim=1)
        fused = self.fusion(fused)

        # 分类
        output = self.classifier(fused)

        return output