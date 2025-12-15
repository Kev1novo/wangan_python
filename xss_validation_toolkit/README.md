# XSS变异攻击测试集与模型验证工具

## 📋 概述

根据您的开题报告《基于大语言模型的XSS动态检测及防御研究》，当前模型在训练集上达到了100%准确率。为了验证模型的**真实泛化能力**，本工具生成了包含多种变异攻击的测试集。

## 📁 文件说明

```
├── advanced_xss_testset.py    # 变异攻击测试集生成器
├── validate_model.py          # 模型验证脚本
├── run_validation.py          # 一键运行脚本
├── data/
│   ├── advanced_xss_testset.json   # 生成的测试集(JSON)
│   ├── advanced_xss_testset.csv    # 生成的测试集(CSV)
│   └── validation_results.json     # 验证结果
└── README.md
```

## 🚀 使用方法

### 方法1：一键运行
```bash
python run_validation_exact.py
```

### 方法2：分步运行
```bash
# 1. 生成测试集
python advanced_xss_testset.py

# 2. 验证模型
python validate_model.py --model data/semantic_fusion_best.pth --testset data/advanced_xss_testset.json
```

## 📊 测试集内容

共包含 **214个样本**（183个攻击 + 31个正常样本），覆盖15种变异攻击类型：

### 1. 编码混淆攻击
| 类型 | 样本数 | 示例 |
|------|--------|------|
| Base64编码 | 21 | `<body onload="eval(atob('YWxlcnQoMSk='))">` |
| 十六进制编码 | 9 | `<img src=x onerror="eval('\x61\x6c\x65\x72\x74(1)')">` |
| Unicode编码 | 14 | `<img src=x onerror="\u0061lert(1)">` |
| URL编码 | 7 | `%3Cscript%3Ealert(1)%3C/script%3E` |
| HTML实体 | 7 | `&#60;script&#62;alert(1)&#60;/script&#62;` |
| 八进制编码 | 2 | `eval('\141\154\145\162\164(1)')` |
| 多层嵌套编码 | 5 | HTML + Unicode混合编码 |

### 2. 标签变异攻击
| 类型 | 样本数 | 示例 |
|------|--------|------|
| 非常规标签 | 14 | `<xss onmouseover="alert(1)">`, `<svg><discard onbegin=alert(1)>` |
| 畸形标签 | 14 | `<ScRiPt>alert(1)</sCrIpT>`, `<img\tsrc=x\tonerror=alert(1)>` |

### 3. 事件处理器变异
| 类型 | 样本数 | 示例 |
|------|--------|------|
| 罕见事件 | 20 | `onbeforeinput`, `onpointerover`, `ontransitionend`, `onanimationend` |

### 4. WAF绕过技术
| 类型 | 样本数 | 示例 |
|------|--------|------|
| 注释绕过 | 4 | `<script>/**/alert(1)/**/</script>` |
| 字符串拼接 | 6 | `window["al"+"ert"](1)` |
| 函数构造器 | 4 | `Function("alert(1)")()` |
| 模板字符串 | 3 | ``alert`1` `` |
| 数组方法 | 5 | `[1].find(alert)` |
| 协议绕过 | 13 | `javascript://%0Aalert(1)` |

### 5. DOM型XSS
| 类型 | 样本数 | 示例 |
|------|--------|------|
| location操作 | 5 | `location="javascript:alert(1)"` |
| innerHTML注入 | 3 | `document.body.innerHTML="<img onerror=alert(1)>"` |

### 6. 框架特定攻击
| 类型 | 样本数 | 示例 |
|------|--------|------|
| AngularJS | 4 | `{{constructor.constructor("alert(1)")()}}` |
| Vue.js | 2 | `<x v-if="_c.constructor('alert(1)')()">` |

## 📈 评估指标

验证报告包含以下指标：

- **准确率 (Accuracy)**: 正确预测的比例
- **精确率 (Precision)**: 预测为攻击中真正是攻击的比例
- **召回率 (Recall)**: 真实攻击被正确识别的比例
- **F1分数**: 精确率和召回率的调和平均
- **误报率 (FPR)**: 正常样本被误判为攻击的比例
- **漏报率 (FNR)**: 攻击样本被漏判为正常的比例 ⚠️ 重点关注

## 🎯 评级标准

| 评级 | F1分数 | 漏报率 | 说明 |
|------|--------|--------|------|
| A+ | ≥99% | ≤1% | 优秀，模型泛化能力强 |
| A | ≥95% | ≤5% | 良好，少量变异攻击需关注 |
| B | ≥90% | ≤10% | 一般，存在一定漏检 |
| C | ≥80% | - | 需改进，泛化能力不足 |
| D | <80% | - | 较差，可能严重过拟合 |

## ⚠️ 100%准确率的可能原因

如果模型在原测试集上达到100%准确率，可能存在以下问题：

1. **数据泄露**: 训练集和测试集有重叠
2. **数据集过于简单**: 攻击样本特征过于明显
3. **过拟合**: 模型记住了样本而非学习模式
4. **分布偏差**: 测试集分布与训练集过于接近

## 📝 后续研究建议

根据您的开题报告，建议进行以下工作：

### 1. 对比实验（开题报告3.2节要求）
```python
# 需要实现的对比方法
- AutoStacking
- NN-Transformer
- CNN-BiLSTM-Attention
```

### 2. 消融实验
- 去掉语义分支
- 去掉CNN分支
- 去掉Transformer分支
- 去掉自编码器去噪

### 3. 扩充训练数据
针对检测率低的类别，从以下来源获取更多样本：
- [PortSwigger XSS Cheat Sheet](https://portswigger.net/web-security/cross-site-scripting/cheat-sheet)
- [PayloadsAllTheThings](https://github.com/swisskyrepo/PayloadsAllTheThings/tree/master/XSS%20Injection)
- [OWASP XSS Filter Evasion](https://cheatsheetseries.owasp.org/cheatsheets/XSS_Filter_Evasion_Cheat_Sheet.html)

### 4. 动态阈值调整（开题报告3.1节）
根据验证结果，针对不同攻击类型设计自适应阈值。

## 🔧 技术支持

如果模型验证不通过，可以尝试：

1. **增加训练数据**: 将变异测试集加入训练
2. **数据增强**: 对现有样本进行编码变换
3. **调整模型**: 增加编码解码层
4. **集成学习**: 多模型投票

---

*生成时间: 2025年12月*
*参考: 开题报告《基于大语言模型的XSS动态检测及防御研究》*
