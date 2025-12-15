import pandas as pd
import os
import glob
import random

print("🚀 开始处理XSS数据集...")

# 读取XSS payload文件
xss_payloads = []

# 从xss-payload-list-master中读取所有txt文件
payload_files = glob.glob('xss-payload-list-master/**/*.txt', recursive=True)

print(f"📂 找到 {len(payload_files)} 个payload文件")

for file in payload_files:
    try:
        with open(file, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                if line and not line.startswith('#'):  # 排除注释和空行
                    xss_payloads.append(line)
    except Exception as e:
        print(f"⚠️ 读取 {file} 失败: {e}")

print(f"✅ 共收集到 {len(xss_payloads)} 条XSS攻击样本")

# 去重
xss_payloads = list(set(xss_payloads))
print(f"✅ 去重后剩余 {len(xss_payloads)} 条")

# 如果不够20000条，则重复采样
if len(xss_payloads) < 20000:
    xss_payloads = xss_payloads * (20000 // len(xss_payloads) + 1)
    random.shuffle(xss_payloads)
    xss_payloads = xss_payloads[:20000]
    print(f"✅ 扩充到 {len(xss_payloads)} 条XSS样本")

# 生成正常样本（20000条）
normal_samples = []

# URL类正常样本
urls = [
    "https://www.google.com",
    "https://www.github.com/user/repo",
    "https://example.com/page?id=123",
    "https://api.example.com/users",
    "/api/users/profile",
    "/search?query=python",
    "/products/item-456",
    "https://www.baidu.com/s?wd=test",
    "https://stackoverflow.com/questions/12345",
    "https://docs.python.org/3/library/",
]

# 代码类正常样本
code_samples = [
    "var x = 10;",
    "function test() { return true; }",
    "console.log('Hello World');",
    "if (x > 0) { return x; }",
    "const arr = [1, 2, 3];",
    "import pandas as pd",
    "SELECT * FROM users WHERE id > 0",
    "def hello(): pass",
    "class MyClass: pass",
    "for i in range(10): print(i)",
]

# 文本类正常样本
text_samples = [
    "Hello World",
    "Welcome to our website",
    "Please enter your email",
    "Submit your form here",
    "Click here to continue",
    "Thank you for your order",
    "Contact us at info@example.com",
    "Copyright 2024 All rights reserved",
    "Privacy Policy Terms of Service",
    "Follow us on social media",
]

# 组合生成20000条正常样本
all_normal = urls + code_samples + text_samples
normal_samples = random.choices(all_normal, k=20000)

print(f"✅ 生成 {len(normal_samples)} 条正常样本")

# 创建数据集
data = []
for payload in xss_payloads[:20000]:
    data.append({'payload': payload, 'label': 0})  # 0=XSS攻击

for sample in normal_samples:
    data.append({'payload': sample, 'label': 1})  # 1=正常

df = pd.DataFrame(data)

# 打乱顺序
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 划分训练集和测试集（7:3）
train_size = int(len(df) * 0.7)
train_df = df[:train_size]
test_df = df[train_size:]

# 保存
os.makedirs('data', exist_ok=True)
df.to_csv('data/xss_full_dataset.csv', index=False, encoding='utf-8')
train_df.to_csv('data/train.csv', index=False, encoding='utf-8')
test_df.to_csv('data/test.csv', index=False, encoding='utf-8')

print("\n" + "=" * 60)
print("✅ 数据集创建成功！")
print("=" * 60)
print(f"📊 总样本数: {len(df)}")
print(f"   - XSS攻击: {len(df[df['label'] == 0])}")
print(f"   - 正常样本: {len(df[df['label'] == 1])}")
print(f"\n📊 训练集: {len(train_df)} 条 (70%)")
print(f"📊 测试集: {len(test_df)} 条 (30%)")
print(f"\n💾 保存路径:")
print(f"   - 完整数据集: data/xss_full_dataset.csv")
print(f"   - 训练集: data/train.csv")
print(f"   - 测试集: data/test.csv")
print("=" * 60)