import pandas as pd
import random
import os

print("🔧 优化数据集，增加难度...")

# 读取原始XSS样本
train_df = pd.read_csv('data/train.csv')
xss_samples = train_df[train_df['label'] == 0]['payload'].tolist()

# 创建更难区分的正常样本（看起来像XSS但不是）
hard_normal_samples = [
    # HTML标签（但无攻击）
    "<div class='container'>Hello</div>",
    "<span id='user-name'>John</span>",
    "<a href='https://google.com'>Click here</a>",
    "<img src='photo.jpg' alt='My Photo'>",
    "<input type='text' name='username'>",
    "<button type='submit'>Submit</button>",
    "<form action='/login' method='post'>",
    "<table><tr><td>Data</td></tr></table>",
    "<ul><li>Item 1</li><li>Item 2</li></ul>",
    "<p style='color:red'>Warning message</p>",

    # JavaScript代码（但无攻击）
    "var username = document.getElementById('name');",
    "function validateForm() { return true; }",
    "console.log('Debug: user logged in');",
    "let score = parseInt(input.value);",
    "const config = { timeout: 5000 };",
    "if (x > 10) { showMessage(); }",
    "array.forEach(item => process(item));",
    "fetch('/api/data').then(r => r.json());",
    "localStorage.setItem('theme', 'dark');",
    "window.location.href = '/dashboard';",

    # URL参数（但无攻击）
    "/search?q=python+tutorial&page=1",
    "/user/profile?id=12345&tab=settings",
    "/api/products?category=electronics&sort=price",
    "/login?redirect=/dashboard&remember=true",
    "/download?file=report.pdf&format=pdf",
    "https://example.com/page?name=John&age=25",
    "/filter?min=100&max=500&brand=apple",
    "/search?keyword=<best deals>&limit=10",
    "/comment?text=Great product!&rating=5",
    "/update?field=email&value=test@mail.com",

    # 编码字符（但无攻击）
    "Hello%20World%21",
    "user%40example.com",
    "search%3Fq%3Dtest",
    "path%2Fto%2Ffile",
    "name%3DJohn%26age%3D25",
    "data%3D%7B%22key%22%3A%22value%22%7D",

    # 特殊字符（但无攻击）
    "Hello <user>, welcome back!",
    "Price: $99.99 (20% off)",
    "Email: support@company.com",
    "Date: 2024/01/15 10:30:00",
    "Formula: a^2 + b^2 = c^2",
    "Path: C:\\Users\\Admin\\Documents",
    "Regex: ^[a-zA-Z0-9]+$",
    "Comment: <!-- Page footer -->",
    "String: 'Hello' + \"World\"",
    "Math: 5 > 3 && 10 < 20",
]

# 扩充到20000条
hard_normal = hard_normal_samples * 400
random.shuffle(hard_normal)
hard_normal = hard_normal[:20000]

# 重新创建数据集
data = []
for payload in xss_samples[:20000]:
    data.append({'payload': payload, 'label': 0})  # XSS
for sample in hard_normal:
    data.append({'payload': sample, 'label': 1})  # 正常

df = pd.DataFrame(data)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 划分
train_size = int(len(df) * 0.7)
train_df = df[:train_size]
test_df = df[train_size:]

# 保存
train_df.to_csv('data/train_v2.csv', index=False)
test_df.to_csv('data/test_v2.csv', index=False)

print("✅ 优化数据集创建完成！")
print(f"📊 训练集: {len(train_df)} | 测试集: {len(test_df)}")