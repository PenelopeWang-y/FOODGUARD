
from pathlib import Path
import pandas as pd

# =========================
# 1. 读取真实数据
# =========================

RAW_PATH = Path("data/raw/Beef quality 4 classes.csv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")

# 清理字段名称
df.columns = [
    str(c).replace("\ufeff", "").strip()
    for c in df.columns
]

# 检查必要字段
sensor_cols = [
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138"
]

required_cols = [
    "sl no", "minutes", "class", "tvc",
    "Temperature", "Humidity"
] + sensor_cols

missing_cols = set(required_cols) - set(df.columns)

if missing_cols:
    raise ValueError(f"缺少必要字段：{missing_cols}")

# 转换数据类型
for col in required_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[required_cols].isnull().any().any():
    raise ValueError("必要字段存在缺失或无法转换的值，请先检查原始数据。")

df["class"] = df["class"].astype(int)

# 按时间排序
df = df.sort_values(
    ["minutes", "sl no"],
    kind="stable"
).reset_index(drop=True)

print("=" * 60)
print("食品品质诊断智能体——数据划分")
print("=" * 60)

# =========================
# 2. 检查每分钟品质标签
# =========================

minute_class_count = df.groupby("minutes")["class"].nunique()

if (minute_class_count > 1).any():
    raise ValueError("发现同一分钟包含多个品质标签，暂停划分。")

# =========================
# 3. 方案A：各品质阶段内时间块划分
# =========================

train_parts = []
test_parts = []

print("\n【方案A：分阶段时间块划分】")

for quality, group in df.groupby("class", sort=True):

    times = sorted(group["minutes"].unique())

    split_index = int(len(times) * 0.8)

    train_times = times[:split_index]
    test_times = times[split_index:]

    train_group = group[group["minutes"].isin(train_times)]
    test_group = group[group["minutes"].isin(test_times)]

    train_parts.append(train_group)
    test_parts.append(test_group)

    print(f"\n品质等级：{quality}")
    print(f"总时间点：{len(times)}")
    print(f"训练时间：{train_times[0]} - {train_times[-1]}")
    print(f"测试时间：{test_times[0]} - {test_times[-1]}")
    print(f"训练样本：{len(train_group)}")
    print(f"测试样本：{len(test_group)}")

train_df = pd.concat(train_parts)
test_df = pd.concat(test_parts)

train_df = train_df.sort_values(
    ["minutes", "sl no"]
).reset_index(drop=True)

test_df = test_df.sort_values(
    ["minutes", "sl no"]
).reset_index(drop=True)

# 确保同一分钟不会同时出现在训练和测试中
assert set(train_df["minutes"]).isdisjoint(
    set(test_df["minutes"])
)

# 确保四类都在训练和测试中
assert set(train_df["class"].unique()) == {1, 2, 3, 4}
assert set(test_df["class"].unique()) == {1, 2, 3, 4}

train_df.to_csv(
    OUTPUT_DIR / "train_classwise_blocked.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    OUTPUT_DIR / "test_classwise_blocked.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n方案A训练集样本数：", len(train_df))
print("方案A测试集样本数：", len(test_df))

print("\n方案A训练集品质分布：")
print(train_df["class"].value_counts().sort_index())

print("\n方案A测试集品质分布：")
print(test_df["class"].value_counts().sort_index())

# =========================
# 4. 方案B：全局时间顺序划分
# =========================

print("\n【方案B：全局时间顺序划分】")

all_times = sorted(df["minutes"].unique())

split_index = int(len(all_times) * 0.8)

train_times = all_times[:split_index]
test_times = all_times[split_index:]

global_train = df[df["minutes"].isin(train_times)]
global_test = df[df["minutes"].isin(test_times)]

global_train.to_csv(
    OUTPUT_DIR / "train_global_chronological.csv",
    index=False,
    encoding="utf-8-sig"
)

global_test.to_csv(
    OUTPUT_DIR / "test_global_chronological.csv",
    index=False,
    encoding="utf-8-sig"
)

print("全局训练样本：", len(global_train))
print("全局测试样本：", len(global_test))

print("\n全局训练集品质分布：")
print(global_train["class"].value_counts().sort_index())

print("\n全局测试集品质分布：")
print(global_test["class"].value_counts().sort_index())

# =========================
# 5. 传感器零值比例分析
# =========================

print("\n【传感器零值比例】")

zero_rate = (
    df[sensor_cols]
    .eq(0)
    .groupby(df["class"])
    .mean() * 100
)

print(zero_rate.round(2).to_string())

# =========================
# 6. 保存说明文件
# =========================

summary = f"""
食品品质诊断智能体——数据划分记录

原始样本数：{len(df)}
原始时间点数：{df['minutes'].nunique()}

方案A：各品质阶段内时间块划分
训练样本：{len(train_df)}
测试样本：{len(test_df)}

训练集品质分布：
{train_df['class'].value_counts().sort_index().to_string()}

测试集品质分布：
{test_df['class'].value_counts().sort_index().to_string()}

方案B：全局时间顺序划分
训练样本：{len(global_train)}
测试样本：{len(global_test)}

全局测试集品质分布：
{global_test['class'].value_counts().sort_index().to_string()}

注意：
方案A用于四分类模型的分阶段时间块评价。
方案B用于末端时间阶段的未来数据评价。
两种方案不能混合计算指标。
"""

(OUTPUT_DIR / "split_summary.txt").write_text(
    summary,
    encoding="utf-8"
)

print("\n所有数据划分文件已保存到 data/processed/")
print("数据划分完成！")
