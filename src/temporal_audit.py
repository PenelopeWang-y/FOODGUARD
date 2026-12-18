
from pathlib import Path
import pandas as pd

# 读取真实数据
file_path = Path("data/raw/Beef quality 4 classes.csv")
df = pd.read_csv(file_path, encoding="utf-8-sig")

# 清理字段名称
df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

# 转换数据类型
for col in ["minutes", "sl no", "class", "tvc"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 按时间和样本编号排序
df = df.sort_values(
    ["minutes", "sl no"],
    kind="stable"
).reset_index(drop=True)

print("=" * 60)
print("食品品质诊断智能体——时间序列分析")
print("=" * 60)

# 1. 各品质等级的时间范围
print("\n【1. 各品质等级时间分布】")

result = df.groupby("class").agg(
    样本数=("minutes", "size"),
    最早时间=("minutes", "min"),
    最晚时间=("minutes", "max"),
    时间点数量=("minutes", "nunique")
)

print(result.to_string())

# 2. 每分钟有多少条记录
print("\n【2. 每分钟样本数量】")

minute_counts = df.groupby("minutes").size()

print(minute_counts.describe())
print("每分钟样本数前20项：")
print(minute_counts.head(20).to_string())

# 3. 检查同一分钟是否存在多个品质标签
print("\n【3. 同一分钟的品质标签检查】")

class_per_minute = df.groupby("minutes")["class"].nunique()

print(
    "包含多个品质等级的时间点数量：",
    (class_per_minute > 1).sum()
)

# 4. 按时间点进行80%/20%试划分
print("\n【4. 时间顺序80%/20%试划分】")

unique_minutes = sorted(df["minutes"].dropna().unique())

split_index = int(len(unique_minutes) * 0.8)

train_minutes = unique_minutes[:split_index]
test_minutes = unique_minutes[split_index:]

train_df = df[df["minutes"].isin(train_minutes)]
test_df = df[df["minutes"].isin(test_minutes)]

print("总时间点：", len(unique_minutes))
print("训练时间点：", len(train_minutes))
print("测试时间点：", len(test_minutes))

print("训练集时间范围：",
      train_minutes[0], "-", train_minutes[-1])

print("测试集时间范围：",
      test_minutes[0], "-", test_minutes[-1])

print("训练集样本数：", len(train_df))
print("测试集样本数：", len(test_df))

print("\n训练集品质分布：")
print(train_df["class"].value_counts().sort_index())

print("\n测试集品质分布：")
print(test_df["class"].value_counts().sort_index())

# 5. 检查传感器零值
print("\n【5. 传感器零值检查】")

sensor_cols = [
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138"
]

for col in sensor_cols:
    zero_count = (df[col] == 0).sum()
    print(f"{col}: {zero_count} 条零值")

print("\n时间序列分析完成！")
print("注意：本程序仅进行试划分，不保存或修改原始数据。")
