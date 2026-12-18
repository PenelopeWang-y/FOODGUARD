
from pathlib import Path
import pandas as pd

# 原始数据路径
file_path = Path("data/raw/Beef quality 4 classes.csv")

# 输出目录
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(file_path, encoding="utf-8-sig")

df.columns = [
    str(c).replace("\ufeff", "").strip()
    for c in df.columns
]

sensor_cols = [
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138"
]

for col in sensor_cols + ["minutes", "class", "sl no"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("=" * 65)
print("食品品质诊断智能体——传感器零值专项诊断")
print("=" * 65)

# 1. 按品质等级统计零值数量和比例
print("\n【1. 各品质等级传感器零值比例】")

class_counts = df.groupby("class").size()

zero_counts = df.groupby("class")[sensor_cols].agg(
    lambda x: (x == 0).sum()
)

zero_rates = zero_counts.div(class_counts, axis=0) * 100

print(zero_rates.round(2).to_string())

zero_rates.to_csv(
    output_dir / "sensor_zero_by_class.csv",
    encoding="utf-8-sig"
)

# 2. 按分钟统计每个传感器的零值比例
print("\n【2. 每分钟传感器零值比例】")

minute_zero = df.groupby("minutes")[sensor_cols].agg(
    lambda x: (x == 0).mean() * 100
)

minute_zero.to_csv(
    output_dir / "sensor_zero_by_minute.csv",
    encoding="utf-8-sig"
)

# 3. 统计零值出现在哪些时间段
print("\n【3. 各传感器零值时间点数量】")

for col in sensor_cols:

    rates = minute_zero[col]

    all_zero = (rates == 100).sum()
    partial_zero = ((rates > 0) & (rates < 100)).sum()
    no_zero = (rates == 0).sum()

    print(f"\n{col}")
    print("全部样本为零的分钟数：", all_zero)
    print("部分样本为零的分钟数：", partial_zero)
    print("没有零值的分钟数：", no_zero)

# 4. 找出零值比例最高的时间点
print("\n【4. 零值比例最高的时间点】")

for col in ["Mq-4", "Mq-135", "Mq-138"]:

    print(f"\n{col}：")

    top = minute_zero[col].sort_values(
        ascending=False
    ).head(10)

    print(top.to_string())

# 5. 查看代表性原始记录
print("\n【5. 代表性原始记录】")

for col in ["Mq-4", "Mq-135", "Mq-138"]:

    print(f"\n{col}零值记录：")

    zero_rows = df[df[col] == 0][
        ["sl no", "minutes", "class", col]
    ].head(5)

    print(zero_rows.to_string(index=False))

print("\n零值专项诊断完成！")
print("分析报告已保存到 data/processed/")
