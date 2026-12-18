
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================
# 1. 路径配置
# =====================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Beef quality 4 classes.csv"

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Temperature",
    "Humidity",
    "Mq-2",
    "Mq-3",
    "Mq-4",
    "Mq-5",
    "Mq-135",
    "Mq-136",
    "Mq-137",
    "Mq-138"
]

TARGET = "class"

print("=" * 60)
print("FoodGuard——未来预测数据结构审计")
print("=" * 60)

# =====================================
# 2. 读取原始数据
# =====================================

try:
    df = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig",
        low_memory=False
    )
except UnicodeDecodeError:
    df = pd.read_csv(
        DATA_PATH,
        encoding="gbk",
        low_memory=False
    )

df.columns = df.columns.astype(str).str.strip()

required = FEATURES + ["minutes", TARGET]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"缺少字段：{missing}")

print("\n原始数据规模：", df.shape)

# =====================================
# 3. 数值转换
# =====================================

for col in required + (["tvc"] if "tvc" in df.columns else []):
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(
    subset=["minutes", TARGET]
).copy()

df[TARGET] = df[TARGET].astype(int)

print("清洗后数据规模：", df.shape)

# =====================================
# 4. 检查每分钟标签是否一致
# =====================================

label_counts = (
    df.groupby("minutes")[TARGET]
    .nunique()
)

conflicts = label_counts[label_counts > 1]

print("\n【每分钟品质标签检查】")
print("时间点总数：", len(label_counts))
print("存在多个品质标签的时间点：", len(conflicts))

if len(conflicts) > 0:
    print(conflicts.head(20))
    raise ValueError("存在标签冲突，暂停聚合")

# =====================================
# 5. 检查时间连续性
# =====================================

minute_values = sorted(df["minutes"].unique())

minute_diff = pd.Series(
    minute_values
).diff().dropna()

print("\n【时间连续性检查】")
print("最早时间：", min(minute_values))
print("最晚时间：", max(minute_values))
print("时间点数量：", len(minute_values))
print("最小时间间隔：", minute_diff.min())
print("最大时间间隔：", minute_diff.max())

if np.allclose(minute_values, np.round(minute_values)):
    expected = set(
        range(
            int(min(minute_values)),
            int(max(minute_values)) + 1
        )
    )

    actual = set(
        int(x) for x in minute_values
    )

    missing_minutes = sorted(expected - actual)

    print("缺失时间点数量：", len(missing_minutes))
    print("缺失时间点示例：", missing_minutes[:20])

# =====================================
# 6. 检查每分钟采样数量
# =====================================

sample_counts = df.groupby("minutes").size()

print("\n【每分钟样本数量】")
print("最少：", sample_counts.min())
print("最多：", sample_counts.max())
print("平均：", round(sample_counts.mean(), 3))
print("中位数：", sample_counts.median())

# =====================================
# 7. 检查品质类别时间区间
# =====================================

minute_labels = (
    df.groupby("minutes")[TARGET]
    .first()
    .sort_index()
)

change = minute_labels.ne(
    minute_labels.shift()
)

segments = minute_labels[change].reset_index()

segments.columns = [
    "start_minute",
    "class"
]

segments["end_minute"] = (
    segments["start_minute"].shift(-1) - 1
)

segments.loc[
    segments.index[-1],
    "end_minute"
] = minute_labels.index.max()

print("\n【品质类别时间区间】")
print(segments.to_string(index=False))

# =====================================
# 8. 传感器零值检查
# =====================================

print("\n【传感器零值检查】")

for col in FEATURES:

    zeros = (df[col] == 0).sum()

    ratio = zeros / len(df) * 100

    print(
        f"{col:12s} "
        f"零值数量：{zeros:5d} "
        f"占比：{ratio:.2f}%"
    )

# =====================================
# 9. 传感器变化情况
# =====================================

print("\n【传感器变化检查】")

for col in FEATURES:

    print(
        f"{col:12s} "
        f"不同数值数量：{df[col].nunique()} "
        f"标准差：{df[col].std():.4f}"
    )

# =====================================
# 10. 按分钟聚合
# =====================================

agg_rules = {
    col: "median"
    for col in FEATURES
}

agg_rules[TARGET] = "first"

if "tvc" in df.columns:
    agg_rules["tvc"] = "median"

minute_df = (
    df.groupby("minutes")
    .agg(agg_rules)
    .reset_index()
    .sort_values("minutes")
    .reset_index(drop=True)
)

print("\n【分钟级数据集】")
print("聚合前：", len(df))
print("聚合后：", len(minute_df))

print("\n分钟级品质分布：")
print(
    minute_df[TARGET]
    .value_counts()
    .sort_index()
)

# =====================================
# 11. 保存新数据
# =====================================

save_path = OUTPUT_DIR / "minute_data.csv"

minute_df.to_csv(
    save_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n分钟级数据已保存：")
print(save_path)

print("\n数据审计完成！")

