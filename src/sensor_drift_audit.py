
from pathlib import Path
import pandas as pd
import numpy as np

# =========================================
# 1. 路径
# =========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "minute_data.csv"

TRAIN_PATH = ROOT / "data" / "processed" / "train_classwise_blocked.csv"

TEST_PATH = ROOT / "data" / "processed" / "test_classwise_blocked.csv"

OUTPUT_DIR = ROOT / "outputs" / "model_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = [
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138"
]

# =========================================
# 2. 读取数据
# =========================================

def read_csv(path):

    for encoding in ["utf-8-sig", "gbk", "utf-8"]:

        try:
            df = pd.read_csv(path, encoding=encoding)

            df.columns = [
                str(c).replace("\ufeff", "").strip()
                for c in df.columns
            ]

            return df

        except UnicodeDecodeError:
            continue

    raise ValueError(f"无法读取：{path}")


full = read_csv(DATA_PATH)
train = read_csv(TRAIN_PATH)
test = read_csv(TEST_PATH)

for df in [full, train, test]:

    for col in SENSORS + ["minutes", "class"]:

        if col not in df.columns:
            raise ValueError(f"缺少字段：{col}")

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

print("=" * 65)
print("FoodGuard——传感器时间漂移审计")
print("=" * 65)

print("\n完整数据规模：", full.shape)

print("训练数据规模：", train.shape)

print("测试数据规模：", test.shape)

# =========================================
# 3. 时间范围检查
# =========================================

print("\n========== 时间范围审计 ==========")

for name, df in [
    ("完整数据", full),
    ("训练集", train),
    ("测试集", test)
]:

    print(
        name,
        "时间范围：",
        df["minutes"].min(),
        "至",
        df["minutes"].max()
    )

    print(
        "时间点数量：",
        df["minutes"].nunique()
    )


# =========================================
# 4. 各品质训练测试时间范围
# =========================================

time_records = []

for name, df in [
    ("训练集", train),
    ("测试集", test)
]:

    for label, group in df.groupby("class"):

        time_records.append({

            "数据集": name,

            "品质": int(label),

            "样本数": len(group),

            "开始时间": group["minutes"].min(),

            "结束时间": group["minutes"].max(),

            "时间跨度": (
                group["minutes"].max()
                - group["minutes"].min()
            )

        })

time_df = pd.DataFrame(time_records)

print("\n========== 各品质时间范围 ==========")

print(time_df.to_string(index=False))

time_df.to_csv(
    OUTPUT_DIR / "sensor_drift_time_ranges.csv",
    index=False,
    encoding="utf-8-sig"
)


# =========================================
# 5. 按品质比较训练测试零值比例
# =========================================

zero_records = []

for label in sorted(full["class"].dropna().unique()):

    for sensor in SENSORS:

        for name, df in [
            ("训练集", train),
            ("测试集", test)
        ]:

            group = df[df["class"] == label]

            values = group[sensor]

            valid = values.notna()

            rate = (
                values[valid].eq(0).mean()
                if valid.any()
                else np.nan
            )

            zero_records.append({

                "品质": int(label),

                "传感器": sensor,

                "数据集": name,

                "样本数": len(group),

                "零值比例": rate

            })

zero_df = pd.DataFrame(zero_records)

print("\n========== 零值分布比较 ==========")

print(
    zero_df.pivot_table(
        index=["品质", "传感器"],
        columns="数据集",
        values="零值比例"
    ).round(4).to_string()
)

zero_df.to_csv(
    OUTPUT_DIR / "sensor_drift_zero_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)



# =========================================
# 6. 每种品质内部单独划分五个时间段
# =========================================

print("\n========== 品质内部时间漂移审计 ==========")

full = full.sort_values(
    ["class", "minutes"]
).reset_index(drop=True)

segment_names = [
    "第1段",
    "第2段",
    "第3段",
    "第4段",
    "第5段"
]

full["类内时间分段"] = ""

for label in sorted(full["class"].dropna().unique()):

    mask = full["class"] == label

    ranks = full.loc[mask, "minutes"].rank(
        method="first"
    )

    full.loc[mask, "类内时间分段"] = pd.qcut(
        ranks,
        q=5,
        labels=segment_names
    ).astype(str)

segment_records = []

for (label, segment), group in full.groupby(
    ["class", "类内时间分段"],
    observed=True
):

    for sensor in SENSORS:

        values = pd.to_numeric(
            group[sensor],
            errors="coerce"
        ).dropna()

        if len(values) == 0:
            continue

        segment_records.append({

            "品质": int(label),

            "时间分段": segment,

            "传感器": sensor,

            "样本数": len(values),

            "零值数量": int(values.eq(0).sum()),

            "零值比例": values.eq(0).mean(),

            "中位数": values.median(),

            "Q25": values.quantile(0.25),

            "Q75": values.quantile(0.75),

            "开始时间": group["minutes"].min(),

            "结束时间": group["minutes"].max()

        })

segment_df = pd.DataFrame(segment_records)

print("\n重点传感器时间变化：")

print(

    segment_df[
        segment_df["传感器"].isin([
            "Mq-4",
            "Mq-135",
            "Mq-138"
        ])
    ].round(4).to_string(index=False)

)

segment_df.to_csv(

    OUTPUT_DIR /
    "sensor_drift_within_class_segments.csv",

    index=False,

    encoding="utf-8-sig"

)

print("\n品质内部时间漂移分析完成！")


# =========================================
# 7. 完成
# =========================================

print("\n" + "=" * 65)

print("传感器时间漂移审计完成！")

print("\n结果目录：")
print(OUTPUT_DIR)

print("\n生成文件：")

print("1. sensor_drift_time_ranges.csv")

print("2. sensor_drift_zero_comparison.csv")

print("3. sensor_drift_time_segments.csv")

print("\n请重点检查MQ4、MQ135、MQ138。")
