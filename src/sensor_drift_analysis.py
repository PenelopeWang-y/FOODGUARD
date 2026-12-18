
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, wasserstein_distance


# =====================================================
# FoodGuard——传感器分布漂移定量分析
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "minute_data.csv"

OUTPUT_DIR = ROOT / "outputs" / "sensor_drift"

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

LABELS = {
    1: "优",
    2: "良",
    3: "合格",
    4: "变质"
}

RANDOM_STATE = 42


# =====================================================
# 1. 读取数据并复现原有划分
# =====================================================

print("=" * 65)
print("FoodGuard——传感器分布漂移定量实验")
print("=" * 65)

df = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig"
)

df = df.sort_values("minutes").reset_index(drop=True)

for col in FEATURES + ["class", "minutes"]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

if df[FEATURES + ["class"]].isna().any().any():
    raise ValueError("发现传感器或品质标签缺失，请先检查数据")

# 注意：这里沿用你之前的方案A：
# 在每个品质类别内部按时间顺序进行8:2划分
train_parts = []
test_parts = []

for quality in sorted(df["class"].unique()):

    group = (
        df[df["class"] == quality]
        .sort_values("minutes")
        .reset_index(drop=True)
    )

    split = int(len(group) * 0.8)

    train_parts.append(group.iloc[:split])
    test_parts.append(group.iloc[split:])

train_df = pd.concat(
    train_parts,
    ignore_index=True
)

test_df = pd.concat(
    test_parts,
    ignore_index=True
)

print("\n训练集规模：", len(train_df))
print("测试集规模：", len(test_df))

print("\n训练集品质分布：")
print(train_df["class"].value_counts().sort_index())

print("\n测试集品质分布：")
print(test_df["class"].value_counts().sort_index())


# =====================================================
# 2. PSI计算函数
# =====================================================

def calculate_psi(expected, actual, bins=10):
    """
    零值独立分箱的PSI计算。

    1. 将零值作为独立类别
    2. 对非零读数使用训练集分位数分箱
    3. 使用平滑处理，避免零频数导致数值异常
    """

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return np.nan

    # 零值与非零值分离
    expected_zero = expected[expected == 0]
    actual_zero = actual[actual == 0]

    expected_nonzero = expected[expected != 0]
    actual_nonzero = actual[actual != 0]

    # 仅根据训练集非零读数确定分箱边界
    if len(expected_nonzero) >= 2:

        quantiles = np.linspace(0, 1, bins + 1)

        cuts = np.quantile(
            expected_nonzero,
            quantiles
        )

        internal_cuts = np.unique(
            cuts[1:-1]
        )

    else:
        internal_cuts = np.array([])

    edges = np.concatenate([
        [-np.inf],
        internal_cuts,
        [np.inf]
    ])

    # 计算非零读数的分箱数量
    expected_hist, _ = np.histogram(
        expected_nonzero,
        bins=edges
    )

    actual_hist, _ = np.histogram(
        actual_nonzero,
        bins=edges
    )

    # 第一个类别专门记录零值
    expected_counts = np.concatenate([
        [len(expected_zero)],
        expected_hist
    ])

    actual_counts = np.concatenate([
        [len(actual_zero)],
        actual_hist
    ])

    # 拉普拉斯平滑
    eps = 0.5

    k = len(expected_counts)

    expected_pct = (
        expected_counts + eps
    ) / (
        len(expected) + eps * k
    )

    actual_pct = (
        actual_counts + eps
    ) / (
        len(actual) + eps * k
    )

    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

    return float(psi)

 

# =====================================================
# 3. 漂移程度解释
# =====================================================

def psi_level(value):

    if pd.isna(value):
        return "无法判断"

    if value < 0.1:
        return "轻微漂移"

    elif value < 0.25:
        return "中等漂移"

    else:
        return "明显漂移"


# =====================================================
# 4. 同品质训练集与测试集比较
# =====================================================

results = []

print("\n开始逐类别分析传感器分布...")

for quality in sorted(df["class"].unique()):

    train_group = train_df[
        train_df["class"] == quality
    ]

    test_group = test_df[
        test_df["class"] == quality
    ]

    print("\n" + "=" * 55)
    print(f"品质类别：{LABELS[int(quality)]}")
    print("=" * 55)

    for sensor in FEATURES:

        train_values = pd.to_numeric(
            train_group[sensor],
            errors="coerce"
        ).dropna().to_numpy(dtype=float)

        test_values = pd.to_numeric(
            test_group[sensor],
            errors="coerce"
        ).dropna().to_numpy(dtype=float)

        if len(train_values) < 2 or len(test_values) < 2:
            continue

        # KS检验
        ks_stat, ks_p = ks_2samp(
            train_values,
            test_values
        )

        # Wasserstein距离
        wasserstein = wasserstein_distance(
            train_values,
            test_values
        )

        # PSI
        psi = calculate_psi(
            train_values,
            test_values
        )

        # 零值比例
        train_zero = np.mean(
            train_values == 0
        )

        test_zero = np.mean(
            test_values == 0
        )

        zero_diff = (
            test_zero - train_zero
        )

        # 中位数
        train_median = np.median(train_values)
        test_median = np.median(test_values)

        median_diff = (
            test_median - train_median
        )

        if abs(train_median) > 1e-12:

            median_change_pct = (
                median_diff / abs(train_median) * 100
            )

        else:

            median_change_pct = np.nan

        # 四分位距
        train_q25, train_q75 = np.percentile(
            train_values,
            [25, 75]
        )

        test_q25, test_q75 = np.percentile(
            test_values,
            [25, 75]
        )

        train_iqr = train_q75 - train_q25
        test_iqr = test_q75 - test_q25

        # 归一化Wasserstein距离
        if train_iqr > 1e-12:

            wasserstein_norm = (
                wasserstein / train_iqr
            )

        else:

            wasserstein_norm = np.nan

        result = {

            "品质": LABELS[int(quality)],

            "品质编码": int(quality),

            "传感器": sensor,

            "训练样本数": len(train_values),

            "测试样本数": len(test_values),

            "KS统计量": ks_stat,

            "KS_P值": ks_p,

            "KS是否显著": ks_p < 0.05,

            "PSI": psi,

            "PSI漂移等级": psi_level(psi),

            "Wasserstein距离": wasserstein,

            "归一化Wasserstein": wasserstein_norm,

            "训练零值比例": train_zero,

            "测试零值比例": test_zero,

            "零值比例变化": zero_diff,

            "训练中位数": train_median,

            "测试中位数": test_median,

            "中位数变化": median_diff,

            "中位数变化百分比": median_change_pct,

            "训练IQR": train_iqr,

            "测试IQR": test_iqr,

            "IQR变化": test_iqr - train_iqr
        }

        results.append(result)

        print(
            f"{sensor:<12}"
            f"PSI={psi:.4f}  "
            f"KS={ks_stat:.4f}  "
            f"零值变化={zero_diff:.4f}"
        )


# =====================================================
# 5. 生成详细结果表
# =====================================================

result_df = pd.DataFrame(results)

result_path = (
    OUTPUT_DIR /
    "sensor_drift_by_class.csv"
)

result_df.to_csv(
    result_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n详细漂移分析结果已保存：")
print(result_path)


# =====================================================
# 6. 传感器综合稳定性分析
# =====================================================

summary = (
    result_df.groupby("传感器")
    .agg(
        平均PSI=("PSI", "mean"),

        最大PSI=("PSI", "max"),

        平均KS统计量=("KS统计量", "mean"),

        平均Wasserstein=("归一化Wasserstein", "mean"),

        平均零值变化=("零值比例变化", "mean"),

        最大零值变化=(
            "零值比例变化",
            lambda x: x.abs().max()
        ),

        平均中位数变化百分比=(
            "中位数变化百分比",
            "mean"
        )
    )
    .reset_index()
)

summary["综合漂移等级"] = (
    summary["平均PSI"].apply(psi_level)
)

summary = summary.sort_values(
    "平均PSI",
    ascending=False
)

summary_path = (
    OUTPUT_DIR /
    "sensor_drift_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 7. 输出最终报告
# =====================================================

print("\n" + "=" * 65)
print("传感器综合稳定性排名")
print("=" * 65)

print(
    summary.to_string(index=False)
)

print("\n" + "=" * 65)
print("各品质漂移情况")
print("=" * 65)

print(
    result_df[
        [
            "品质",
            "传感器",
            "PSI",
            "KS统计量",
            "KS_P值",
            "零值比例变化",
            "归一化Wasserstein"
        ]
    ].to_string(index=False)
)

print("\n实验完成！")

print("\n结果保存目录：")
print(OUTPUT_DIR)

print("\n生成文件：")
print("1. sensor_drift_by_class.csv")
print("2. sensor_drift_summary.csv")
