
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

# =====================================
# 1. 路径配置
# =====================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "minute_data.csv"

OUTPUT_DIR = ROOT / "data" / "processed" / "forecast"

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

HORIZONS = [10, 30, 60]

WINDOW_SIZE = 10

print("=" * 60)
print("FoodGuard——未来品质预测数据集构建")
print("=" * 60)

# =====================================
# 2. 读取分钟级数据
# =====================================

df = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig"
)

df = df.sort_values("minutes").reset_index(drop=True)

required = FEATURES + ["minutes", "class"]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"缺少字段：{missing}")

# 检查时间间隔
if not np.all(np.diff(df["minutes"].values) == 1):
    raise ValueError("时间轴不连续，停止构建预测数据集")

print("\n分钟级数据规模：", df.shape)

# =====================================
# 3. 检查传感器缺失值
# =====================================

if df[FEATURES].isna().any().any():
    raise ValueError(
        "传感器存在缺失值，请先检查处理"
    )

# 检查数据类型
for col in FEATURES + ["minutes", "class"]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# 检查必要字段缺失
if df[FEATURES + ["minutes", "class"]].isna().any().any():
    raise ValueError("发现缺失值或非法数据")

# 检查品质类别
valid_classes = {1, 2, 3, 4}

if set(df["class"].unique()) != valid_classes:
    raise ValueError("品质类别不完整或存在非法类别")

df["class"] = df["class"].astype(int)

# 检查时间是否重复
if df["minutes"].duplicated().any():
    raise ValueError("发现重复分钟记录")
# =====================================
# 4. 构建历史窗口
# =====================================

print("\n开始构建历史窗口...")

for lag in range(WINDOW_SIZE - 1, -1, -1):

    for feature in FEATURES:

        col_name = f"{feature}_lag{lag}"

        df[col_name] = df[feature].shift(lag)

# =====================================
# 5. 构建未来预测数据集
# =====================================

for horizon in HORIZONS:

    print("\n" + "=" * 50)
    print(f"构建未来 {horizon} 分钟预测数据")

    result = pd.DataFrame()

    # 当前时间
    result["minutes"] = df["minutes"]

    # 当前品质：仅用于持续性基线
    result["current_class"] = df["class"]

    # 未来真实品质
    result["target_class"] = (
        df["class"].shift(-horizon)
    )

    # 未来对应时间
    result["target_minute"] = (
        df["minutes"].shift(-horizon)
    )

    # 历史传感器特征
    for lag in range(WINDOW_SIZE - 1, -1, -1):

        for feature in FEATURES:

            col_name = f"{feature}_lag{lag}"

            result[col_name] = df[col_name]

    # 删除历史窗口不足及未来标签不存在的数据
    result = result.dropna().copy()

    result["target_class"] = (
        result["target_class"].astype(int)
    )

    result["current_class"] = (
        result["current_class"].astype(int)
    )

    # 验证预测时间跨度
    assert np.all(
        result["target_minute"] - result["minutes"]
        == horizon
    )

    # 保存数据集
    save_path = (
        OUTPUT_DIR /
        f"forecast_{horizon}min.csv"
    )

    result.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig"
    )

    # =================================
    # 6. 统计预测标签
    # =================================

    print("有效样本数量：", len(result))

    print("\n未来品质分布：")

    print(
        result["target_class"]
        .value_counts()
        .sort_index()
    )

    # =================================
    # 7. 持续性预测基线
    # =================================

    y_true = result["target_class"]

    y_pred = result["current_class"]

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_acc = balanced_accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=[1, 2, 3, 4],
        average="macro",
        zero_division=0
    )

    print("\n持续性预测基线：")

    print(f"Accuracy: {accuracy:.4f}")

    print(
        f"Balanced Accuracy: {balanced_acc:.4f}"
    )

    print(f"Macro F1: {macro_f1:.4f}")

    # 统计品质变化样本
    changed = (
        result["current_class"]
        != result["target_class"]
    ).sum()

    print("\n未来品质发生变化的样本：", changed)

    print("数据保存位置：", save_path)

print("\n所有预测数据集构建完成！")
