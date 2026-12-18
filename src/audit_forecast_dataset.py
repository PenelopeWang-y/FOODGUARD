
from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==============================
# 1. 路径
# ==============================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "forecast"

OUTPUT_DIR = ROOT / "outputs" / "forecast_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [10, 30, 60]

LABELS = [1, 2, 3, 4]

NAMES = ["1-优", "2-良", "3-合格", "4-变质"]

reports = []

print("=" * 65)
print("FoodGuard——未来预测数据集质量审计")
print("=" * 65)

# ==============================
# 2. 逐个检查预测数据集
# ==============================

for horizon in HORIZONS:

    print("\n" + "=" * 55)
    print(f"未来 {horizon} 分钟预测数据审计")
    print("=" * 55)

    path = DATA_DIR / f"forecast_{horizon}min.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = [
        "minutes",
        "target_minute",
        "current_class",
        "target_class"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"缺少字段：{missing}")

    # ==========================
    # 3. 时间跨度检查
    # ==========================

    actual_gap = (
        df["target_minute"] - df["minutes"]
    )

    print("\n样本总数：", len(df))

    print("时间跨度检查：")

    print(actual_gap.value_counts().to_dict())

    assert (actual_gap == horizon).all()

    # ==========================
    # 4. 缺失值检查
    # ==========================

    print("\n缺失值数量：")

    print(df.isna().sum().sum())

    # ==========================
    # 5. 未来品质分布
    # ==========================

    print("\n未来品质等级分布：")

    print(
        df["target_class"]
        .value_counts()
        .sort_index()
    )

    print("\n未来品质等级比例：")

    print(
        df["target_class"]
        .value_counts(normalize=True)
        .sort_index()
        .round(4)
    )

    # ==========================
    # 6. 当前品质与未来品质转换矩阵
    # ==========================

    transition = pd.crosstab(
        df["current_class"],
        df["target_class"]
    ).reindex(
        index=LABELS,
        columns=LABELS,
        fill_value=0
    )

    print("\n当前品质 -> 未来品质转换矩阵：")

    print(transition)

    # ==========================
    # 7. 持续性预测
    # ==========================

    y_true = df["target_class"]

    y_pred = df["current_class"]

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
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    changed = (
        y_true != y_pred
    ).sum()

    print("\n持续性预测评价：")

    print(f"Accuracy: {accuracy:.4f}")

    print(
        f"Balanced Accuracy: {balanced_acc:.4f}"
    )

    print(f"Macro F1: {macro_f1:.4f}")

    print("品质发生变化的样本数：", changed)

    # ==========================
    # 8. 详细评价
    # ==========================

    print("\n分类报告：")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            target_names=NAMES,
            zero_division=0
        )
    )

    print("\n混淆矩阵：")

    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS
        )
    )

    reports.append({
        "预测周期": horizon,
        "样本数": len(df),
        "品质变化样本数": changed,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_acc,
        "Macro F1": macro_f1
    })

# ==============================
# 9. 汇总结果
# ==============================

summary = pd.DataFrame(reports)

print("\n" + "=" * 65)
print("三个预测周期综合比较")
print("=" * 65)

print(summary.to_string(index=False))

summary.to_csv(
    OUTPUT_DIR / "baseline_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n审计完成！")

print("结果保存位置：", OUTPUT_DIR)
