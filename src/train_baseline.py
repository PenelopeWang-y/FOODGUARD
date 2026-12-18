
"""
FoodGuard 食品品质诊断智能体
第一版：真实数据四分类诊断模型

数据：牛肉电子鼻数据
粒度：分钟级数据
模型：Random Forest
划分：每个类别内部按时间顺序 70% / 15% / 15%
"""
from sklearn.model_selection import StratifiedGroupKFold
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==================================================
# 1. 项目路径
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = ROOT / "outputs" / "baseline"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. 特征和标签
# ==================================================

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

TIME_COL = "minutes"

LABELS = [1, 2, 3, 4]

CLASS_NAMES = [
    "1-优",
    "2-良",
    "3-合格",
    "4-变质"
]


# ==================================================
# 3. 读取CSV
# ==================================================

def read_csv_safely(path):

    try:
        return pd.read_csv(
            path,
            encoding="utf-8-sig",
            low_memory=False
        )

    except UnicodeDecodeError:

        return pd.read_csv(
            path,
            encoding="gbk",
            low_memory=False
        )


print("=" * 65)
print("FoodGuard 食品品质诊断模型训练")
print("=" * 65)


# ==================================================
# 4. 优先读取分钟级数据
# ==================================================

minute_files = sorted(
    PROCESSED_DIR.rglob("minute_data.csv")
) if PROCESSED_DIR.exists() else []

if minute_files:

    DATA_PATH = minute_files[0]

    df = read_csv_safely(DATA_PATH)

    print("\n数据来源：分钟级聚合数据")

else:

    raw_files = list(
        RAW_DIR.rglob("Beef quality 4 classes.csv")
    )

    if not raw_files:

        raise FileNotFoundError(
            "找不到原始数据或分钟级数据！"
        )

    DATA_PATH = raw_files[0]

    raw_df = read_csv_safely(DATA_PATH)

    print("\n数据来源：原始数据，开始进行分钟级聚合")

    raw_df.columns = (
        raw_df.columns.astype(str).str.strip()
    )

    required = FEATURES + [TIME_COL, TARGET]

    missing = [
        col for col in required
        if col not in raw_df.columns
    ]

    if missing:
        raise ValueError(
            f"原始数据缺少字段：{missing}"
        )

    for col in required:
        raw_df[col] = pd.to_numeric(
            raw_df[col],
            errors="coerce"
        )

    raw_df = raw_df.dropna(
        subset=[TIME_COL, TARGET]
    ).copy()

    # 检查同一分钟是否出现多个品质标签

    class_counts = (
        raw_df.groupby(TIME_COL)[TARGET].nunique()
    )

    if (class_counts > 1).any():

        raise ValueError(
            "同一分钟出现多个品质类别，请先检查原始数据！"
        )

    # 每分钟取中位数
    # class 使用 first，因为已检查同一分钟标签一致

    agg_rules = {
        col: "median"
        for col in FEATURES
    }

    agg_rules[TARGET] = "first"

    if "tvc" in raw_df.columns:

        raw_df["tvc"] = pd.to_numeric(
            raw_df["tvc"],
            errors="coerce"
        )

        agg_rules["tvc"] = "median"

    df = (
        raw_df.groupby(TIME_COL)
        .agg(agg_rules)
        .reset_index()
    )


print("\n数据文件：", DATA_PATH)


# ==================================================
# 5. 数据清洗
# ==================================================

df.columns = df.columns.astype(str).str.strip()

required = FEATURES + [TIME_COL, TARGET]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:

    raise ValueError(
        f"分钟级数据缺少字段：{missing}"
    )

for col in required:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(
    subset=[TIME_COL, TARGET]
).copy()

df[TIME_COL] = df[TIME_COL].astype(int)

df[TARGET] = df[TARGET].astype(int)

df = df.sort_values(TIME_COL).reset_index(drop=True)

# 确保每分钟只有一条记录

if df[TIME_COL].duplicated().any():

    raise ValueError(
        "分钟级数据存在重复时间点，请检查聚合结果！"
    )

# 检查四个类别是否齐全

actual_labels = sorted(df[TARGET].unique().tolist())

if actual_labels != LABELS:

    raise ValueError(
        f"品质类别异常，实际类别为：{actual_labels}"
    )


print("\n" + "=" * 60)
print("数据集检查")
print("=" * 60)

print("数据规模：", df.shape)

print("时间范围：",
      df[TIME_COL].min(),
      "-",
      df[TIME_COL].max())

print("\n品质类别分布：")

print(
    df[TARGET].value_counts().sort_index()
)

# 不将 minutes、sl no、tvc 放入模型特征
# 保留传感器零值
# 缺失值交给模型Pipeline处理



# ==================================================
# 6. 按10分钟时间块进行分组划分
# ==================================================

# 每10分钟作为一个独立时间块
# 同一时间块内的数据不能跨越训练集、验证集和测试集

X_all = df[FEATURES]

y_all = df[TARGET].values

groups = (
    (df[TIME_COL] - 1) // 10
).values

# 第一层：80%训练验证候选集，20%测试集
outer_split = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_val_idx, test_idx = next(
    outer_split.split(
        X_all,
        y_all,
        groups
    )
)

# 第二层：从训练验证候选集中划分验证集
inner_split = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=43
)

train_rel_idx, val_rel_idx = next(
    inner_split.split(
        X_all.iloc[train_val_idx],
        y_all[train_val_idx],
        groups[train_val_idx]
    )
)

train_idx = train_val_idx[train_rel_idx]

val_idx = train_val_idx[val_rel_idx]

# 生成三个数据集
train_df = df.iloc[train_idx].copy()

val_df = df.iloc[val_idx].copy()

test_df = df.iloc[test_idx].copy()

# 检查时间块是否发生交叉
train_groups = set(groups[train_idx])

val_groups = set(groups[val_idx])

test_groups = set(groups[test_idx])

assert train_groups.isdisjoint(val_groups)

assert train_groups.isdisjoint(test_groups)

assert val_groups.isdisjoint(test_groups)

# 检查时间块划分结果
print("\n" + "=" * 60)
print("10分钟时间块分组划分结果")
print("=" * 60)

for name, part in [
    ("训练集", train_df),
    ("验证集", val_df),
    ("测试集", test_df)
]:

    print(f"\n{name}样本数：{len(part)}")

    print("类别分布：")

    print(
        part[TARGET].value_counts().sort_index()
    )

    print(
        "时间范围：",
        part[TIME_COL].min(),
        "-",
        part[TIME_COL].max()
    )

    print(
        "时间块数量：",
        len(
            set(
                ((part[TIME_COL] - 1) // 10).values
            )
        )
    )

print("\n时间块交叉检查通过！")
print("=" * 60)


for name, part in [
    ("训练集", train_df),
    ("验证集", val_df),
    ("测试集", test_df)
]:

    print(f"\n{name}样本数：{len(part)}")

    print(
        part[TARGET].value_counts().sort_index()
    )


# ==================================================
# 7. 准备训练数据
# ==================================================

X_train = train_df[FEATURES]

y_train = train_df[TARGET]

X_val = val_df[FEATURES]

y_val = val_df[TARGET]

X_test = test_df[FEATURES]

y_test = test_df[TARGET]


# ==================================================
# 8. 建立随机森林模型
# ==================================================

model = Pipeline([

    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "classifier",
        RandomForestClassifier(

            n_estimators=300,

            max_depth=None,

            min_samples_leaf=2,

            class_weight="balanced",

            random_state=42,

            n_jobs=-1
        )
    )
])


# ==================================================
# 9. 模型训练
# ==================================================

print("\n开始训练随机森林模型...")

model.fit(
    X_train,
    y_train
)

print("模型训练完成！")


# ==================================================
# 10. 模型评价函数
# ==================================================

def evaluate_model(name, y_true, y_pred):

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

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    print("\n" + "=" * 60)

    print(name)

    print("=" * 60)

    print(f"Accuracy: {accuracy:.4f}")

    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    print(f"Macro-F1: {macro_f1:.4f}")

    print(f"Weighted-F1: {weighted_f1:.4f}")

    print("\n分类报告：")

    print(report)

    print("\n混淆矩阵：")

    print(cm)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "report": report,
        "confusion_matrix": cm
    }


# ==================================================
# 11. 验证集评价
# ==================================================

val_pred = model.predict(X_val)

val_result = evaluate_model(
    "验证集评价结果",
    y_val,
    val_pred
)


# ==================================================
# 12. 测试集评价
# ==================================================

test_pred = model.predict(X_test)

test_result = evaluate_model(
    "测试集评价结果",
    y_test,
    test_pred
)


# ==================================================
# 13. Dummy基准模型
# ==================================================

dummy = DummyClassifier(
    strategy="most_frequent"
)

dummy.fit(
    X_train,
    y_train
)

dummy_pred = dummy.predict(X_test)

dummy_accuracy = accuracy_score(
    y_test,
    dummy_pred
)

dummy_balanced = balanced_accuracy_score(
    y_test,
    dummy_pred
)

dummy_macro_f1 = f1_score(
    y_test,
    dummy_pred,
    labels=LABELS,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 60)

print("Dummy基准模型")

print("=" * 60)

print(f"Accuracy: {dummy_accuracy:.4f}")

print(f"Balanced Accuracy: {dummy_balanced:.4f}")

print(f"Macro-F1: {dummy_macro_f1:.4f}")


# ==================================================
# 14. 特征重要性
# ==================================================

rf = model.named_steps["classifier"]

importance = pd.DataFrame({

    "传感器特征": FEATURES,

    "重要性": rf.feature_importances_

})

importance = importance.sort_values(
    "重要性",
    ascending=False
)

print("\n传感器特征重要性：")

print(
    importance.to_string(index=False)
)

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 15. 保存预测结果
# ==================================================

def save_predictions(part, prediction, filename):

    result = pd.DataFrame({

        "minutes": part[TIME_COL].values,

        "true_class": part[TARGET].values,

        "predicted_class": prediction,

        "is_correct": (
            part[TARGET].values == prediction
        )

    })

    if "tvc" in part.columns:

        result["tvc"] = part["tvc"].values

    result.to_csv(
        OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )


save_predictions(
    val_df,
    val_pred,
    "validation_predictions.csv"
)

save_predictions(
    test_df,
    test_pred,
    "test_predictions.csv"
)


# ==================================================
# 16. 保存模型
# ==================================================

model_path = MODEL_DIR / "beef_quality_rf.joblib"

joblib.dump({

    "pipeline": model,

    "features": FEATURES,

    "target": TARGET,

    "class_names": CLASS_NAMES,

    "split_method": "class-wise chronological 70/15/15",

}, model_path)


# ==================================================
# 17. 保存评价报告
# ==================================================

report_path = OUTPUT_DIR / "evaluation.txt"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write("FoodGuard 食品品质诊断模型评价报告\n")

    f.write("\n数据来源：" + str(DATA_PATH))

    f.write(f"\n数据总量：{len(df)}")

    f.write(f"\n训练集：{len(train_df)}")

    f.write(f"\n验证集：{len(val_df)}")

    f.write(f"\n测试集：{len(test_df)}")

    for name, result in [
        ("验证集", val_result),
        ("测试集", test_result)
    ]:

        f.write(f"\n\n{name}评价\n")

        f.write(
            f"\nAccuracy: {result['accuracy']:.4f}"
        )

        f.write(
            f"\nBalanced Accuracy: {result['balanced_accuracy']:.4f}"
        )

        f.write(
            f"\nMacro-F1: {result['macro_f1']:.4f}"
        )

        f.write(
            f"\nWeighted-F1: {result['weighted_f1']:.4f}"
        )

        f.write("\n\n分类报告：\n")

        f.write(result["report"])

        f.write("\n混淆矩阵：\n")

        f.write(
            str(result["confusion_matrix"])
        )

    f.write("\n\nDummy基准模型")

    f.write(
        f"\nAccuracy: {dummy_accuracy:.4f}"
    )

    f.write(
        f"\nBalanced Accuracy: {dummy_balanced:.4f}"
    )

    f.write(
        f"\nMacro-F1: {dummy_macro_f1:.4f}"
    )

    f.write("\n\n特征重要性：\n")

    f.write(
        importance.to_string(index=False)
    )


# ==================================================
# 18. 完成
# ==================================================

print("\n" + "=" * 60)

print("FoodGuard 第一版品质诊断模型训练完成！")

print("=" * 60)

print("\n模型位置：", model_path)

print("\n评价报告：", report_path)

print("\n测试集预测：",
      OUTPUT_DIR / "test_predictions.csv")

print("\n特征重要性：",
      OUTPUT_DIR / "feature_importance.csv")
