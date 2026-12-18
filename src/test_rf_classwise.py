
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs" / "model_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Temperature", "Humidity",
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138"
]

LABELS = [1, 2, 3, 4]

NAMES = ["优", "良", "合格", "变质"]

print("=" * 65)
print("FoodGuard——随机森林四分类独立验证")
print("=" * 65)

# 1. 读取相同时间划分的数据
train_df = pd.read_csv(
    DATA_DIR / "train_classwise_blocked.csv",
    encoding="utf-8-sig"
)

test_df = pd.read_csv(
    DATA_DIR / "test_classwise_blocked.csv",
    encoding="utf-8-sig"
)

# 2. 检查数据
for name, data in [
    ("训练集", train_df),
    ("测试集", test_df)
]:
    missing = [
        c for c in FEATURES + ["class", "minutes"]
        if c not in data.columns
    ]

    if missing:
        raise ValueError(f"{name}缺少字段：{missing}")

    if data[FEATURES + ["class", "minutes"]].isna().any().any():
        raise ValueError(f"{name}存在缺失值")

print("\n训练集分布：")
print(train_df["class"].value_counts().sort_index())

print("\n测试集分布：")
print(test_df["class"].value_counts().sort_index())

if set(train_df["class"].unique()) != set(LABELS):
    raise ValueError("训练集没有覆盖全部四类")

if set(test_df["class"].unique()) != set(LABELS):
    raise ValueError("测试集没有覆盖全部四类")

# 3. 按分钟检查数据隔离
assert set(train_df["minutes"]).isdisjoint(
    set(test_df["minutes"])
)

X_train = train_df[FEATURES]
y_train = train_df["class"].astype(int)

X_test = test_df[FEATURES]
y_test = test_df["class"].astype(int)

# 4. 训练模型
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("\n开始训练随机森林...")
model.fit(X_train, y_train)

print("训练完成！")

# 5. 预测
pred = model.predict(X_test)

# 6. 四分类评价
accuracy = accuracy_score(y_test, pred)

balanced_acc = balanced_accuracy_score(
    y_test, pred
)

macro_f1 = f1_score(
    y_test, pred,
    labels=LABELS,
    average="macro",
    zero_division=0
)

report = classification_report(
    y_test,
    pred,
    labels=LABELS,
    target_names=NAMES,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    pred,
    labels=LABELS
)

print("\n" + "=" * 65)
print("一、四分类模型评价")
print("=" * 65)

print(f"Accuracy：{accuracy:.4f}")
print(f"Balanced Accuracy：{balanced_acc:.4f}")
print(f"Macro-F1：{macro_f1:.4f}")

print("\n分类报告：")
print(report)

print("\n混淆矩阵：")
print(cm)

# 7. 变质二分类评价
actual_spoiled = (y_test == 4)
pred_spoiled = (pred == 4)

print("\n" + "=" * 65)
print("二、变质识别能力")
print("=" * 65)

print("变质精确率：",
      precision_score(actual_spoiled, pred_spoiled,
                      zero_division=0))

print("变质召回率：",
      recall_score(actual_spoiled, pred_spoiled,
                   zero_division=0))

print("变质F1：",
      f1_score(actual_spoiled, pred_spoiled,
               zero_division=0))

print("\n变质二分类混淆矩阵：")
print(confusion_matrix(
    actual_spoiled,
    pred_spoiled,
    labels=[False, True]
))

# 8. 保存结果
results = test_df[
    ["minutes", "class"]
].copy()

results["RF预测类别"] = pred
results["是否预测正确"] = (
    results["class"] == pred
)

results.to_csv(
    OUTPUT_DIR / "rf_classwise_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

joblib.dump(
    model,
    OUTPUT_DIR / "rf_classwise_model.joblib"
)

metrics = {
    "Accuracy": accuracy,
    "Balanced Accuracy": balanced_acc,
    "Macro-F1": macro_f1,
    "变质精确率": precision_score(
        actual_spoiled, pred_spoiled,
        zero_division=0
    ),
    "变质召回率": recall_score(
        actual_spoiled, pred_spoiled,
        zero_division=0
    ),
    "变质F1": f1_score(
        actual_spoiled, pred_spoiled,
        zero_division=0
    )
}

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "rf_classwise_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n实验完成！")
print("结果目录：", OUTPUT_DIR)
