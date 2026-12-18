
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
    classification_report,
    confusion_matrix
)

# =====================================
# 1. 路径配置
# =====================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Beef quality 4 classes.csv"

MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs" / "minute_baseline"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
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

# =====================================
# 2. 读取数据
# =====================================

print("=" * 55)
print("食品品质诊断智能体——分钟级模型实验")
print("=" * 55)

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

for col in FEATURES + ["minutes", TARGET, "tvc"]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(
    subset=["minutes", TARGET]
).copy()

df[TARGET] = df[TARGET].astype(int)

print("\n原始记录数：", len(df))

# =====================================
# 3. 检查每分钟品质标签一致性
# =====================================

label_counts = df.groupby("minutes")[TARGET].nunique()

if (label_counts > 1).any():
    raise ValueError("同一分钟存在多个品质标签，请检查数据")

print("品质标签一致性检查通过")

# =====================================
# 4. 按分钟聚合
# =====================================

agg_rules = {
    col: "median" for col in FEATURES
}

agg_rules[TARGET] = "first"
agg_rules["tvc"] = "median"

minute_df = (
    df.groupby("minutes")
    .agg(agg_rules)
    .reset_index()
)

print("\n聚合后的样本数：", len(minute_df))

print("\n分钟级品质分布：")
print(
    minute_df[TARGET]
    .value_counts()
    .sort_index()
)

# =====================================
# 5. 按类别进行时间顺序划分
# =====================================

train_parts = []
test_parts = []

for label, group in minute_df.groupby(TARGET):

    group = group.sort_values("minutes")

    split_index = int(len(group) * 0.8)

    split_index = max(
        1,
        min(split_index, len(group) - 1)
    )

    train_parts.append(
        group.iloc[:split_index]
    )

    test_parts.append(
        group.iloc[split_index:]
    )

train_df = pd.concat(
    train_parts,
    ignore_index=True
)

test_df = pd.concat(
    test_parts,
    ignore_index=True
)

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_train = train_df[TARGET]
y_test = test_df[TARGET]

print("\n训练集样本数：", len(X_train))
print("测试集样本数：", len(X_test))

# =====================================
# 6. 建立随机森林
# =====================================

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
])

# =====================================
# 7. 模型训练
# =====================================

print("\n开始训练分钟级模型...")

model.fit(X_train, y_train)

print("训练完成！")

# =====================================
# 8. 模型评价
# =====================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)

labels = [1, 2, 3, 4]

class_names = [
    "1-优",
    "2-良",
    "3-合格",
    "4-变质"
]

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=class_names,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\nAccuracy：", round(accuracy, 4))
print("Balanced Accuracy：", round(balanced_acc, 4))

print("\n分类报告：")
print(report)

print("\n混淆矩阵：")
print(cm)

# =====================================
# 9. 保存独立实验结果
# =====================================

model_path = MODEL_DIR / "beef_quality_rf_minute.joblib"

joblib.dump(
    {
        "pipeline": model,
        "features": FEATURES,
        "target": TARGET,
        "class_names": class_names
    },
    model_path
)

results = test_df[
    ["minutes", TARGET, "tvc"]
].copy()

results["predicted_class"] = y_pred

results["is_correct"] = (
    results[TARGET] == results["predicted_class"]
)

results.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    OUTPUT_DIR / "evaluation.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("分钟级随机森林模型评价报告\n\n")
    f.write(f"训练样本数：{len(X_train)}\n")
    f.write(f"测试样本数：{len(X_test)}\n")
    f.write(f"Accuracy：{accuracy:.4f}\n")
    f.write(f"Balanced Accuracy：{balanced_acc:.4f}\n")
    f.write("\n分类报告：\n")
    f.write(report)
    f.write("\n混淆矩阵：\n")
    f.write(str(cm))

print("\n模型保存位置：", model_path)
print("评价报告：", OUTPUT_DIR / "evaluation.txt")
print("\n分钟级模型实验完成！")
