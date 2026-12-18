
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# =====================================================
# 1. 路径配置
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "minute_data.csv"

ROUGH_PATH = (
    ROOT / "outputs" / "rough_set"
    / "rough_set_temporal_predictions.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "model_comparison"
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


# =====================================================
# 2. 读取数据
# =====================================================

print("=" * 65)
print("FoodGuard——粗糙集与随机森林对照实验")
print("=" * 65)

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
rough_df = pd.read_csv(ROUGH_PATH, encoding="utf-8-sig")

df.columns = df.columns.astype(str).str.strip()
rough_df.columns = rough_df.columns.astype(str).str.strip()

required = FEATURES + ["minutes", TARGET]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"原始数据缺少字段：{missing}")

if "minutes" not in rough_df.columns:
    raise ValueError(
        f"粗糙集预测文件缺少 minutes 字段：{rough_df.columns.tolist()}"
    )

if "分域结果" not in rough_df.columns:
    raise ValueError(
        f"粗糙集预测文件缺少分域结果字段：{rough_df.columns.tolist()}"
    )

df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

if df[required].isna().any().any():
    raise ValueError("原始数据存在缺失值，请检查数据")

df[TARGET] = df[TARGET].astype(int)

df = df.sort_values("minutes").reset_index(drop=True)


# =====================================================
# 3. 使用与粗糙集相同的时间划分
# =====================================================

all_times = np.sort(df["minutes"].unique())

split_index = int(len(all_times) * 0.8)

train_times = all_times[:split_index]
test_times = all_times[split_index:]

train_df = df[
    df["minutes"].isin(train_times)
].copy()

test_df = df[
    df["minutes"].isin(test_times)
].copy()

train_df = train_df.sort_values("minutes").reset_index(drop=True)
test_df = test_df.sort_values("minutes").reset_index(drop=True)

assert train_df["minutes"].max() < test_df["minutes"].min()

print("\n训练样本数：", len(train_df))
print("测试样本数：", len(test_df))

print("\n训练集品质分布：")
print(train_df[TARGET].value_counts().sort_index())

print("\n测试集品质分布：")
print(test_df[TARGET].value_counts().sort_index())


# =====================================================
# 4. 训练随机森林
# =====================================================

print("\n" + "=" * 65)
print("一、训练随机森林")
print("=" * 65)

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

rf_model = Pipeline([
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

rf_model.fit(X_train, y_train)

print("随机森林训练完成！")

rf_pred = rf_model.predict(X_test)

# 获取class=4的预测概率
classifier = rf_model.named_steps["classifier"]

class_index = np.where(
    classifier.classes_ == 4
)[0]

if len(class_index) == 0:
    raise ValueError("随机森林没有学习到class=4")

rf_prob = rf_model.predict_proba(X_test)[:, class_index[0]]

rf_positive = rf_pred == 4

print("\n随机森林预测类别分布：")
print(pd.Series(rf_pred).value_counts().sort_index())


# =====================================================
# 5. 合并粗糙集与随机森林结果
# =====================================================

print("\n" + "=" * 65)
print("二、合并两种模型的预测结果")
print("=" * 65)

if rough_df["minutes"].duplicated().any():
    raise ValueError("粗糙集预测文件存在重复分钟")

comparison = test_df[
    ["minutes", TARGET]
].copy()

comparison = comparison.merge(
    rough_df[["minutes", "分域结果"]],
    on="minutes",
    how="left",
    validate="one_to_one"
)

if comparison["分域结果"].isna().any():
    raise ValueError("部分测试时间没有对应的粗糙集预测结果")

comparison["RF预测类别"] = rf_pred
comparison["RF变质概率"] = rf_prob

comparison["RF是否判为变质"] = rf_positive

comparison["粗糙集是否判为变质"] = (
    comparison["分域结果"] == "正域"
)

comparison["粗糙集是否拒绝判定"] = (
    comparison["分域结果"] == "边界域"
)

# 检查样本对齐
if len(comparison) != len(test_df):
    raise ValueError("两种模型的测试样本数量不一致")

if not (comparison[TARGET].to_numpy() == y_test.to_numpy()).all():
    raise ValueError("真实标签对齐失败")


# =====================================================
# 6. 评价两种模型
# =====================================================

print("\n" + "=" * 65)
print("三、模型评价")
print("=" * 65)

actual_positive = (
    comparison[TARGET].to_numpy() == 4
)

# 随机森林
rf_recall = np.mean(rf_positive[actual_positive])

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

# 粗糙集
rough_region = comparison["分域结果"]

rough_positive = rough_region == "正域"
rough_negative = rough_region == "负域"
rough_boundary = rough_region == "边界域"

rough_coverage = (
    rough_positive | rough_negative
).mean()

rough_recall = (
    rough_positive[actual_positive].mean()
)

# 两种模型在粗糙集确定判定样本上的一致率
known_mask = ~rough_boundary

if known_mask.any():
    agreement = (
        rough_positive[known_mask].to_numpy()
        == rf_positive[known_mask]
    ).mean()
else:
    agreement = np.nan

print("\n【随机森林】")
print(f"Accuracy：{rf_accuracy:.4f}")
print(f"变质样本检出率：{rf_recall:.4f}")
print(f"预测为变质的数量：{rf_positive.sum()}")
print(f"预测为其他类别的数量：{(~rf_positive).sum()}")
print(f"变质概率平均值：{rf_prob.mean():.4f}")

print("\n【粗糙集】")
print(f"规则覆盖率：{rough_positive.size and rough_region.notna().mean():.4f}")
print(f"确定判定覆盖率：{rough_coverage:.4f}")
print(f"变质样本检出率：{rough_recall:.4f}")
print(f"正域数量：{rough_positive.sum()}")
print(f"负域数量：{rough_negative.sum()}")
print(f"边界域数量：{rough_boundary.sum()}")

print("\n【模型一致性】")
print(f"确定判定样本上的预测一致率：{agreement:.4f}")


# =====================================================
# 7. 保存对比结果
# =====================================================

comparison_path = (
    OUTPUT_DIR / "rough_set_rf_temporal_predictions.csv"
)

comparison.to_csv(
    comparison_path,
    index=False,
    encoding="utf-8-sig"
)

metrics = {
    "训练样本数": len(train_df),
    "测试样本数": len(test_df),
    "随机森林Accuracy": rf_accuracy,
    "随机森林变质检出率": rf_recall,
    "随机森林变质预测数量": int(rf_positive.sum()),
    "随机森林变质概率均值": rf_prob.mean(),
    "粗糙集规则覆盖率": rough_region.notna().mean(),
    "粗糙集确定判定覆盖率": rough_coverage,
    "粗糙集变质检出率": rough_recall,
    "粗糙集正域数量": int(rough_positive.sum()),
    "粗糙集负域数量": int(rough_negative.sum()),
    "粗糙集边界域数量": int(rough_boundary.sum()),
    "模型确定判定一致率": agreement
}

metrics_df = pd.DataFrame([metrics])

metrics_df.to_csv(
    OUTPUT_DIR / "rough_set_rf_temporal_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

report = [
    "FoodGuard——粗糙集与随机森林时间序列对照实验",
    "=" * 60,
    "",
    "训练集时间范围："
    + f"{train_df['minutes'].min()} - {train_df['minutes'].max()}",
    "测试集时间范围："
    + f"{test_df['minutes'].min()} - {test_df['minutes'].max()}",
    "",
    "测试集真实品质分布：",
    y_test.value_counts().sort_index().to_string(),
    "",
    "实验指标："
]

for key, value in metrics.items():
    report.append(f"{key}：{value}")

report.extend([
    "",
    "注意：",
    "测试集仅包含class=4，因此本实验不能评价完整四分类性能。",
    "随机森林Accuracy在此处等于class=4检出率。",
    "粗糙集边界域样本属于拒绝判定，不应直接当作正确预测。",
    "本实验两种模型采用相同的训练集和测试集。"
])

(OUTPUT_DIR / "rough_set_rf_temporal_report.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("对照实验完成！")
print("=" * 65)

print("\n结果保存目录：", OUTPUT_DIR)
print("\n", metrics_df.to_string(index=False))
