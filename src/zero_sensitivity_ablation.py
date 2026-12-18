
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore", category=FutureWarning)


# =====================================================
# 1. 路径与参数
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = ROOT / "outputs" / "model_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train_classwise_blocked.csv"
TEST_PATH = DATA_DIR / "test_classwise_blocked.csv"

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

# 零值敏感性分析对象
ZERO_CANDIDATES = [
    "Mq-4",
    "Mq-135",
    "Mq-138"
]

LABELS = [1, 2, 3, 4]

CLASS_NAMES = {
    1: "优",
    2: "良",
    3: "合格",
    4: "变质"
}

RANDOM_STATE = 42

N_ESTIMATORS = 300


# =====================================================
# 2. 读取数据
# =====================================================

def read_data(path):

    if not path.exists():
        raise FileNotFoundError(
            f"找不到数据文件：{path}"
        )

    last_error = None

    for encoding in ["utf-8-sig", "gbk", "utf-8"]:

        try:

            df = pd.read_csv(
                path,
                encoding=encoding
            )

            df.columns = [
                str(c).replace("\ufeff", "").strip()
                for c in df.columns
            ]

            return df

        except UnicodeDecodeError as exc:
            last_error = exc

    raise ValueError(
        f"无法读取文件：{path}，{last_error}"
    )


print("=" * 70)
print("FoodGuard——零值敏感性与特征消融实验")
print("=" * 70)

train_df = read_data(TRAIN_PATH)
test_df = read_data(TEST_PATH)

required = FEATURES + ["class", "minutes"]

for name, df in [
    ("训练集", train_df),
    ("测试集", test_df)
]:

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}缺少字段：{missing}"
        )

    for col in required:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if df[["class", "minutes"]].isna().any().any():
        raise ValueError(
            f"{name}的类别标签或时间存在缺失"
        )

    df["class"] = df["class"].astype(int)

    if not set(df["class"].unique()).issubset(LABELS):
        raise ValueError(
            f"{name}存在非法品质类别"
        )

# 确保训练测试时间不交叉
assert set(train_df["minutes"]).isdisjoint(
    set(test_df["minutes"])
)

if set(train_df["class"].unique()) != set(LABELS):
    raise ValueError("训练集没有覆盖全部四类")

if set(test_df["class"].unique()) != set(LABELS):
    raise ValueError("测试集没有覆盖全部四类")

X_train_raw = train_df[FEATURES].copy()
X_test_raw = test_df[FEATURES].copy()

y_train = train_df["class"].copy()
y_test = test_df["class"].copy()

print("\n训练样本：", len(train_df))
print("测试样本：", len(test_df))

print("\n训练集品质分布：")
print(y_train.value_counts().sort_index())

print("\n测试集品质分布：")
print(y_test.value_counts().sort_index())


# =====================================================
# 3. 零值分布审计
# =====================================================

print("\n" + "=" * 70)
print("一、训练集和测试集零值分布审计")
print("=" * 70)

zero_records = []

for split_name, data in [
    ("训练集", train_df),
    ("测试集", test_df)
]:

    for label in LABELS:

        group = data[
            data["class"] == label
        ]

        for feature in FEATURES:

            values = group[feature]

            zero_count = int(
                values.eq(0).sum()
            )

            valid_count = int(
                values.notna().sum()
            )

            zero_rate = (
                zero_count / valid_count
                if valid_count > 0
                else np.nan
            )

            zero_records.append({

                "数据集": split_name,

                "品质类别": CLASS_NAMES[label],

                "传感器": feature,

                "样本数": len(group),

                "零值数量": zero_count,

                "有效读数数量": valid_count,

                "零值比例": zero_rate

            })


zero_audit = pd.DataFrame(zero_records)

zero_audit.to_csv(
    OUTPUT_DIR / "zero_ablation_zero_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n重点传感器零值分布：")

print(
    zero_audit[
        zero_audit["传感器"].isin(ZERO_CANDIDATES)
    ].round(4).to_string(index=False)
)


# =====================================================
# 4. 构建七组实验
# =====================================================

EXPERIMENTS = {

    "A_原始零值基线": {
        "mode": "original",
        "drop": []
    },

    "B_零值转缺失": {
        "mode": "zero_to_nan",
        "drop": []
    },

    "C_零值指示变量": {
        "mode": "zero_indicator",
        "drop": []
    },

    "D1_删除MQ135": {
        "mode": "original",
        "drop": ["Mq-135"]
    },

    "D2_删除MQ4": {
        "mode": "original",
        "drop": ["Mq-4"]
    },

    "D3_删除MQ138": {
        "mode": "original",
        "drop": ["Mq-138"]
    },

    "D4_同时删除三个传感器": {
        "mode": "original",
        "drop": ZERO_CANDIDATES
    }

}


# =====================================================
# 5. 构建不同实验的输入特征
# =====================================================

def build_features(mode, drop_features):

    X_train = X_train_raw.copy()
    X_test = X_test_raw.copy()

    # B组：假设候选传感器零值属于缺失
    if mode == "zero_to_nan":

        for feature in ZERO_CANDIDATES:

            X_train[feature] = (
                X_train[feature].mask(
                    X_train[feature] == 0
                )
            )

            X_test[feature] = (
                X_test[feature].mask(
                    X_test[feature] == 0
                )
            )

    # C组：保留原始读数，额外增加零值标记
    elif mode == "zero_indicator":

        for feature in ZERO_CANDIDATES:

            indicator = f"{feature}_is_zero"

            X_train[indicator] = (
                X_train[feature].eq(0).astype(int)
            )

            X_test[indicator] = (
                X_test[feature].eq(0).astype(int)
            )

    elif mode != "original":

        raise ValueError(
            f"未知实验模式：{mode}"
        )

    # D组：删除指定传感器
    if drop_features:

        X_train = X_train.drop(
            columns=drop_features
        )

        X_test = X_test.drop(
            columns=drop_features
        )

    return X_train, X_test


# =====================================================
# 6. 模型训练函数
# =====================================================

def train_model(X_train):

    model = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "classifier",
            RandomForestClassifier(

                n_estimators=N_ESTIMATORS,

                min_samples_leaf=2,

                class_weight="balanced",

                random_state=RANDOM_STATE,

                n_jobs=-1

            )
        )

    ])

    model.fit(
        X_train,
        y_train
    )

    return model


# =====================================================
# 7. 结果容器
# =====================================================

all_metrics = []
all_class_metrics = []
all_confusion = []
all_predictions = []
all_importance = []


# =====================================================
# 8. 逐组开展实验
# =====================================================

for experiment_name, config in EXPERIMENTS.items():

    print("\n" + "=" * 70)

    print(
        f"当前实验：{experiment_name}"
    )

    print("=" * 70)

    X_train, X_test = build_features(
        config["mode"],
        config["drop"]
    )

    print("训练特征数量：", X_train.shape[1])

    print("删除的传感器：", config["drop"])

    print("\n开始训练随机森林...")

    model = train_model(X_train)

    print("训练完成！")

    # 预测
    pred = model.predict(X_test)

    # 获取变质类别概率
    classifier = model.named_steps["classifier"]

    class_index = np.where(
        classifier.classes_ == 4
    )[0]

    if len(class_index) == 0:
        raise ValueError("模型没有学习到变质类别")

    p_spoiled = model.predict_proba(
        X_test
    )[:, class_index[0]]

    # -------------------------------------------------
    # 四分类评价
    # -------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        pred
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        pred
    )

    macro_f1 = f1_score(
        y_test,
        pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        pred,
        labels=LABELS,
        average="weighted",
        zero_division=0
    )

    # -------------------------------------------------
    # 变质二分类评价
    # -------------------------------------------------

    y_binary = (
        y_test.to_numpy() == 4
    )

    pred_binary = (
        pred == 4
    )

    binary_accuracy = accuracy_score(
        y_binary,
        pred_binary
    )

    binary_balanced_acc = balanced_accuracy_score(
        y_binary,
        pred_binary
    )

    spoiled_precision = precision_score(
        y_binary,
        pred_binary,
        zero_division=0
    )

    spoiled_recall = recall_score(
        y_binary,
        pred_binary,
        zero_division=0
    )

    spoiled_f1 = f1_score(
        y_binary,
        pred_binary,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_binary,
        pred_binary,
        labels=[False, True]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else np.nan
    )

    # -------------------------------------------------
    # 汇总指标
    # -------------------------------------------------

    metrics = {

        "实验": experiment_name,

        "特征数量": X_train.shape[1],

        "Accuracy": accuracy,

        "Balanced Accuracy": balanced_acc,

        "Macro-F1": macro_f1,

        "Weighted-F1": weighted_f1,

        "变质二分类Accuracy": binary_accuracy,

        "变质二分类Balanced Accuracy": binary_balanced_acc,

        "变质Precision": spoiled_precision,

        "变质Recall": spoiled_recall,

        "变质F1": spoiled_f1,

        "变质Specificity": specificity,

        "TP": int(tp),

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn)

    }

    all_metrics.append(metrics)

    # -------------------------------------------------
    # 各类别评价
    # -------------------------------------------------

    report = classification_report(

        y_test,

        pred,

        labels=LABELS,

        target_names=[
            CLASS_NAMES[i]
            for i in LABELS
        ],

        output_dict=True,

        zero_division=0

    )

    for label in LABELS:

        name = CLASS_NAMES[label]

        all_class_metrics.append({

            "实验": experiment_name,

            "品质": name,

            "Precision": report[name]["precision"],

            "Recall": report[name]["recall"],

            "F1": report[name]["f1-score"],

            "样本数": report[name]["support"]

        })

    # -------------------------------------------------
    # 混淆矩阵
    # -------------------------------------------------

    cm = confusion_matrix(
        y_test,
        pred,
        labels=LABELS
    )

    for i, true_label in enumerate(LABELS):

        for j, pred_label in enumerate(LABELS):

            all_confusion.append({

                "实验": experiment_name,

                "真实品质": CLASS_NAMES[true_label],

                "预测品质": CLASS_NAMES[pred_label],

                "数量": int(cm[i, j])

            })

    # -------------------------------------------------
    # 预测结果
    # -------------------------------------------------

    prediction_df = pd.DataFrame({

        "实验": experiment_name,

        "minutes": test_df["minutes"].to_numpy(),

        "真实品质": y_test.to_numpy(),

        "预测品质": pred,

        "变质预测概率": p_spoiled,

        "是否正确": (
            pred == y_test.to_numpy()
        )

    })

    all_predictions.append(prediction_df)

    # -------------------------------------------------
    # 随机森林特征重要性
    # -------------------------------------------------

    importance = pd.DataFrame({

        "实验": experiment_name,

        "特征": X_train.columns,

        "RF内部重要性": classifier.feature_importances_

    })

    all_importance.append(importance)

    # -------------------------------------------------
    # 打印本次实验结果
    # -------------------------------------------------

    print("\n四分类评价：")

    print(f"Accuracy：{accuracy:.4f}")

    print(f"Balanced Accuracy：{balanced_acc:.4f}")

    print(f"Macro-F1：{macro_f1:.4f}")

    print("\n变质二分类评价：")

    print(f"Precision：{spoiled_precision:.4f}")

    print(f"Recall：{spoiled_recall:.4f}")

    print(f"F1：{spoiled_f1:.4f}")

    print(f"Specificity：{specificity:.4f}")

    print(
        f"TP={tp}, TN={tn}, FP={fp}, FN={fn}"
    )


# =====================================================
# 9. 汇总所有实验
# =====================================================

print("\n" + "=" * 70)

print("七组实验综合结果")

print("=" * 70)

metrics_df = pd.DataFrame(
    all_metrics
)

baseline = metrics_df[
    metrics_df["实验"] == "A_原始零值基线"
].iloc[0]

# 计算相对基准组的指标变化
for metric in [
    "Accuracy",
    "Balanced Accuracy",
    "Macro-F1",
    "变质Recall",
    "变质F1",
    "变质Specificity"
]:

    metrics_df[f"{metric}变化"] = (
        metrics_df[metric] - baseline[metric]
    )

print(
    metrics_df.round(4).to_string(index=False)
)


# =====================================================
# 10. 保存全部结果
# =====================================================

metrics_df.to_csv(
    OUTPUT_DIR / "zero_ablation_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    all_class_metrics
).to_csv(
    OUTPUT_DIR / "zero_ablation_class_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    all_confusion
).to_csv(
    OUTPUT_DIR / "zero_ablation_confusion_matrices.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.concat(
    all_predictions,
    ignore_index=True
).to_csv(
    OUTPUT_DIR / "zero_ablation_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.concat(
    all_importance,
    ignore_index=True
).to_csv(
    OUTPUT_DIR / "zero_ablation_feature_importance.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 11. 生成实验报告
# =====================================================

report_lines = [

    "FoodGuard——零值敏感性与特征消融实验报告",

    "=" * 70,

    "",

    f"训练样本数：{len(train_df)}",

    f"测试样本数：{len(test_df)}",

    f"随机种子：{RANDOM_STATE}",

    f"随机森林树数量：{N_ESTIMATORS}",

    "",

    "候选零值传感器：",

    str(ZERO_CANDIDATES),

    "",

    "实验结果：",

    metrics_df.to_string(index=False),

    "",

    "实验说明：",

    "A组保留原始零值，作为基准。",

    "B组仅在敏感性实验中将候选传感器零值转为缺失值。",

    "C组保留原始读数，并增加零值指示变量。",

    "D组分别删除指定传感器。",

    "零值的真实物理含义目前未知。",

    "B组结果不能证明零值实际属于缺失值。",

    "所有实验使用相同的训练集、测试集和模型参数。",

    "缺失值中位数仅由训练集拟合。",

    "方案A为各品质阶段内部时间块划分，不等于全局未来时间验证。",

    "统计结果不能单独证明传感器与食品品质之间的因果关系。"

]

report_path = (
    OUTPUT_DIR / "zero_ablation_report.txt"
)

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# =====================================================
# 12. 最终完成
# =====================================================

print("\n" + "=" * 70)

print("零值敏感性与特征消融实验全部完成！")

print("=" * 70)

print("\n结果保存位置：")

print(OUTPUT_DIR)

print("\n生成文件：")

for name in [

    "zero_ablation_zero_audit.csv",

    "zero_ablation_metrics.csv",

    "zero_ablation_class_metrics.csv",

    "zero_ablation_confusion_matrices.csv",

    "zero_ablation_predictions.csv",

    "zero_ablation_feature_importance.csv",

    "zero_ablation_report.txt"

]:

    print(name)

print("\n建议重点检查：")

print("1. zero_ablation_metrics.csv")

print("2. zero_ablation_class_metrics.csv")

print("3. zero_ablation_zero_audit.csv")

print("4. zero_ablation_feature_importance.csv")

print("\nFoodGuard实验完成！")
