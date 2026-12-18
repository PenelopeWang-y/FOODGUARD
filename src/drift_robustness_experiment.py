
# -*- coding: utf-8 -*-
"""
FoodGuard：传感器漂移鲁棒性对照实验

实验：
A  原始零值基线
B  零值转缺失
C  零值指示变量
D1 删除MQ135
D2 删除MQ4
D3 删除MQ138
D4 同时删除MQ135、MQ4、MQ138
E  训练集漂移增强

所有预处理仅使用训练集拟合。
"""

import numpy as np
import pandas as pd

from pathlib import Path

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


# ============================================================
# 1. 路径与实验参数
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Beef quality 4 classes.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "drift_robustness"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# 是否按照minutes字段重新排序
# 默认False：沿用原始CSV中每个类别的行顺序
# 如果你之前的划分代码明确先按minutes排序，则改为True
SORT_WITHIN_CLASS_BY_TIME = False

# 每个类别测试集样本数
TEST_COUNTS = {
    1: 588,
    2: 456,
    3: 468,
    4: 2659
}

EXPECTED_TRAIN_COUNTS = {
    1: 2352,
    2: 1812,
    3: 1824,
    4: 10656
}

CLASS_LABELS = [1, 2, 3, 4]

QUALITY_NAMES = {
    1: "优",
    2: "良",
    3: "合格",
    4: "变质"
}

# 10个原始传感器特征
ALL_FEATURES = [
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

# 之前零值实验中重点发现的三个传感器
ZERO_INDICATOR_FEATURES = [
    "Mq-4",
    "Mq-135",
    "Mq-138"
]

RANDOM_STATE = 42

RF_PARAMS = {
    "n_estimators": 300,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}


# ============================================================
# 2. 读取原始数据
# ============================================================

def normalize_column(name):

    return "".join(
        ch.lower()
        for ch in str(name)
        if ch.isalnum()
    )


def read_csv_auto(path):

    for encoding in [
        "utf-8-sig",
        "gbk"
    ]:

        try:

            return pd.read_csv(
                path,
                encoding=encoding
            )

        except UnicodeDecodeError:
            continue

    raise ValueError("CSV编码无法识别")


def locate_data_file():

    if DATA_PATH.exists():
        return DATA_PATH

    matches = [
        p for p in PROJECT_ROOT.rglob(
            "Beef quality 4 classes.csv"
        )
        if ".venv" not in p.parts
        and "outputs" not in p.parts
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        raise FileNotFoundError(
            "发现多个同名数据集，请在DATA_PATH中指定正确文件"
        )

    raise FileNotFoundError(
        "找不到Beef quality 4 classes.csv，请修改DATA_PATH"
    )


def find_column(df, name):

    target = normalize_column(name)

    for col in df.columns:

        if normalize_column(col) == target:
            return col

    raise ValueError(
        f"数据中找不到字段：{name}"
    )


# ============================================================
# 3. 按品质类别进行时间顺序划分
# ============================================================

def load_and_split():

    path = locate_data_file()

    print("\n读取数据集：")
    print(path)

    df = read_csv_auto(path)

    target_col = find_column(
        df,
        "class"
    )

    # 保留原始行号
    df["_source_row"] = np.arange(
        len(df)
    )

    df["_target"] = pd.to_numeric(
        df[target_col],
        errors="coerce"
    )

    df = df[
        df["_target"].isin(CLASS_LABELS)
    ].copy()

    # 检查传感器字段
    actual_features = {
        feature: find_column(df, feature)
        for feature in ALL_FEATURES
    }

    # 统一成标准特征名
    df = df.rename(
        columns={
            actual: standard
            for standard, actual
            in actual_features.items()
        }
    )

    # 转为数值
    for feature in ALL_FEATURES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    time_col = None

    for candidate in [
        "minutes",
        "minute"
    ]:

        try:
            time_col = find_column(
                df,
                candidate
            )
            break
        except ValueError:
            continue

    train_parts = []
    test_parts = []
    audit_rows = []

    for cls in CLASS_LABELS:

        group = df[
            df["_target"] == cls
        ].copy()

        # 如果原来的实验采用minutes排序，
        # 则打开SORT_WITHIN_CLASS_BY_TIME
        if (
            SORT_WITHIN_CLASS_BY_TIME
            and time_col is not None
        ):

            group = group.sort_values(
                time_col,
                kind="stable"
            )

        else:

            group = group.sort_values(
                "_source_row",
                kind="stable"
            )

        test_n = TEST_COUNTS[cls]

        train_n = len(group) - test_n

        if train_n != EXPECTED_TRAIN_COUNTS[cls]:

            raise ValueError(
                f"类别{cls}样本数量不符合之前的划分！"
                f"当前训练集={train_n}，"
                f"预期训练集={EXPECTED_TRAIN_COUNTS[cls]}。"
                "请检查是否使用了正确的原始CSV和时间排序方式。"
            )

        train_group = group.iloc[
            :train_n
        ].copy()

        test_group = group.iloc[
            train_n:
        ].copy()

        train_parts.append(train_group)
        test_parts.append(test_group)

        audit_rows.append({

            "品质编码": cls,

            "品质": QUALITY_NAMES[cls],

            "训练样本数": len(train_group),

            "测试样本数": len(test_group),

            "训练首行": int(
                train_group["_source_row"].iloc[0]
            ),

            "训练末行": int(
                train_group["_source_row"].iloc[-1]
            ),

            "测试首行": int(
                test_group["_source_row"].iloc[0]
            ),

            "测试末行": int(
                test_group["_source_row"].iloc[-1]
            )

        })

    train_df = pd.concat(
        train_parts,
        ignore_index=True
    )

    test_df = pd.concat(
        test_parts,
        ignore_index=True
    )

    print("\n训练集分布：")

    print(
        train_df["_target"].value_counts().sort_index()
    )

    print("\n测试集分布：")

    print(
        test_df["_target"].value_counts().sort_index()
    )

    print(
        "\n训练样本总数：",
        len(train_df)
    )

    print(
        "测试样本总数：",
        len(test_df)
    )

    audit_df = pd.DataFrame(
        audit_rows
    )

    return train_df, test_df, audit_df


# ============================================================
# 4. 特征处理
# ============================================================

def prepare_features(
    df,
    features,
    mode="raw"
):

    X = df[features].copy()

    if mode == "zero_as_missing":

        # 零值暂时视为缺失
        X = X.mask(
            X == 0,
            np.nan
        )

    elif mode == "zero_indicator":

        # 原始数值保留
        # 仅对之前确认存在零值的三个传感器增加指示变量

        for sensor in ZERO_INDICATOR_FEATURES:

            if sensor in features:

                X[
                    sensor + "_zero_flag"
                ] = (
                    X[sensor] == 0
                ).astype(int)

    return X


# ============================================================
# 5. 训练集漂移增强
# ============================================================

def augment_training_data(
    X,
    y,
    copies=2,
    gain_range=0.10,
    offset_range=0.05,
    noise_fraction=0.01
):
    """
    仅利用训练集统计量进行数据增强。

    gain_range:
        传感器增益扰动范围

    offset_range:
        相对于训练集IQR的偏移范围

    noise_fraction:
        相对于训练集IQR的随机噪声水平

    原始零值保持不变。
    """

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    values = X.to_numpy(
        dtype=float
    )

    iqr = (
        X.quantile(0.75)
        - X.quantile(0.25)
    ).to_numpy(dtype=float)

    # 避免IQR为0
    iqr = np.where(
        iqr > 0,
        iqr,
        1.0
    )

    augmented_X = []
    augmented_y = []

    for _ in range(copies):

        # 每次模拟一组传感器增益变化
        gain = rng.uniform(
            1 - gain_range,
            1 + gain_range,
            size=(1, values.shape[1])
        )

        # 模拟传感器偏移
        offset = rng.uniform(
            -offset_range,
            offset_range,
            size=(1, values.shape[1])
        ) * iqr

        # 模拟测量噪声
        noise = rng.normal(
            0,
            noise_fraction * iqr,
            size=values.shape
        )

        augmented = (
            values * gain
            + offset
            + noise
        )

        # 保留原始零值状态
        zero_mask = values == 0

        augmented[zero_mask] = 0

        # 传感器读数不能小于0
        augmented = np.maximum(
            augmented,
            0
        )

        augmented_X.append(
            pd.DataFrame(
                augmented,
                columns=X.columns
            )
        )

        augmented_y.append(
            np.asarray(y)
        )

    X_aug = pd.concat(
        augmented_X,
        ignore_index=True
    )

    y_aug = np.concatenate(
        augmented_y
    )

    X_combined = pd.concat(
        [
            X.reset_index(drop=True),
            X_aug
        ],
        ignore_index=True
    )

    y_combined = np.concatenate([
        np.asarray(y),
        y_aug
    ])

    return X_combined, y_combined


# ============================================================
# 6. 模型训练与评价
# ============================================================

def evaluate_model(
    name,
    features,
    train_df,
    test_df,
    mode="raw",
    use_augmentation=False
):

    print("\n" + "=" * 60)

    print("开始实验：", name)

    print("=" * 60)

    y_train = train_df[
        "_target"
    ].astype(int).to_numpy()

    y_test = test_df[
        "_target"
    ].astype(int).to_numpy()

    X_train = prepare_features(
        train_df,
        features,
        mode
    )

    X_test = prepare_features(
        test_df,
        features,
        mode
    )

    # 漂移增强只发生在训练集
    if use_augmentation:

        X_fit, y_fit = augment_training_data(
            X_train,
            y_train
        )

        print(
            "增强后训练样本数：",
            len(X_fit)
        )

    else:

        X_fit = X_train
        y_fit = y_train

    pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "rf",
            RandomForestClassifier(
                **RF_PARAMS
            )
        )

    ])

    pipeline.fit(
        X_fit,
        y_fit
    )

    y_pred = pipeline.predict(
        X_test
    )

    # 四分类指标
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="weighted",
        zero_division=0
    )

    # 变质二分类指标
    actual_spoiled = (
        y_test == 4
    ).astype(int)

    predicted_spoiled = (
        y_pred == 4
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual_spoiled,
        predicted_spoiled,
        labels=[0, 1]
    ).ravel()

    spoiled_precision = precision_score(
        actual_spoiled,
        predicted_spoiled,
        zero_division=0
    )

    spoiled_recall = recall_score(
        actual_spoiled,
        predicted_spoiled,
        zero_division=0
    )

    spoiled_f1 = f1_score(
        actual_spoiled,
        predicted_spoiled,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0
    )

    # 分类报告
    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        target_names=[
            QUALITY_NAMES[c]
            for c in CLASS_LABELS
        ],
        output_dict=True,
        zero_division=0
    )

    print("\nAccuracy：", round(accuracy, 4))
    print("Balanced Accuracy：", round(balanced_acc, 4))
    print("Macro-F1：", round(macro_f1, 4))
    print("Weighted-F1：", round(weighted_f1, 4))

    print("\n变质识别：")

    print(
        "Precision：",
        round(spoiled_precision, 4)
    )

    print(
        "Recall：",
        round(spoiled_recall, 4)
    )

    print(
        "F1：",
        round(spoiled_f1, 4)
    )

    print(
        "Specificity：",
        round(specificity, 4)
    )

    print("\n混淆矩阵：")

    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=CLASS_LABELS
        )
    )

    result = {

        "实验": name,

        "特征数量": X_train.shape[1],

        "Accuracy": accuracy,

        "Balanced Accuracy": balanced_acc,

        "Macro-F1": macro_f1,

        "Weighted-F1": weighted_f1,

        "变质Precision": spoiled_precision,

        "变质Recall": spoiled_recall,

        "变质F1": spoiled_f1,

        "变质Specificity": specificity,

        "TP": tp,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "训练样本数": len(X_fit),

        "测试样本数": len(X_test)

    }

    # 每类评价结果
    class_results = []

    for cls in CLASS_LABELS:

        quality = QUALITY_NAMES[cls]

        class_results.append({

            "实验": name,

            "品质": quality,

            "Precision": report[quality]["precision"],

            "Recall": report[quality]["recall"],

            "F1": report[quality]["f1-score"],

            "样本数": report[quality]["support"]

        })

    # 保存预测结果
    prediction_results = pd.DataFrame({

        "原始行号": test_df[
            "_source_row"
        ].to_numpy(),

        "真实品质编码": y_test,

        "真实品质": [
            QUALITY_NAMES[x]
            for x in y_test
        ],

        "预测品质编码": y_pred,

        "预测品质": [
            QUALITY_NAMES[x]
            for x in y_pred
        ]

    })

    prediction_results.insert(
        0,
        "实验",
        name
    )

    return (
        result,
        class_results,
        prediction_results
    )


# ============================================================
# 7. 执行全部实验
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("FoodGuard——传感器漂移鲁棒性实验")

    print("=" * 65)

    train_df, test_df, audit_df = (
        load_and_split()
    )

    experiment_configs = [

        {
            "name": "A_原始零值基线",
            "features": ALL_FEATURES,
            "mode": "raw",
            "augment": False
        },

        {
            "name": "B_零值转缺失",
            "features": ALL_FEATURES,
            "mode": "zero_as_missing",
            "augment": False
        },

        {
            "name": "C_零值指示变量",
            "features": ALL_FEATURES,
            "mode": "zero_indicator",
            "augment": False
        },

        {
            "name": "D1_删除MQ135",
            "features": [
                f for f in ALL_FEATURES
                if f != "Mq-135"
            ],
            "mode": "raw",
            "augment": False
        },

        {
            "name": "D2_删除MQ4",
            "features": [
                f for f in ALL_FEATURES
                if f != "Mq-4"
            ],
            "mode": "raw",
            "augment": False
        },

        {
            "name": "D3_删除MQ138",
            "features": [
                f for f in ALL_FEATURES
                if f != "Mq-138"
            ],
            "mode": "raw",
            "augment": False
        },

        {
            "name": "D4_同时删除三个传感器",
            "features": [
                f for f in ALL_FEATURES
                if f not in [
                    "Mq-135",
                    "Mq-4",
                    "Mq-138"
                ]
            ],
            "mode": "raw",
            "augment": False
        },

        {
            "name": "E_训练集漂移增强",
            "features": ALL_FEATURES,
            "mode": "raw",
            "augment": True
        }

    ]

    summary_rows = []
    class_rows = []
    prediction_frames = []

    for config in experiment_configs:

        result, class_result, predictions = (
            evaluate_model(
                name=config["name"],
                features=config["features"],
                train_df=train_df,
                test_df=test_df,
                mode=config["mode"],
                use_augmentation=config["augment"]
            )
        )

        summary_rows.append(result)

        class_rows.extend(
            class_result
        )

        prediction_frames.append(
            predictions
        )

    # ========================================================
    # 8. 汇总结果
    # ========================================================

    summary_df = pd.DataFrame(
        summary_rows
    )

    class_df = pd.DataFrame(
        class_rows
    )

    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    baseline = summary_df.iloc[0]

    for metric in [
        "Accuracy",
        "Balanced Accuracy",
        "Macro-F1",
        "Weighted-F1",
        "变质Recall",
        "变质F1",
        "变质Specificity"
    ]:

        summary_df[
            metric + "变化"
        ] = (
            summary_df[metric]
            - baseline[metric]
        )

    # ========================================================
    # 9. 保存文件
    # ========================================================

    summary_df.to_csv(
        OUTPUT_DIR / "drift_robustness_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    class_df.to_csv(
        OUTPUT_DIR / "drift_robustness_by_class.csv",
        index=False,
        encoding="utf-8-sig"
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "drift_robustness_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    audit_df.to_csv(
        OUTPUT_DIR / "drift_robustness_split_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)

    print("FoodGuard漂移鲁棒性实验汇总")

    print("=" * 65)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print("\n实验全部完成！")

    print("\n结果保存位置：")

    print(OUTPUT_DIR)

    print("\n生成文件：")

    print("1. drift_robustness_summary.csv")

    print("2. drift_robustness_by_class.csv")

    print("3. drift_robustness_predictions.csv")

    print("4. drift_robustness_split_audit.csv")


if __name__ == "__main__":

    main()
