
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# =========================================
# 1. 路径配置
# =========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "forecast"

MODEL_DIR = ROOT / "models" / "forecast"

OUTPUT_DIR = ROOT / "outputs" / "forecast_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [10, 30, 60]

LABELS = [1, 2, 3, 4]

CLASS_NAMES = [
    "1-优",
    "2-良",
    "3-合格",
    "4-变质"
]


# =========================================
# 2. 时间顺序划分
# =========================================

def temporal_split(df):

    times = np.sort(df["minutes"].unique())

    val_index = int(len(times) * 0.70)
    test_index = int(len(times) * 0.85)

    val_start = times[val_index]
    test_start = times[test_index]

    # 训练集：训练目标必须早于验证阶段
    train_df = df[
        (df["minutes"] < val_start)
        &
        (df["target_minute"] < val_start)
    ].copy()

    # 验证集：验证目标必须早于测试阶段
    val_df = df[
        (df["minutes"] >= val_start)
        &
        (df["minutes"] < test_start)
        &
        (df["target_minute"] < test_start)
    ].copy()

    # 测试集：最后一个时间段
    test_df = df[
        df["minutes"] >= test_start
    ].copy()

    assert train_df["minutes"].max() < val_start
    assert val_df["minutes"].min() >= val_start

    assert train_df["target_minute"].max() < val_start

    if len(val_df) > 0:
        assert val_df["target_minute"].max() < test_start

    return train_df, val_df, test_df, val_start, test_start


# =========================================
# 3. 模型评价函数
# =========================================


def evaluate_model(y_true, y_pred, current_class=None):

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if len(y_true) != len(y_pred):
        raise ValueError("真实标签与预测标签数量不一致")

    if len(y_true) == 0:
        raise ValueError("评价数据集为空")

    observed_labels = sorted(np.unique(y_true).tolist())

    # 是否覆盖全部四种品质类别
    full_coverage = set(observed_labels) == set(LABELS)

    # 基础Accuracy：只代表当前测试时间段
    accuracy = accuracy_score(y_true, y_pred)

    # 只有四类全部出现，才报告完整四分类指标
    if full_coverage:

        balanced_acc = balanced_accuracy_score(
            y_true, y_pred
        )

        macro_f1_observed = f1_score(
            y_true,
            y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

    else:
        balanced_acc = np.nan
        macro_f1_observed = np.nan

    # 固定四类计算，缺失类别按0分处理
    macro_f1_all = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    result = {
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_acc,
        "Macro F1 (observed)": macro_f1_observed,
        "Macro F1 (all 4)": macro_f1_all,
        "Test Classes": str(observed_labels),
        "Class Coverage": f"{len(observed_labels)}/4",
        "Four-class Evaluation Valid": full_coverage
    }

    # 各类别实际样本数
    for label in LABELS:

        result[f"Class_{label}_Support"] = int(
            np.sum(y_true == label)
        )

    # 品质变化事件评价
    if current_class is not None:

        current_class = np.asarray(
            current_class, dtype=int
        )

        if len(current_class) != len(y_true):
            raise ValueError("当前品质与未来品质样本数量不一致")

        actual_change = y_true != current_class
        predicted_change = y_pred != current_class

        actual_change_count = int(actual_change.sum())
        predicted_change_count = int(predicted_change.sum())

        # 没有真实变化事件时，变化检测F1不可评价
        if actual_change_count == 0:
            change_f1 = np.nan
            change_valid = False
        else:
            change_f1 = f1_score(
                actual_change,
                predicted_change,
                zero_division=0
            )
            change_valid = True

        result["Actual Change Samples"] = actual_change_count

        result["Actual Change Rate"] = round(
            float(actual_change.mean()), 4
        )

        result["Predicted Change Samples"] = predicted_change_count

        result["Change Detection F1"] = change_f1

        result["Change Detection Evaluation Valid"] = change_valid

    # 生成评价说明
    notes = []

    if not full_coverage:
        notes.append(
            f"仅包含类别{observed_labels}，"
            "不能评价完整四分类泛化能力"
        )

    if current_class is not None and actual_change_count == 0:
        notes.append("没有真实品质变化事件，变化检测指标不可评价")

    result["Evaluation Note"] = (
        "；".join(notes) if notes else "四分类评价条件满足"
    )

    return result



# =========================================
# 4. 定义模型
# =========================================

def create_models():

    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }


# =========================================
# 5. 主训练程序
# =========================================

def main():

    print("=" * 65)
    print("FoodGuard——未来食品品质预测模型训练")
    print("=" * 65)

    all_metrics = []
    report_lines = []

    for horizon in HORIZONS:

        print("\n" + "=" * 65)
        print(f"开始训练未来 {horizon} 分钟预测模型")
        print("=" * 65)

        # 读取数据
        data_path = DATA_DIR / f"forecast_{horizon}min.csv"

        df = pd.read_csv(
            data_path,
            encoding="utf-8-sig"
        )

        print("\n原始数据规模：", df.shape)

        # 自动提取100个历史传感器特征
        feature_cols = [
            col for col in df.columns
            if "_lag" in col
        ]

        if len(feature_cols) != 100:
            raise ValueError(
                f"历史传感器特征数量异常：{len(feature_cols)}"
            )

        required_cols = [
            "minutes",
            "target_minute",
            "current_class",
            "target_class"
        ]

        if not set(required_cols).issubset(df.columns):
            raise ValueError("预测数据集缺少必要字段")

        # 数值转换
        for col in feature_cols + required_cols:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        if df[feature_cols + required_cols].isna().any().any():
            raise ValueError("数据存在缺失值，请先检查")

        df["target_class"] = df["target_class"].astype(int)
        df["current_class"] = df["current_class"].astype(int)

        # 验证预测时间跨度
        if not np.all(
            df["target_minute"] - df["minutes"] == horizon
        ):
            raise ValueError("预测时间跨度不正确")

        # 按时间排序
        df = df.sort_values("minutes").reset_index(drop=True)

        # 时间顺序划分
        train_df, val_df, test_df, val_start, test_start = (
            temporal_split(df)
        )

        print("\n数据划分结果：")
        print("训练集：", len(train_df))
        print("验证集：", len(val_df))
        print("测试集：", len(test_df))

        print("验证起点：", val_start)
        print("测试起点：", test_start)

        for name, part in [
            ("训练集", train_df),
            ("验证集", val_df),
            ("测试集", test_df)
        ]:

            print(f"\n{name}未来品质分布：")

            print(
                part["target_class"]
                .value_counts()
                .sort_index()
                .to_dict()
            )

        X_train = train_df[feature_cols]
        y_train = train_df["target_class"]

        X_val = val_df[feature_cols]
        y_val = val_df["target_class"]

        X_test = test_df[feature_cols]
        y_test = test_df["target_class"]

        if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
            raise ValueError("训练集、验证集或测试集为空")

        print("\n训练集实际包含类别：", sorted(y_train.unique()))

        if set(y_train.unique()) != set(LABELS):
            print("警告：训练集没有覆盖全部四种品质类别")

        if set(y_test.unique()) != set(LABELS):
            print(
                "注意：测试集没有覆盖全部四种品质类别，"
                "不能将测试结果解释为完整四分类泛化能力。"
            )

        # =================================
        # 6. 持续性基线
        # =================================

        for split_name, part in [
            ("Validation", val_df),
            ("Test", test_df)
        ]:

            baseline_pred = part["current_class"]

            baseline_result = evaluate_model(
                part["target_class"],
                baseline_pred,
                current_class=part["current_class"]
            )

            all_metrics.append({
                "Horizon": horizon,
                "Model": "Persistence_Baseline",
                "Split": split_name,
                **baseline_result
            })

        # =================================
        # 7. 训练两个模型
        # =================================

        models = create_models()

        for model_name, classifier in models.items():

            print("\n训练模型：", model_name)

            model = Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "classifier",
                    classifier
                )
            ])

            model.fit(
                X_train,
                y_train
            )

            print("训练完成！")

            # 验证集和测试集预测
            for split_name, X_part, y_part, current_part in [
                (
                    "Validation",
                    X_val,
                    y_val,
                    val_df["current_class"]
                ),
                (
                    "Test",
                    X_test,
                    y_test,
                    test_df["current_class"]
                )
]:

                predictions = model.predict(X_part)

                metrics = evaluate_model(
                    y_part,
                    predictions,
                    current_class=current_part
                )

                all_metrics.append({
                    "Horizon": horizon,
                    "Model": model_name,
                    "Split": split_name,
                    **metrics
                })

                print(f"\n{model_name} - {split_name}")

                print(metrics)

                # 保存完整分类报告
                report = classification_report(
                    y_part,
                    predictions,
                    labels=LABELS,
                    target_names=CLASS_NAMES,
                    zero_division=0
                )

                report_lines.append(
                    f"\n{horizon}分钟 - {model_name} - {split_name}\n"
                    + report
                )

                if split_name == "Test":

                    cm = confusion_matrix(
                        y_part,
                        predictions,
                        labels=LABELS
                    )

                    report_lines.append(
                        "\n混淆矩阵：\n" + str(cm)
                    )

            # =================================
            # 8. 保存模型
            # =================================

            model_path = (
                MODEL_DIR /
                f"foodguard_{model_name}_{horizon}min.joblib"
            )

            joblib.dump(
                {
                    "pipeline": model,
                    "features": feature_cols,
                    "horizon": horizon,
                    "class_names": CLASS_NAMES
                },
                model_path
            )

            print("\n模型已保存：", model_path)

            # =================================
            # 9. 保存特征重要性
            # =================================

            rf = model.named_steps["classifier"]

            importance = pd.DataFrame({
                "feature": feature_cols,
                "importance": rf.feature_importances_
            }).sort_values(
                "importance",
                ascending=False
            )

            importance.to_csv(
                OUTPUT_DIR /
                f"importance_{model_name}_{horizon}min.csv",
                index=False,
                encoding="utf-8-sig"
            )

            print("\n前10个重要特征：")

            print(
                importance.head(10).to_string(index=False)
            )

    # =====================================
    # 10. 保存综合评价结果
    # =====================================

    metrics_df = pd.DataFrame(all_metrics)

    metrics_path = (
        OUTPUT_DIR / "forecast_model_comparison.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig"
    )

    report_path = (
        OUTPUT_DIR / "forecast_model_report.txt"
    )

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FoodGuard预测模型训练完成！")
    print("=" * 65)

    print("\n综合模型评价：")

    print(
        metrics_df.to_string(index=False)
    )

    print("\n模型保存目录：", MODEL_DIR)
    print("评价结果：", metrics_path)
    print("详细报告：", report_path)


if __name__ == "__main__":
    main()
