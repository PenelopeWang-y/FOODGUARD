
from pathlib import Path
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import kruskal, mannwhitneyu

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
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

LABELS = [1, 2, 3, 4]

CLASS_NAMES = {
    1: "优",
    2: "良",
    3: "合格",
    4: "变质"
}

RANDOM_STATE = 42


# =====================================================
# 2. 读取数据
# =====================================================

print("=" * 70)
print("FoodGuard——传感器特征差异分析")
print("=" * 70)

if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"找不到训练集：{TRAIN_PATH}\n"
        "请先运行 python .\\src\\prepare_splits.py"
    )

if not TEST_PATH.exists():
    raise FileNotFoundError(
        f"找不到测试集：{TEST_PATH}"
    )


def read_data(path):

    for encoding in ["utf-8-sig", "gbk", "utf-8"]:

        try:
            data = pd.read_csv(
                path,
                encoding=encoding
            )

            data.columns = [
                str(c).replace("\ufeff", "").strip()
                for c in data.columns
            ]

            return data

        except UnicodeDecodeError:
            continue

    raise ValueError(f"无法读取文件：{path}")


train_df = read_data(TRAIN_PATH)
test_df = read_data(TEST_PATH)

required = FEATURES + ["class", "minutes"]

for name, data in [
    ("训练集", train_df),
    ("测试集", test_df)
]:

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{name}缺少字段：{missing}"
        )

    for col in required:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    if data[required].isna().any().any():
        raise ValueError(
            f"{name}存在缺失值或非法数据，请先检查"
        )

    data["class"] = data["class"].astype(int)

    if not set(data["class"].unique()).issubset(LABELS):
        raise ValueError(f"{name}存在非法品质标签")


# 检查时间是否交叉
if not set(train_df["minutes"]).isdisjoint(
    set(test_df["minutes"])
):
    raise ValueError(
        "训练集与测试集存在相同分钟，请重新检查数据划分"
    )

print("\n训练集规模：", train_df.shape)
print("测试集规模：", test_df.shape)

print("\n训练集品质分布：")
print(train_df["class"].value_counts().sort_index())

print("\n测试集品质分布：")
print(test_df["class"].value_counts().sort_index())


# =====================================================
# 3. 各类别传感器统计分析
# =====================================================

print("\n" + "=" * 70)
print("一、各品质类别传感器统计")
print("=" * 70)

statistics = []

for feature in FEATURES:

    for label in LABELS:

        values = train_df.loc[
            train_df["class"] == label,
            feature
        ]

        statistics.append({

            "传感器": feature,

            "品质类别": CLASS_NAMES[label],

            "样本数": len(values),

            "均值": values.mean(),

            "标准差": values.std(),

            "中位数": values.median(),

            "最小值": values.min(),

            "最大值": values.max(),

            "25%分位数": values.quantile(0.25),

            "75%分位数": values.quantile(0.75),

            "零值比例": (values == 0).mean()

        })


stats_df = pd.DataFrame(statistics)

stats_path = (
    OUTPUT_DIR / "feature_statistics_by_class.csv"
)

stats_df.to_csv(
    stats_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n统计结果：")
print(
    stats_df.round(4).to_string(index=False)
)


# =====================================================
# 4. 传感器零值比例分析
# =====================================================

print("\n" + "=" * 70)
print("二、各品质传感器零值比例")
print("=" * 70)

zero_rate = (
    train_df.groupby("class")[FEATURES]
    .apply(lambda x: (x == 0).mean() * 100)
)

zero_rate.index = [
    CLASS_NAMES[int(i)]
    for i in zero_rate.index
]

print(zero_rate.round(2))

zero_rate.to_csv(
    OUTPUT_DIR / "feature_zero_rate_by_class.csv",
    encoding="utf-8-sig"
)


# =====================================================
# 5. 四分类箱线图
# =====================================================

print("\n" + "=" * 70)
print("三、生成传感器品质分布箱线图")
print("=" * 70)

fig, axes = plt.subplots(
    2,
    5,
    figsize=(21, 10)
)

axes = axes.flatten()

plot_labels = [
    CLASS_NAMES[i] for i in LABELS
]

for i, feature in enumerate(FEATURES):

    ax = axes[i]

    data = [
        train_df.loc[
            train_df["class"] == label,
            feature
        ].values

        for label in LABELS
    ]

    ax.boxplot(
        data,
        showfliers=False
    )

    ax.set_xticks(
        range(1, 5)
    )

    ax.set_xticklabels(
        plot_labels,
        rotation=20
    )

    ax.set_title(
        feature,
        fontsize=11
    )

    ax.set_ylabel("Sensor value")

    ax.grid(
        axis="y",
        alpha=0.25
    )

fig.suptitle(
    "FoodGuard - Sensor Distribution by Quality",
    fontsize=17
)

plt.tight_layout()

boxplot_path = (
    OUTPUT_DIR / "class_feature_boxplots.png"
)

plt.savefig(
    boxplot_path,
    dpi=250,
    bbox_inches="tight"
)

plt.close()

print("箱线图已保存：", boxplot_path)


# =====================================================
# 6. 特征相关性分析
# =====================================================

print("\n" + "=" * 70)
print("四、传感器相关性分析")
print("=" * 70)

corr = train_df[FEATURES].corr(
    method="spearman"
)

print("\nSpearman相关系数矩阵：")
print(corr.round(3))

corr.to_csv(
    OUTPUT_DIR / "sensor_spearman_correlation.csv",
    encoding="utf-8-sig"
)

fig, ax = plt.subplots(
    figsize=(11, 9)
)

im = ax.imshow(
    corr.values,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(FEATURES)))
ax.set_yticks(range(len(FEATURES)))

ax.set_xticklabels(
    FEATURES,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(FEATURES)

for i in range(len(FEATURES)):

    for j in range(len(FEATURES)):

        ax.text(
            j,
            i,
            f"{corr.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

fig.colorbar(
    im,
    ax=ax,
    label="Spearman correlation"
)

ax.set_title(
    "Sensor Spearman Correlation"
)

plt.tight_layout()

corr_path = (
    OUTPUT_DIR / "sensor_correlation_heatmap.png"
)

plt.savefig(
    corr_path,
    dpi=250,
    bbox_inches="tight"
)

plt.close()

print("相关性热力图已保存：", corr_path)


# =====================================================
# 7. 品质类别整体差异显著性分析
# =====================================================

print("\n" + "=" * 70)
print("五、不同品质类别的传感器差异")
print("=" * 70)

significance_results = []

pairwise_results = []

for feature in FEATURES:

    groups = [
        train_df.loc[
            train_df["class"] == label,
            feature
        ].dropna().values

        for label in LABELS
    ]

    # Kruskal-Wallis整体检验
    try:

        statistic, p_value = kruskal(*groups)

    except ValueError:

        statistic = np.nan
        p_value = np.nan

    significance_results.append({

        "传感器": feature,

        "Kruskal统计量": statistic,

        "P值": p_value,

        "是否显著(P<0.05)": (
            p_value < 0.05
            if np.isfinite(p_value)
            else False
        )

    })

    # 两两比较
    raw_pair_p = []

    current_pairs = []

    for a, b in itertools.combinations(LABELS, 2):

        x = train_df.loc[
            train_df["class"] == a,
            feature
        ].dropna()

        y = train_df.loc[
            train_df["class"] == b,
            feature
        ].dropna()

        _, p = mannwhitneyu(
            x,
            y,
            alternative="two-sided"
        )

        raw_pair_p.append(p)

        current_pairs.append((a, b))

    # Holm多重检验校正
    raw_pair_p = np.asarray(raw_pair_p)

    order = np.argsort(raw_pair_p)

    adjusted = np.empty_like(raw_pair_p)

    running_max = 0.0

    m = len(raw_pair_p)

    for rank, idx in enumerate(order):

        corrected = min(
            1.0,
            (m - rank) * raw_pair_p[idx]
        )

        running_max = max(
            running_max,
            corrected
        )

        adjusted[idx] = running_max

    for idx, (a, b) in enumerate(current_pairs):

        pairwise_results.append({

            "传感器": feature,

            "类别A": CLASS_NAMES[a],

            "类别B": CLASS_NAMES[b],

            "原始P值": raw_pair_p[idx],

            "Holm校正P值": adjusted[idx],

            "是否显著": adjusted[idx] < 0.05

        })


significance_df = pd.DataFrame(
    significance_results
)

pairwise_df = pd.DataFrame(
    pairwise_results
)

significance_df = significance_df.sort_values(
    "P值"
)

pairwise_df.to_csv(
    OUTPUT_DIR / "pairwise_class_tests.csv",
    index=False,
    encoding="utf-8-sig"
)

significance_df.to_csv(
    OUTPUT_DIR / "feature_significance_tests.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n整体类别差异检验：")
print(significance_df.to_string(index=False))

print("\n两两比较结果：")
print(pairwise_df.to_string(index=False))


# =====================================================
# 8. 训练随机森林
# =====================================================

print("\n" + "=" * 70)
print("六、随机森林特征重要性分析")
print("=" * 70)

X_train = train_df[FEATURES]
y_train = train_df["class"]

X_test = test_df[FEATURES]
y_test = test_df["class"]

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

            random_state=RANDOM_STATE,

            n_jobs=-1

        )
    )

])

print("\n开始训练模型...")

model.fit(
    X_train,
    y_train
)

pred = model.predict(X_test)

print("模型训练完成！")


# =====================================================
# 9. 模型评价
# =====================================================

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

print("\n四分类评价：")

print(f"Accuracy: {accuracy:.4f}")

print(f"Balanced Accuracy: {balanced_acc:.4f}")

print(f"Macro-F1: {macro_f1:.4f}")

print("\n分类报告：")

report = classification_report(
    y_test,
    pred,
    labels=LABELS,
    target_names=plot_labels,
    zero_division=0
)

print(report)

print("\n混淆矩阵：")

cm = confusion_matrix(
    y_test,
    pred,
    labels=LABELS
)

print(cm)


# =====================================================
# 10. 随机森林内部特征重要性
# =====================================================

classifier = model.named_steps["classifier"]

rf_importance = classifier.feature_importances_


# =====================================================
# 11. 测试集Permutation Importance
# =====================================================

print("\n开始计算Permutation Importance...")

perm = permutation_importance(

    model,

    X_test,

    y_test,

    scoring="f1_macro",

    n_repeats=10,

    random_state=RANDOM_STATE,

    n_jobs=1

)

print("Permutation Importance计算完成！")


# =====================================================
# 12. 汇总重要性
# =====================================================

importance_df = pd.DataFrame({

    "传感器": FEATURES,

    "RF内部重要性": rf_importance,

    "Permutation重要性均值": perm.importances_mean,

    "Permutation重要性标准差": perm.importances_std

})

importance_df = importance_df.sort_values(
    "Permutation重要性均值",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "rf_feature_importance.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n特征重要性排名：")

print(
    importance_df.round(5).to_string(index=False)
)


# =====================================================
# 13. 特征重要性图
# =====================================================

plot_df = importance_df.sort_values(
    "Permutation重要性均值"
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(16, 7)
)

axes[0].barh(
    plot_df["传感器"],
    plot_df["RF内部重要性"]
)

axes[0].set_title(
    "Random Forest Feature Importance"
)

axes[0].set_xlabel("Importance")

axes[1].barh(
    plot_df["传感器"],
    plot_df["Permutation重要性均值"],
    xerr=plot_df["Permutation重要性标准差"]
)

axes[1].axvline(
    0,
    linestyle="--",
    alpha=0.5
)

axes[1].set_title(
    "Permutation Importance (Test Macro-F1)"
)

axes[1].set_xlabel("Decrease in Macro-F1")

plt.tight_layout()

importance_path = (
    OUTPUT_DIR / "feature_importance_comparison.png"
)

plt.savefig(
    importance_path,
    dpi=250,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 14. 品质类别均值热力图
# =====================================================

mean_matrix = train_df.groupby(
    "class"
)[FEATURES].mean().T

# 每个传感器内部标准化
row_mean = mean_matrix.mean(axis=1)

row_std = mean_matrix.std(axis=1).replace(
    0,
    np.nan
)

normalized = mean_matrix.sub(
    row_mean,
    axis=0
).div(
    row_std,
    axis=0
).fillna(0)

fig, ax = plt.subplots(
    figsize=(10, 8)
)

im = ax.imshow(
    normalized.values,
    aspect="auto",
    cmap="coolwarm"
)

ax.set_xticks(range(4))

ax.set_xticklabels(plot_labels)

ax.set_yticks(range(len(FEATURES)))

ax.set_yticklabels(FEATURES)

for i in range(len(FEATURES)):

    for j in range(4):

        ax.text(
            j,
            i,
            f"{normalized.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

fig.colorbar(
    im,
    ax=ax,
    label="Standardized class mean"
)

ax.set_title(
    "Sensor Profiles Across Quality Classes"
)

plt.tight_layout()

mean_heatmap_path = (
    OUTPUT_DIR / "class_mean_heatmap.png"
)

plt.savefig(
    mean_heatmap_path,
    dpi=250,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 15. 保存实验总结
# =====================================================

summary_lines = [

    "FoodGuard——传感器特征差异分析报告",

    "=" * 60,

    "",

    f"训练样本数：{len(train_df)}",

    f"测试样本数：{len(test_df)}",

    "",

    "一、四分类模型指标",

    f"Accuracy：{accuracy:.4f}",

    f"Balanced Accuracy：{balanced_acc:.4f}",

    f"Macro-F1：{macro_f1:.4f}",

    "",

    "二、特征重要性排名",

    importance_df.to_string(index=False),

    "",

    "三、整体类别差异检验",

    significance_df.to_string(index=False),

    "",

    "四、模型分类报告",

    report,

    "",

    "五、实验说明",

    "特征统计与显著性分析使用训练集。",

    "随机森林仅在训练集拟合。",

    "Permutation Importance使用独立测试集评价。",

    "零值保留为真实观测值，不自动视为缺失值。",

    "统计显著性检验为探索性分析，时间序列样本可能存在自相关。",

    "本实验不将统计显著性直接解释为因果关系。"

]

report_path = (
    OUTPUT_DIR / "feature_analysis_report.txt"
)

report_path.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)


# =====================================================
# 16. 完成
# =====================================================

print("\n" + "=" * 70)
print("FoodGuard传感器特征分析全部完成！")
print("=" * 70)

print("\n生成文件：")

for file in [
    "feature_statistics_by_class.csv",
    "feature_zero_rate_by_class.csv",
    "class_feature_boxplots.png",
    "sensor_spearman_correlation.csv",
    "sensor_correlation_heatmap.png",
    "feature_significance_tests.csv",
    "pairwise_class_tests.csv",
    "rf_feature_importance.csv",
    "feature_importance_comparison.png",
    "class_mean_heatmap.png",
    "feature_analysis_report.txt"
]:

    print(
        OUTPUT_DIR / file
    )

print("\n四分类模型指标：")

print(f"Accuracy：{accuracy:.4f}")
print(f"Balanced Accuracy：{balanced_acc:.4f}")
print(f"Macro-F1：{macro_f1:.4f}")

print("\n下一步：分析哪些传感器最能区分良、合格和变质。")
