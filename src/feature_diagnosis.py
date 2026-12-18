
# -*- coding: utf-8 -*-
"""
FoodGuard：四分类传感器特征诊断
1. 四类品质传感器统计
2. 训练集Kruskal-Wallis检验
3. 特征区分能力排序
4. 训练集和测试集分布对比
5. 传感器相关性分析
6. PCA降维可视化

不修改原始数据，不重新划分训练集和测试集。
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS"
]
plt.rcParams["axes.unicode_minus"] = False

from scipy.stats import kruskal
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")


# =====================================================
# 一、基础设置
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

CLASS_NAMES = {
    1: "优",
    2: "良",
    3: "合格",
    4: "变质"
}

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "feature_diagnosis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 二、自动寻找训练集和测试集
# =====================================================

def find_csv(filename):

    candidates = list(PROJECT_ROOT.rglob(filename))

    if not candidates:
        raise FileNotFoundError(
            f"没有找到文件：{filename}\n"
            f"搜索目录：{PROJECT_ROOT}"
        )

    if len(candidates) > 1:
        exact = [
            p for p in candidates
            if p.name.lower() == filename.lower()
        ]

        if len(exact) == 1:
            candidates = exact
        else:
            raise RuntimeError(
                f"找到多个 {filename}，请检查：\n"
                + "\n".join(str(p) for p in candidates)
            )

    print(f"找到文件：{candidates[0]}")
    return candidates[0]


TRAIN_PATH = find_csv("train_classwise_blocked.csv")
TEST_PATH = find_csv("test_classwise_blocked.csv")


# =====================================================
# 三、读取数据
# =====================================================

def read_data(path):

    for encoding in ["utf-8-sig", "utf-8", "gbk"]:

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

# 统一标签列名称
for df in [train_df, test_df]:

    class_col = next(
        (c for c in df.columns if c.lower() == "class"),
        None
    )

    if class_col is None:
        raise ValueError("数据中没有找到 class 标签列")

    if class_col != "class":
        df.rename(
            columns={class_col: "class"},
            inplace=True
        )

    missing = [
        f for f in FEATURES
        if f not in df.columns
    ]

    if missing:
        raise ValueError(
            f"数据缺少传感器列：{missing}"
        )

    for col in FEATURES:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df["class"] = pd.to_numeric(
        df["class"],
        errors="coerce"
    )

    df.dropna(subset=["class"], inplace=True)

train_df["class"] = train_df["class"].astype(int)
test_df["class"] = test_df["class"].astype(int)

print("\n数据读取完成")
print("训练集规模：", train_df.shape)
print("测试集规模：", test_df.shape)

print("\n训练集品质分布：")
print(train_df["class"].value_counts().sort_index())

print("\n测试集品质分布：")
print(test_df["class"].value_counts().sort_index())


# =====================================================
# 四、四类品质的传感器统计
# =====================================================

print("\n开始计算四类品质传感器统计...")

stats = []

for label in sorted(train_df["class"].unique()):

    subset = train_df[
        train_df["class"] == label
    ]

    for feature in FEATURES:

        values = subset[feature].dropna()

        stats.append({
            "品质编码": label,
            "品质": CLASS_NAMES.get(label, str(label)),
            "传感器": feature,
            "样本数": len(values),
            "均值": values.mean(),
            "标准差": values.std(),
            "中位数": values.median(),
            "Q25": values.quantile(0.25),
            "Q75": values.quantile(0.75),
            "IQR": (
                values.quantile(0.75)
                - values.quantile(0.25)
            ),
            "零值比例": (values == 0).mean()
        })

stats_df = pd.DataFrame(stats)

stats_df.to_csv(
    OUTPUT_DIR / "01_四类传感器统计.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 五、Kruskal-Wallis检验
# 只使用训练集，避免测试集信息参与特征筛选
# =====================================================

print("\n开始Kruskal-Wallis检验...")

kruskal_results = []

for feature in FEATURES:

    groups = []

    for label in sorted(train_df["class"].unique()):

        values = train_df.loc[
            train_df["class"] == label,
            feature
        ].dropna().values

        if len(values) > 0:
            groups.append(values)

    if len(groups) >= 2:

        h_stat, p_value = kruskal(*groups)

    else:
        h_stat, p_value = np.nan, np.nan

    kruskal_results.append({
        "传感器": feature,
        "Kruskal统计量": h_stat,
        "P值": p_value,
        "是否显著": (
            p_value < 0.05
            if not np.isnan(p_value)
            else False
        )
    })

kruskal_df = pd.DataFrame(kruskal_results)

kruskal_df.to_csv(
    OUTPUT_DIR / "02_Kruskal检验.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 六、特征区分能力排序
# =====================================================

print("\n开始特征区分能力分析...")

X_train = train_df[FEATURES].copy()
y_train = train_df["class"].copy()

imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)

# 方差分析
f_scores, f_pvalues = f_classif(
    X_train_imputed,
    y_train
)

# 互信息
mi_scores = mutual_info_classif(
    X_train_imputed,
    y_train,
    random_state=42
)

ranking_df = pd.DataFrame({
    "传感器": FEATURES,
    "ANOVA_F值": f_scores,
    "ANOVA_P值": f_pvalues,
    "互信息": mi_scores
})

ranking_df = ranking_df.merge(
    kruskal_df,
    on="传感器",
    how="left"
)

ranking_df = ranking_df.sort_values(
    "互信息",
    ascending=False
)

ranking_df.to_csv(
    OUTPUT_DIR / "03_特征区分能力排名.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 七、训练集与测试集传感器分布对比
# =====================================================

print("\n开始训练集和测试集分布对比...")

distribution_results = []

for label in sorted(train_df["class"].unique()):

    for feature in FEATURES:

        tr = train_df.loc[
            train_df["class"] == label,
            feature
        ].dropna()

        te = test_df.loc[
            test_df["class"] == label,
            feature
        ].dropna()

        if len(tr) == 0 or len(te) == 0:
            continue

        tr_median = tr.median()
        te_median = te.median()

        distribution_results.append({

            "品质": CLASS_NAMES.get(label, str(label)),
            "传感器": feature,

            "训练样本数": len(tr),
            "测试样本数": len(te),

            "训练均值": tr.mean(),
            "测试均值": te.mean(),

            "训练中位数": tr_median,
            "测试中位数": te_median,

            "中位数变化": te_median - tr_median,

            "训练IQR": (
                tr.quantile(0.75)
                - tr.quantile(0.25)
            ),

            "测试IQR": (
                te.quantile(0.75)
                - te.quantile(0.25)
            ),

            "训练零值比例": (tr == 0).mean(),
            "测试零值比例": (te == 0).mean(),

            "零值比例变化": (
                (te == 0).mean()
                - (tr == 0).mean()
            )
        })

distribution_df = pd.DataFrame(
    distribution_results
)

distribution_df.to_csv(
    OUTPUT_DIR / "04_训练测试分布对比.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 八、传感器相关性分析
# =====================================================

print("\n开始相关性分析...")

corr = pd.DataFrame(
    X_train_imputed,
    columns=FEATURES
).corr(method="spearman")

corr.to_csv(
    OUTPUT_DIR / "05_传感器相关性.csv",
    encoding="utf-8-sig"
)

plt.figure(figsize=(11, 9))

plt.imshow(
    corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Spearman Correlation")

plt.xticks(
    range(len(FEATURES)),
    FEATURES,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(FEATURES)),
    FEATURES
)

plt.title("FoodGuard Sensor Correlation")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_传感器相关性热力图.png",
    dpi=300
)

plt.close()


# =====================================================
# 九、PCA降维分析
# 仅在训练集上拟合，再投影测试集
# =====================================================

print("\n开始PCA分析...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train_imputed
)

# 测试集使用训练集的中位数和标准化参数
X_test_imputed = imputer.transform(
    test_df[FEATURES]
)

X_test_scaled = scaler.transform(
    X_test_imputed
)

pca = PCA(n_components=2)

train_pca = pca.fit_transform(
    X_train_scaled
)

test_pca = pca.transform(
    X_test_scaled
)

print(
    "PCA累计解释方差：",
    pca.explained_variance_ratio_.sum()
)

# 为了绘图清晰，每类最多抽取部分样本
rng = np.random.RandomState(42)

plt.figure(figsize=(11, 8))

for label in sorted(train_df["class"].unique()):

    train_indices = np.where(
        train_df["class"].values == label
    )[0]

    test_indices = np.where(
        test_df["class"].values == label
    )[0]

    if len(train_indices) > 1200:
        train_indices = rng.choice(
            train_indices,
            1200,
            replace=False
        )

    if len(test_indices) > 500:
        test_indices = rng.choice(
            test_indices,
            500,
            replace=False
        )

    name = CLASS_NAMES.get(label, str(label))

    plt.scatter(
        train_pca[train_indices, 0],
        train_pca[train_indices, 1],
        alpha=0.30,
        s=12,
        label=f"{name}-训练集"
    )

    plt.scatter(
        test_pca[test_indices, 0],
        test_pca[test_indices, 1],
        alpha=0.65,
        s=20,
        marker="x",
        label=f"{name}-测试集"
    )

plt.xlabel(
    f"PC1 ({pca.explained_variance_ratio_[0]:.2%})"
)

plt.ylabel(
    f"PC2 ({pca.explained_variance_ratio_[1]:.2%})"
)

plt.title("FoodGuard Four-Class PCA")

plt.legend(
    fontsize=8,
    ncol=2
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_PCA四分类分布.png",
    dpi=300
)

plt.close()


# =====================================================
# 十、生成特征排名图
# =====================================================

plt.figure(figsize=(10, 6))

plot_df = ranking_df.sort_values(
    "互信息",
    ascending=True
)

plt.barh(
    plot_df["传感器"],
    plot_df["互信息"]
)

plt.xlabel("Mutual Information")

plt.title("Sensor Discrimination Ranking")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_特征区分能力排名.png",
    dpi=300
)

plt.close()


# =====================================================
# 十一、生成实验报告
# =====================================================

report_path = OUTPUT_DIR / "feature_diagnosis_report.txt"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write("=" * 65 + "\n")
    f.write("FoodGuard 四分类传感器特征诊断报告\n")
    f.write("=" * 65 + "\n\n")

    f.write(f"训练样本数：{len(train_df)}\n")
    f.write(f"测试样本数：{len(test_df)}\n")
    f.write(f"传感器数量：{len(FEATURES)}\n\n")

    f.write("一、训练集品质分布\n")
    f.write(
        train_df["class"].value_counts()
        .sort_index().to_string()
    )

    f.write("\n\n二、Kruskal-Wallis检验\n")
    f.write(
        kruskal_df.to_string(index=False)
    )

    f.write("\n\n三、特征区分能力排名\n")
    f.write(
        ranking_df.to_string(index=False)
    )

    f.write("\n\n四、PCA解释方差\n")
    f.write(
        str(pca.explained_variance_ratio_)
    )

    f.write(
        "\n累计解释方差："
        + str(pca.explained_variance_ratio_.sum())
    )

    f.write("\n\n五、实验注意事项\n")
    f.write(
        "特征统计和特征筛选仅使用训练集。\n"
        "PCA仅在训练集拟合，测试集使用训练集变换参数。\n"
        "零值比例仅作为数据特征记录，不预设零值的真实含义。\n"
        "显著性检验结果不等于因果关系，也不代表特征具有实际预测价值。\n"
    )

print("\n" + "=" * 65)
print("FoodGuard 特征诊断完成！")
print("=" * 65)

print("\n结果保存目录：")
print(OUTPUT_DIR)

print("\n生成文件：")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)
