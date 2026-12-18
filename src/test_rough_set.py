from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from rough_set import (
    fit_rough_set_model,
    predict_rough_regions,
    prepare_rough_set_data
)

# 1. 路径
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "minute_data.csv"

OUTPUT_DIR = ROOT / "outputs" / "rough_set"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. 读取真实数据
df = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig"
)

df = df.sort_values("minutes").reset_index(drop=True)

# 3. 按时间顺序划分
split = int(len(df) * 0.8)


# =====================================
# 按品质类别进行时间顺序划分
# 用于粗糙集诊断分类验证
# =====================================

train_parts = []
test_parts = []

df["class"] = pd.to_numeric(
    df["class"],
    errors="coerce"
)

df["minutes"] = pd.to_numeric(
    df["minutes"],
    errors="coerce"
)

df = df.dropna(
    subset=["class", "minutes"]
).copy()

df["class"] = df["class"].astype(int)

for label, group in df.groupby("class"):

    group = group.sort_values(
        "minutes"
    ).copy()

    minute_values = sorted(
        group["minutes"].unique()
    )

    if len(minute_values) < 2:
        raise ValueError(
            f"class={label} 时间点不足，无法划分"
        )

    split_index = int(
        len(minute_values) * 0.8
    )

    split_index = max(
        1,
        min(split_index, len(minute_values) - 1)
    )

    train_minutes = minute_values[:split_index]
    test_minutes = minute_values[split_index:]

    train_parts.append(
        group[
            group["minutes"].isin(train_minutes)
        ]
    )

    test_parts.append(
        group[
            group["minutes"].isin(test_minutes)
        ]
    )

train_df = pd.concat(
    train_parts,
    ignore_index=True
)

test_df = pd.concat(
    test_parts,
    ignore_index=True
)

print("\n训练集原始四分类分布：")
print(train_df["class"].value_counts().sort_index())

print("\n测试集原始四分类分布：")
print(test_df["class"].value_counts().sort_index())


# 4. 训练粗糙集规则
model = fit_rough_set_model(train_df)

print("\n离散化阈值：")
print(model["thresholds"])

print("\n最小属性约简：")
print(model["reducts"])

print("\n最终使用属性：")
print(model["attrs"])

print("\n提取规则数量：")
print(len(model["rules"]))

# 5. 对测试集进行预测
pred_df = predict_rough_regions(
    model,
    test_df
)
# ==========================================
# 补充测试集真实品质标签
# ==========================================

if len(pred_df) != len(test_df):
    raise ValueError(
        "预测结果数量与测试集数量不一致，不能直接匹配真实标签"
    )

pred_df = pred_df.reset_index(drop=True)

actual_class = pd.to_numeric(
    test_df["class"].reset_index(drop=True),
    errors="coerce"
)

if actual_class.isna().any():
    raise ValueError("测试集class字段存在非法值")

class_mapping = {
    1: "非变质",
    2: "非变质",
    3: "非变质",
    4: "变质"
}

if not actual_class.isin(class_mapping.keys()).all():
    raise ValueError("测试集存在未知品质类别")

pred_df["真实品质"] = (
    actual_class.map(class_mapping).to_numpy()
)

print("\n真实品质标签补充完成：")
print(pred_df["真实品质"].value_counts())
# ==========================================
# 5.1 训练规则库泛化能力审计
# ==========================================

print("\n" + "=" * 60)
print("FoodGuard——粗糙集规则库泛化能力审计")
print("=" * 60)

# 读取训练阶段得到的属性和规则
selected_attrs = model["attrs"]
rules = model["rules"]

print("\n训练阶段使用的约简属性：")
print(selected_attrs)

print("\n训练阶段规则数量：")
print(len(rules))

# ------------------------------------------
# 1. 提取测试集的属性组合
# ------------------------------------------

test_keys = []

for _, row in pred_df.iterrows():

    key = tuple(
        str(row[attr])
        for attr in selected_attrs
    )

    test_keys.append(key)

# ------------------------------------------
# 2. 检查测试样本能否匹配训练规则
# ------------------------------------------

matched_regions = []

for key in test_keys:

    if key in rules:
        matched_regions.append(rules[key])
    else:
        matched_regions.append(None)

pred_df["训练规则匹配结果"] = [
    region if region is not None else "规则库外"
    for region in matched_regions
]

matched_mask = pd.Series(
    [region is not None for region in matched_regions],
    index=pred_df.index
)

matched_count = int(matched_mask.sum())

unmatched_count = len(pred_df) - matched_count

rule_coverage = (
    matched_count / len(pred_df)
    if len(pred_df) > 0 else 0
)

print("\n========== 规则库覆盖情况 ==========")

print("测试样本总数：", len(pred_df))

print("匹配训练规则的样本数：", matched_count)

print("未匹配训练规则的样本数：", unmatched_count)

print(f"规则库覆盖率：{rule_coverage:.4f}")

# ------------------------------------------
# 3. 检查规则库外的属性组合
# ------------------------------------------

unseen_keys = [
    key for key in test_keys
    if key not in rules
]

print("\n========== 未知属性组合分析 ==========")

if unseen_keys:

    unseen_summary = (
        pd.Series(unseen_keys)
        .value_counts()
        .rename_axis("未知属性组合")
        .reset_index(name="样本数量")
    )

    print("未知属性组合数量：", len(unseen_summary))

    print(unseen_summary.to_string(index=False))

else:

    print("测试集没有出现训练规则库之外的属性组合。")

# ------------------------------------------
# 4. 检查规则判定一致性
# ------------------------------------------

if matched_mask.any():

    consistency = (
        pred_df.loc[
            matched_mask,
            "训练规则匹配结果"
        ]
        ==
        pred_df.loc[
            matched_mask,
            "分域结果"
        ]
    ).mean()

    print("\n========== 规则判定一致性 ==========")

    print(f"规则判定一致率：{consistency:.4f}")

else:

    consistency = 0.0

    print("\n没有匹配到训练规则的测试样本。")

# ------------------------------------------
# 5. 不同真实品质的规则覆盖情况
# ------------------------------------------

print("\n========== 不同品质的规则覆盖情况 ==========")

print(
    pd.crosstab(
        pred_df["真实品质"],
        pred_df["训练规则匹配结果"]
    )
)

# ------------------------------------------
# 6. 保存规则库审计结果
# ------------------------------------------

audit_columns = [
    "真实品质",
    "分域结果",
    "训练规则匹配结果"
] + selected_attrs

audit_result = pred_df[
    audit_columns
].copy()

audit_path = (
    OUTPUT_DIR / "rule_generalization_audit.csv"
)

audit_result.to_csv(
    audit_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n规则库审计结果已保存：")
print(audit_path)

# 6. 获取测试集真实标签
actual_df = prepare_rough_set_data(
    test_df,
    thresholds=model["thresholds"],
    require_target=True
)

pred_df["真实品质"] = actual_df["quality"].values

# =====================================
# 额外审计：检查测试集类别是否失衡
# =====================================

print("\n========== 数据分布审计 ==========")

print("\n训练集原始四分类分布：")
print(train_df["class"].value_counts().sort_index())

print("\n测试集原始四分类分布：")
print(test_df["class"].value_counts().sort_index())

print("\n测试集二分类真实标签分布：")
print(pred_df["真实品质"].value_counts())

print("\n三域结果与真实品质交叉表：")
print(
    pd.crosstab(
        pred_df["分域结果"],
        pred_df["真实品质"]
    )
)

print("\nMQ2与MQ135离散属性组合：")
# 根据模型实际约简属性动态统计
group_cols = model["attrs"] + ["分域结果"]

print("\n全部约简属性组合及三域判定：")

combination_stats = (
    pred_df.groupby(
        group_cols,
        dropna=False
    )
    .size()
    .reset_index(name="样本数量")
    .sort_values("样本数量", ascending=False)
)

print(combination_stats.to_string(index=False))

# 7. 评价三域判定结果
print("\n三域判定分布：")

print(
    pred_df["分域结果"].value_counts()
)

known = pred_df["分域结果"].isin(
    ["正域", "负域"]
)

actual_spoiled = (
    pred_df["真实品质"] == "变质"
)

predicted_spoiled = (
    pred_df["分域结果"] == "正域"
)

coverage = known.mean()

print("\n确定判定覆盖率：")
print(f"{coverage:.4f}")

if known.any():

    accuracy = (
        predicted_spoiled[known]
        == actual_spoiled[known]
    ).mean()

    print("\n确定判定样本准确率：")
    print(f"{accuracy:.4f}")

else:

    print("\n没有确定判定样本，全部进入边界域。")


# =====================================================
# 8. 属性约简稳定性实验：10次重复分层随机划分
# =====================================================

print("\n" + "=" * 65)
print("FoodGuard——粗糙集属性约简稳定性实验")
print("=" * 65)

# -----------------------------------------------------
# 1. 准备完整数据集
# -----------------------------------------------------

# 原训练集与测试集合并，重新进行独立划分
all_df = pd.concat(
    [train_df, test_df],
    ignore_index=True
).copy()

all_df["class"] = pd.to_numeric(
    all_df["class"],
    errors="coerce"
)

if all_df["class"].isna().any():
    raise ValueError("完整数据集存在非法品质标签")

all_df["class"] = all_df["class"].astype(int)

if set(all_df["class"].unique()) != {1, 2, 3, 4}:
    raise ValueError("完整数据集品质类别不完整")

print("\n完整数据集样本数：", len(all_df))

print("\n完整数据集品质分布：")
print(
    all_df["class"]
    .value_counts()
    .sort_index()
)

# -----------------------------------------------------
# 2. 设置实验参数
# -----------------------------------------------------

RANDOM_SEEDS = list(range(2026, 2036))

TEST_SIZE = 0.2

ALL_ATTRS = [
    "MQ2_state",
    "MQ3_state",
    "MQ135_state"
]

records = []

# 属性被最终选中的次数
selected_frequency = {
    attr: 0 for attr in ALL_ATTRS
}

# 属性出现在所有最小约简候选中的次数
candidate_frequency = {
    attr: 0 for attr in ALL_ATTRS
}

# -----------------------------------------------------
# 3. 重复进行10次实验
# -----------------------------------------------------

for run_id, seed in enumerate(RANDOM_SEEDS, start=1):

    print("\n" + "=" * 65)
    print(f"第 {run_id}/10 次实验，随机种子：{seed}")
    print("=" * 65)

    # 分层随机划分
    train_fold, test_fold = train_test_split(
        all_df,
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=all_df["class"]
    )

    train_fold = train_fold.reset_index(drop=True)
    test_fold = test_fold.reset_index(drop=True)

    # 检查数据分布
    print("训练样本：", len(train_fold))
    print("测试样本：", len(test_fold))

    # -------------------------------------------------
    # 4. 重新训练粗糙集模型
    # -------------------------------------------------

    fold_model = fit_rough_set_model(
        train_fold
    )

    selected_attrs = fold_model["attrs"]

    reducts = fold_model["reducts"]

    rules = fold_model["rules"]

    print("\n本次最小属性约简：")
    print(reducts)

    print("\n本次最终使用属性：")
    print(selected_attrs)

    print("\n本次规则数量：")
    print(len(rules))

    # 统计最终选中属性
    for attr in selected_attrs:
        selected_frequency[attr] += 1

    # 统计所有最小约简候选中的属性
    for attr in ALL_ATTRS:
        if any(
            attr in reduct
            for reduct in reducts
        ):
            candidate_frequency[attr] += 1

    # -------------------------------------------------
    # 5. 测试集预测
    # -------------------------------------------------

    fold_pred = predict_rough_regions(
        fold_model,
        test_fold
    )

    fold_pred = fold_pred.reset_index(drop=True)

    if len(fold_pred) != len(test_fold):
        raise ValueError("预测数量与测试集数量不一致")

    if "分域结果" not in fold_pred.columns:
        raise ValueError("预测结果缺少分域结果字段")

    # 添加真实品质
    actual_class = pd.to_numeric(
        test_fold["class"].reset_index(drop=True),
        errors="coerce"
    )

    if actual_class.isna().any():
        raise ValueError("测试集存在非法品质标签")

    actual_spoiled = actual_class.eq(4)

    # -------------------------------------------------
    # 6. 计算规则库覆盖率
    # -------------------------------------------------

    for attr in selected_attrs:

        if attr not in fold_pred.columns:
            raise ValueError(
                f"预测结果缺少约简属性：{attr}"
            )

    test_keys = [
        tuple(
            str(row[attr])
            for attr in selected_attrs
        )
        for _, row in fold_pred.iterrows()
    ]

    matched = [
        key in rules
        for key in test_keys
    ]

    rule_coverage = np.mean(matched)

    unknown_count = len(matched) - sum(matched)

    # -------------------------------------------------
    # 7. 三域判定指标
    # -------------------------------------------------

    regions = fold_pred["分域结果"]

    positive = regions.eq("正域")
    negative = regions.eq("负域")
    boundary = regions.eq("边界域")

    known = positive | negative

    coverage = known.mean()

    if known.any():

        predicted_spoiled = positive

        selective_accuracy = (
            predicted_spoiled[known].to_numpy()
            == actual_spoiled[known].to_numpy()
        ).mean()

    else:

        selective_accuracy = np.nan

    # 正域误报数量
    false_positive = (
        positive & ~actual_spoiled
    ).sum()

    # 负域漏判数量
    false_negative = (
        negative & actual_spoiled
    ).sum()

    # -------------------------------------------------
    # 8. 保存单次实验结果
    # -------------------------------------------------

    record = {

        "实验次数": run_id,

        "随机种子": seed,

        "训练样本数": len(train_fold),

        "测试样本数": len(test_fold),

        "最终约简属性": " + ".join(selected_attrs),

        "全部最小约简": "；".join(
            ",".join(reduct)
            for reduct in reducts
        ),

        "约简属性数量": len(selected_attrs),

        "规则数量": len(rules),

        "规则库覆盖率": rule_coverage,

        "未知组合数量": unknown_count,

        "确定判定覆盖率": coverage,

        "确定判定准确率": selective_accuracy,

        "正域样本数": int(positive.sum()),

        "负域样本数": int(negative.sum()),

        "边界域样本数": int(boundary.sum()),

        "正域误报数": int(false_positive),

        "负域漏判数": int(false_negative)
    }

    records.append(record)

    print("\n本次实验结果：")

    print(f"规则库覆盖率：{rule_coverage:.4f}")

    print(f"确定判定覆盖率：{coverage:.4f}")

    print(f"确定判定准确率：{selective_accuracy:.4f}")

    print(f"边界域样本数：{boundary.sum()}")

# =====================================================
# 9. 汇总10次实验
# =====================================================

stability_df = pd.DataFrame(records)

print("\n" + "=" * 65)
print("10次属性约简稳定性实验汇总")
print("=" * 65)

display_columns = [
    "实验次数",
    "随机种子",
    "最终约简属性",
    "规则数量",
    "规则库覆盖率",
    "确定判定覆盖率",
    "确定判定准确率",
    "边界域样本数"
]

print(
    stability_df[display_columns]
    .to_string(index=False)
)

# -----------------------------------------------------
# 10. 统计属性选择频率
# -----------------------------------------------------

attribute_records = []

for attr in ALL_ATTRS:

    selected_count = selected_frequency[attr]

    candidate_count = candidate_frequency[attr]

    attribute_records.append({

        "传感器属性": attr,

        "最终入选次数": selected_count,

        "最终入选频率": selected_count / len(RANDOM_SEEDS),

        "出现在最小约简候选次数": candidate_count,

        "候选出现频率": candidate_count / len(RANDOM_SEEDS)
    })

attribute_df = pd.DataFrame(attribute_records)

print("\n" + "=" * 65)
print("传感器属性稳定性分析")
print("=" * 65)

print(
    attribute_df.to_string(index=False)
)


# -----------------------------------------------------
# 11. 统计约简组合出现频率
# -----------------------------------------------------

print("\n最常出现的约简组合：")

print(
    stability_df["最终约简属性"]
    .value_counts()
)

# -----------------------------------------------------
# 12. 计算核心指标的均值和标准差
# -----------------------------------------------------

metric_columns = [
    "规则数量",
    "规则库覆盖率",
    "确定判定覆盖率",
    "确定判定准确率",
    "边界域样本数"
]

print("\n" + "=" * 65)
print("核心指标统计（均值 ± 标准差）")
print("=" * 65)

for col in metric_columns:

    mean_value = stability_df[col].mean()

    std_value = stability_df[col].std()

    print(
        f"{col}: {mean_value:.4f} ± {std_value:.4f}"
    )

# =====================================================
# 13. 保存实验结果
# =====================================================

stability_dir = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "rough_set"
)

stability_dir.mkdir(
    parents=True,
    exist_ok=True
)

stability_df.to_csv(
    stability_dir / "rough_set_stability_10runs.csv",
    index=False,
    encoding="utf-8-sig"
)

attribute_df.to_csv(
    stability_dir / "attribute_stability.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("属性约简稳定性实验全部完成！")
print("=" * 65)

print("\n结果保存位置：")
print(stability_dir)

print("\n生成文件：")
print("1. rough_set_stability_10runs.csv")
print("2. attribute_stability.csv")


# ============================================================
# FoodGuard——属性消融实验
# ============================================================

print("\n" + "=" * 65)
print("FoodGuard——粗糙集属性消融实验")
print("=" * 65)

ABLATION_EXPERIMENTS = {
    "完整模型": None,

    "去掉MQ2": [
        "MQ3_state",
        "MQ135_state"
    ],

    "去掉MQ3": [
        "MQ2_state",
        "MQ135_state"
    ],

    "去掉MQ135": [
        "MQ2_state",
        "MQ3_state"
    ]
}

eval_test = test_df.reset_index(drop=True).copy()

actual_spoiled = (
    pd.to_numeric(eval_test["class"], errors="coerce") == 4
)

ablation_results = []

for experiment_name, selected_attrs in ABLATION_EXPERIMENTS.items():

    print("\n" + "-" * 55)
    print("实验方案：", experiment_name)

    # 完整模型自动约简，其他模型固定属性
    if selected_attrs is None:
        model = fit_rough_set_model(train_df)
    else:
        model = fit_rough_set_model(
            train_df,
            fixed_attrs=selected_attrs
        )

    pred = predict_rough_regions(model, eval_test)

    regions = pred["分域结果"].reset_index(drop=True)

    # 统计规则库覆盖率
    keys = [
        tuple(str(row[a]) for a in model["attrs"])
        for _, row in pred.iterrows()
    ]

    matched = pd.Series([
        key in model["rules"] for key in keys
    ])

    rule_coverage = matched.mean()

    # 确定判定覆盖率
    known = regions.isin(["正域", "负域"])
    decision_coverage = known.mean()

    # 确定判定准确率
    predicted_spoiled = regions == "正域"

    if known.any():
        decision_accuracy = (
            predicted_spoiled[known].to_numpy()
            == actual_spoiled[known].to_numpy()
        ).mean()
    else:
        decision_accuracy = float("nan")

    # 正域纯度
    positive = regions == "正域"

    positive_precision = (
        actual_spoiled[positive].mean()
        if positive.any() else float("nan")
    )

    # 负域纯度
    negative = regions == "负域"

    negative_purity = (
        (~actual_spoiled[negative]).mean()
        if negative.any() else float("nan")
    )

    boundary_count = (regions == "边界域").sum()

    print("实际使用属性：", model["attrs"])
    print("规则数量：", len(model["rules"]))
    print(f"规则库覆盖率：{rule_coverage:.4f}")
    print(f"确定判定覆盖率：{decision_coverage:.4f}")
    print(f"确定判定准确率：{decision_accuracy:.4f}")
    print(f"正域纯度：{positive_precision:.4f}")
    print(f"负域纯度：{negative_purity:.4f}")
    print("边界域样本数：", boundary_count)

    ablation_results.append({
        "实验方案": experiment_name,
        "使用属性": " + ".join(model["attrs"]),
        "属性数量": len(model["attrs"]),
        "规则数量": len(model["rules"]),
        "规则库覆盖率": rule_coverage,
        "确定判定覆盖率": decision_coverage,
        "确定判定准确率": decision_accuracy,
        "正域纯度": positive_precision,
        "负域纯度": negative_purity,
        "边界域样本数": boundary_count
    })

# 汇总结果
ablation_summary = pd.DataFrame(ablation_results)

print("\n" + "=" * 65)
print("属性消融实验结果汇总")
print("=" * 65)

print(ablation_summary.to_string(index=False))

# 保存结果
save_dir = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "rough_set"
)

save_dir.mkdir(parents=True, exist_ok=True)

save_path = save_dir / "attribute_ablation_results.csv"

ablation_summary.to_csv(
    save_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n属性消融实验完成！")
print("结果保存位置：", save_path)


# 8. 保存结果
audit_dir = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "rough_set"
)

audit_dir.mkdir(parents=True, exist_ok=True)

audit_path = audit_dir / "rule_generalization_audit.csv"

audit_result.to_csv(
    audit_path,
    index=False,
    encoding="utf-8-sig"
)
# ============================================================
# FoodGuard——粗糙集属性消融实验
# ============================================================

print("\n" + "=" * 65)
print("FoodGuard——粗糙集属性消融实验")
print("=" * 65)

from pathlib import Path

# 1. 定义实验方案

ALL_ATTRS = [
    "MQ2_state",
    "MQ3_state",
    "MQ135_state"
]

ABLATION_EXPERIMENTS = {
    "完整模型": ALL_ATTRS,

    "去掉MQ2": [
        "MQ3_state",
        "MQ135_state"
    ],

    "去掉MQ3": [
        "MQ2_state",
        "MQ135_state"
    ],

    "去掉MQ135": [
        "MQ2_state",
        "MQ3_state"
    ]
}

# 2. 准备测试数据

eval_test = test_df.reset_index(drop=True).copy()

actual_spoiled = (
    pd.to_numeric(eval_test["class"]) == 4
)

ablation_results = []

# 3. 逐个进行消融实验

for experiment_name, selected_attrs in ABLATION_EXPERIMENTS.items():

    print("\n" + "-" * 55)
    print("当前实验：", experiment_name)
    print("使用属性：", selected_attrs)

    # 使用指定属性训练模型
    model = fit_rough_set_model(
        train_df,
        fixed_attrs=selected_attrs
    )

    # 测试集预测
    pred = predict_rough_regions(
        model,
        eval_test
    )

    regions = pred["分域结果"].reset_index(drop=True)

    # 统计规则库覆盖率
    keys = pred.apply(
        lambda row: tuple(
            str(row[a]) for a in selected_attrs
        ),
        axis=1
    )

    matched = keys.isin(
        model["rules"].keys()
    )

    rule_coverage = matched.mean()

    # 统计确定判定覆盖率
    known = regions.isin(["正域", "负域"])

    decision_coverage = known.mean()

    # 统计确定判定准确率
    predicted_spoiled = regions == "正域"

    if known.any():

        decision_accuracy = (
            predicted_spoiled[known].to_numpy()
            == actual_spoiled[known].to_numpy()
        ).mean()

    else:
        decision_accuracy = float("nan")

    # 正域纯度
    positive = regions == "正域"

    if positive.any():

        positive_precision = (
            actual_spoiled[positive]
        ).mean()

    else:
        positive_precision = float("nan")

    # 负域纯度
    negative = regions == "负域"

    if negative.any():

        negative_purity = (
            ~actual_spoiled[negative]
        ).mean()

    else:
        negative_purity = float("nan")

    # 边界域数量
    boundary_count = (
        regions == "边界域"
    ).sum()

    # 输出本次实验结果
    print("规则数量：", len(model["rules"]))

    print(f"规则库覆盖率：{rule_coverage:.4f}")

    print(f"确定判定覆盖率：{decision_coverage:.4f}")

    print(f"确定判定准确率：{decision_accuracy:.4f}")

    print(f"正域纯度：{positive_precision:.4f}")

    print(f"负域纯度：{negative_purity:.4f}")

    print("边界域样本数：", boundary_count)

    # 保存结果
    ablation_results.append({

        "实验方案": experiment_name,

        "使用属性": " + ".join(selected_attrs),

        "属性数量": len(selected_attrs),

        "规则数量": len(model["rules"]),

        "规则库覆盖率": rule_coverage,

        "确定判定覆盖率": decision_coverage,

        "确定判定准确率": decision_accuracy,

        "正域纯度": positive_precision,

        "负域纯度": negative_purity,

        "边界域样本数": boundary_count

    })


# ============================================================
# 4. 实验结果汇总
# ============================================================

ablation_summary = pd.DataFrame(
    ablation_results
)

print("\n" + "=" * 65)
print("属性消融实验结果汇总")
print("=" * 65)

print(
    ablation_summary.to_string(
        index=False
    )
)

# 5. 保存结果

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "rough_set"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

save_path = (
    OUTPUT_DIR
    / "attribute_ablation_results.csv"
)

ablation_summary.to_csv(
    save_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n属性消融实验完成！")
print("结果保存位置：", save_path)