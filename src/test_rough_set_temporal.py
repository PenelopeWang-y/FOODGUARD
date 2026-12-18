
from pathlib import Path
import numpy as np
import pandas as pd

from rough_set import (
    fit_rough_set_model,
    predict_rough_regions
)


# =====================================================
# 1. 路径配置
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "minute_data.csv"

OUTPUT_DIR = ROOT / "outputs" / "rough_set"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO = 0.8

CLASS_NAMES = {
    1: "优",
    2: "良",
    3: "合格",
    4: "变质"
}


# =====================================================
# 2. 读取数据
# =====================================================

print("=" * 65)
print("FoodGuard——粗糙集时间序列独立验证")
print("=" * 65)

df = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig"
)

df.columns = [
    str(c).replace("\ufeff", "").strip()
    for c in df.columns
]

required = ["minutes", "class"]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"数据缺少必要字段：{missing}")

df["minutes"] = pd.to_numeric(
    df["minutes"],
    errors="coerce"
)

df["class"] = pd.to_numeric(
    df["class"],
    errors="coerce"
)

if df[required].isna().any().any():
    raise ValueError("时间或品质标签存在缺失值")

df["class"] = df["class"].astype(int)

if not set(df["class"].unique()).issubset({1, 2, 3, 4}):
    raise ValueError("发现非法品质类别")

# 按时间排序
df = df.sort_values(
    "minutes"
).reset_index(drop=True)

# minute_data 应当每分钟只有一条记录
if df["minutes"].duplicated().any():
    raise ValueError(
        "minute_data.csv 存在重复分钟，请先检查分钟级聚合"
    )

print("\n数据规模：", df.shape)

print("\n完整数据品质分布：")
print(df["class"].value_counts().sort_index())


# =====================================================
# 3. 全局时间顺序划分
# =====================================================

print("\n" + "=" * 65)
print("一、全局时间顺序划分")
print("=" * 65)

all_times = np.sort(
    df["minutes"].unique()
)

split_index = int(
    len(all_times) * TRAIN_RATIO
)

train_times = all_times[:split_index]
test_times = all_times[split_index:]

train_df = df[
    df["minutes"].isin(train_times)
].copy()

test_df = df[
    df["minutes"].isin(test_times)
].copy()

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

if train_df.empty or test_df.empty:
    raise ValueError("训练集或测试集为空")

assert train_df["minutes"].max() < test_df["minutes"].min()

print("总时间点：", len(all_times))
print("训练样本：", len(train_df))
print("测试样本：", len(test_df))

print(
    f"训练时间范围：{train_df['minutes'].min()} "
    f"至 {train_df['minutes'].max()}"
)

print(
    f"测试时间范围：{test_df['minutes'].min()} "
    f"至 {test_df['minutes'].max()}"
)

print("\n训练集品质分布：")
print(train_df["class"].value_counts().sort_index())

print("\n测试集品质分布：")
print(test_df["class"].value_counts().sort_index())

# 训练集必须包含全部四类
if set(train_df["class"].unique()) != {1, 2, 3, 4}:
    raise ValueError(
        "训练集未包含全部四类品质，无法进行完整规则训练"
    )


# =====================================================
# 4. 仅使用训练集训练粗糙集模型
# =====================================================

print("\n" + "=" * 65)
print("二、训练粗糙集模型")
print("=" * 65)

model = fit_rough_set_model(train_df)

print("\n训练集离散化阈值：")
print(model["thresholds"])

print("\n最小属性约简：")
print(model["reducts"])

print("\n最终使用属性：")
print(model["attrs"])

print("\n训练规则数量：")
print(len(model["rules"]))


# =====================================================
# 5. 测试集预测
# =====================================================

print("\n" + "=" * 65)
print("三、未来时间段独立预测")
print("=" * 65)

pred_df = predict_rough_regions(
    model,
    test_df
)

if len(pred_df) != len(test_df):
    raise ValueError("预测结果数量与测试样本数量不一致")

# 补充真实二分类标签
true_class = test_df["class"].to_numpy()

pred_df["真实品质"] = np.where(
    true_class == 4,
    "变质",
    "非变质"
)

print("\n测试集真实品质分布：")
print(pred_df["真实品质"].value_counts())


# =====================================================
# 6. 规则库泛化能力
# =====================================================

print("\n" + "=" * 65)
print("四、规则库泛化能力")
print("=" * 65)

attrs = model["attrs"]
rules = model["rules"]

matched = []

for _, row in pred_df.iterrows():

    key = tuple(
        str(row[attr])
        for attr in attrs
    )

    matched.append(
        key in rules
    )

matched = np.asarray(matched, dtype=bool)

rule_coverage = matched.mean()

print("测试样本：", len(pred_df))
print("匹配规则样本：", matched.sum())
print("未知规则样本：", (~matched).sum())

print(
    f"规则库覆盖率：{rule_coverage:.4f}"
)


# =====================================================
# 7. 三域判定评价
# =====================================================

print("\n" + "=" * 65)
print("五、三域判定评价")
print("=" * 65)

region = pred_df["分域结果"]

is_pos = region.eq("正域")
is_neg = region.eq("负域")
is_bnd = region.eq("边界域")

actual_spoiled = pred_df["真实品质"].eq("变质")

known = is_pos | is_neg

coverage = known.mean()

if known.any():

    accuracy = (
        is_pos[known] == actual_spoiled[known]
    ).mean()

else:

    accuracy = np.nan

if actual_spoiled.any():

    spoiled_recall = (
        is_pos[actual_spoiled].mean()
    )

    spoiled_abstention = (
        is_bnd[actual_spoiled].mean()
    )

else:

    spoiled_recall = np.nan
    spoiled_abstention = np.nan


print("\n三域判定分布：")
print(region.value_counts())

print("\n真实品质与三域结果交叉表：")

cross_table = pd.crosstab(
    region,
    pred_df["真实品质"]
)

print(cross_table)

print("\n确定判定覆盖率：")
print(f"{coverage:.4f}")

print("\n确定判定样本准确率：")
print(
    f"{accuracy:.4f}"
    if pd.notna(accuracy)
    else "无法计算"
)

print("\n变质样本正域检出率：")
print(f"{spoiled_recall:.4f}")

print("\n变质样本拒绝判定率：")
print(f"{spoiled_abstention:.4f}")

print("\n变质样本被判入负域数量：")
print(
    int((is_neg & actual_spoiled).sum())
)


# =====================================================
# 8. 保存实验结果
# =====================================================

print("\n" + "=" * 65)
print("六、保存实验结果")
print("=" * 65)

prediction_path = (
    OUTPUT_DIR / "rough_set_temporal_predictions.csv"
)

metrics_path = (
    OUTPUT_DIR / "rough_set_temporal_metrics.csv"
)

report_path = (
    OUTPUT_DIR / "rough_set_temporal_report.txt"
)

# 保存预测明细
pred_df.to_csv(
    prediction_path,
    index=False,
    encoding="utf-8-sig"
)

# 汇总指标
metrics = {
    "训练样本数": len(train_df),
    "测试样本数": len(test_df),
    "训练起始时间": train_df["minutes"].min(),
    "训练结束时间": train_df["minutes"].max(),
    "测试起始时间": test_df["minutes"].min(),
    "测试结束时间": test_df["minutes"].max(),
    "规则数量": len(rules),
    "规则库覆盖率": rule_coverage,
    "确定判定覆盖率": coverage,
    "确定判定准确率": accuracy,
    "变质样本正域检出率": spoiled_recall,
    "变质样本拒绝判定率": spoiled_abstention,
    "边界域样本数": int(is_bnd.sum()),
    "负域误判变质样本数": int((is_neg & actual_spoiled).sum())
}

metrics_df = pd.DataFrame([metrics])

metrics_df.to_csv(
    metrics_path,
    index=False,
    encoding="utf-8-sig"
)

# 保存报告
report_lines = [
    "FoodGuard 粗糙集时间序列独立验证报告",
    "=" * 55,
    f"完整样本数：{len(df)}",
    f"训练样本数：{len(train_df)}",
    f"测试样本数：{len(test_df)}",
    f"训练时间范围：{train_df['minutes'].min()} - {train_df['minutes'].max()}",
    f"测试时间范围：{test_df['minutes'].min()} - {test_df['minutes'].max()}",
    "",
    "训练集品质分布：",
    train_df["class"].value_counts().sort_index().to_string(),
    "",
    "测试集品质分布：",
    test_df["class"].value_counts().sort_index().to_string(),
    "",
    "约简属性：",
    str(model["attrs"]),
    "",
    "离散化阈值：",
    str(model["thresholds"]),
    "",
    "核心评价指标："
]

for key, value in metrics.items():

    report_lines.append(
        f"{key}：{value}"
    )

report_lines.extend([
    "",
    "三域交叉表：",
    cross_table.to_string(),
    "",
    "实验限制：",
    "全局时间顺序划分的测试集可能只包含变质类别。",
    "若测试集仅包含class=4，则不能评价非变质识别能力、",
    "特异度、完整二分类Balanced Accuracy及完整二分类F1。",
    "边界域样本属于拒绝判定，不应计入确定判定准确率。",
    "",
    "本实验使用训练集拟合离散化阈值和判定规则，",
    "测试集仅用于独立评价。"
])

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\n实验结果已保存：")
print(prediction_path)
print(metrics_path)
print(report_path)

print("\n" + "=" * 65)
print("时间序列独立验证完成！")
print("=" * 65)
