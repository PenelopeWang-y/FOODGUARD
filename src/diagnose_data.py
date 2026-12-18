
from pathlib import Path
import pandas as pd

# =========================
# 1. 路径设置
# =========================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Beef quality 4 classes.csv"

SENSORS = [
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

print("=" * 60)
print("食品品质诊断智能体——原始数据质量审计")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"找不到数据文件：{DATA_PATH}")

# =========================
# 2. 读取原始数据（只读）
# =========================

try:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig",
                     low_memory=False)
except UnicodeDecodeError:
    df = pd.read_csv(DATA_PATH, encoding="gbk",
                     low_memory=False)

df.columns = df.columns.astype(str).str.strip()

print("\n【1. 文件信息】")
print("文件路径：", DATA_PATH)
print("文件大小：", round(DATA_PATH.stat().st_size / 1024 / 1024, 2), "MB")
print("数据规模：", df.shape)
print("字段名称：", df.columns.tolist())

# =========================
# 3. 数据类型和缺失值
# =========================

print("\n【2. 数据类型检查】")

for col in SENSORS + ["minutes", "class", "tvc"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

print(df.dtypes)

print("\n数值转换后的缺失值数量：")
print(df[SENSORS + ["minutes", "class", "tvc"]]
      .isna().sum())

# =========================
# 4. 品质类别和时间分布
# =========================

print("\n【3. 品质类别时间分布】")

print(
    df.groupby("class")["minutes"].agg(
        样本数="count",
        最早时间="min",
        最晚时间="max",
        时间点数量="nunique"
    )
)

print("\n品质类别具体取值：")
print(sorted(df["class"].dropna().unique()))

# =========================
# 5. 每分钟样本数量
# =========================

print("\n【4. 每分钟采样情况】")

minute_counts = df.groupby("minutes").size()

print("时间点总数：", len(minute_counts))
print("每分钟最少样本：", minute_counts.min())
print("每分钟最多样本：", minute_counts.max())
print("每分钟平均样本：", round(minute_counts.mean(), 3))

abnormal_minutes = minute_counts[minute_counts != 12]

print("样本数量不等于12的分钟数：",
      len(abnormal_minutes))

print("异常分钟示例：")
print(abnormal_minutes.head(20))

# 检查同一分钟是否出现多个品质标签
class_counts = df.groupby("minutes")["class"].nunique()

print("\n同一分钟出现多个品质标签的分钟数：",
      (class_counts > 1).sum())

# =========================
# 6. 传感器零值检查
# =========================

print("\n【5. 各传感器零值数量】")

print((df[SENSORS] == 0).sum())

print("\n【6. 各品质等级传感器零值比例（%）】")

zero_ratio = df.groupby("class")[SENSORS].agg(
    lambda x: round((x == 0).mean() * 100, 2)
)

print(zero_ratio)

# =========================
# 7. TVC与品质等级关系
# =========================

print("\n【7. TVC与品质等级关系】")

print(
    df.groupby("class")["tvc"].agg(
        样本数="count",
        最小值="min",
        中位数="median",
        最大值="max"
    )
)

# =========================
# 8. 重复值和时间顺序
# =========================

print("\n【8. 重复记录检查】")

print("完全重复行：", df.duplicated().sum())

if "sl no" in df.columns:
    print("sl no重复数量：",
          df["sl no"].duplicated().sum())

print("\n原始时间顺序是否单调递增：",
      df["minutes"].is_monotonic_increasing)

# =========================
# 9. 查看原始记录
# =========================

print("\n【9. 前10条原始记录】")

show_cols = [
    col for col in
    ["sl no", "minutes", "class", "tvc"] + SENSORS
    if col in df.columns
]

print(df[show_cols].head(10).to_string(index=False))

print("\n【10. 最后10条原始记录】")
print(df[show_cols].tail(10).to_string(index=False))

print("\n" + "=" * 60)
print("数据审计完成！原始CSV未被修改。")
print("=" * 60)

