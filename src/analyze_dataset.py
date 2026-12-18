
from pathlib import Path
import pandas as pd

file_path = Path("data/raw/Beef quality 4 classes.csv")

df = pd.read_csv(file_path, encoding="utf-8-sig")
# 清理字段名称中的隐藏字符和首尾空格
df.columns = [
    str(col).replace("\ufeff", "").strip()
    for col in df.columns
]

print("\n实际字段名称：")
for col in df.columns:
    print(repr(col))

print("=" * 60)
print("真实牛肉品质数据深度分析")
print("=" * 60)

# 1. 数据规模
print("\n【1. 数据规模】")
print(df.shape)

# 2. 品质类别分布
print("\n【2. class类别分布】")
print(df["class"].value_counts(dropna=False).sort_index())

# 3. TVC统计
print("\n【3. TVC统计】")
print(df["tvc"].describe())

# 4. TVC品质等级分布
# 按课程要求：<3、3~4、4~5、>=5
df["tvc"] = pd.to_numeric(df["tvc"], errors="coerce")

df["TVC参考等级"] = pd.cut(
    df["tvc"],
    bins=[-float("inf"), 3, 4, 5, float("inf")],
    labels=["优", "良", "合格", "变质"],
    right=False
)

print("\n【4. TVC参考等级分布】")
print(df["TVC参考等级"].value_counts().sort_index())

# 5. class与TVC等级对应关系
print("\n【5. class与TVC等级交叉表】")
print(pd.crosstab(df["class"], df["TVC参考等级"]))

# 6. 时间字段分析
print("\n【6. minutes时间分析】")
print(df["minutes"].describe())
print("时间字段唯一值数量：", df["minutes"].nunique())
print("前20个时间值：")
print(df["minutes"].head(20).tolist())
print("原始顺序是否单调递增：",
      df["minutes"].is_monotonic_increasing)

# 7. 样本编号分析
print("\n【7. sl no编号分析】")
print(df["sl no"].describe())
print("编号重复数量：", df["sl no"].duplicated().sum())
print("编号是否单调递增：",
      df["sl no"].is_monotonic_increasing)

# 8. 缺失值
print("\n【8. 缺失值统计】")
print(df.isnull().sum())

# 9. 重复数据
print("\n【9. 完全重复行】")
print("重复行数：", df.duplicated().sum())

# 10. 传感器统计
sensor_cols = [
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138"
]

print("\n【10. 八个传感器统计】")
print(df[sensor_cols].describe().to_string())

# 11. 温湿度统计
print("\n【11. 温湿度统计】")
print(df[["Temperature", "Humidity"]].describe())

print("\n真实数据深度分析完成！")
