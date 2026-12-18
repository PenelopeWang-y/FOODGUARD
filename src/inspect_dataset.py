
from pathlib import Path
import pandas as pd

# 真实数据集路径
file_path = Path("data/raw/Beef quality 4 classes.csv")

if not file_path.exists():
    raise FileNotFoundError(f"找不到数据文件：{file_path}")

print("=" * 60)
print("食品品质诊断智能体——真实数据检查")
print("=" * 60)

print(f"文件名称：{file_path.name}")
print(f"文件大小：{file_path.stat().st_size:,} Bytes")

# 读取数据
try:
    df = pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding="gbk", low_memory=False)

# 1. 数据规模
print("\n【一、数据规模】")
print("行数：", df.shape[0])
print("列数：", df.shape[1])

# 2. 字段名称
print("\n【二、字段名称】")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

# 3. 前五行数据
print("\n【三、前五行数据】")
print(df.head().to_string())

# 4. 数据类型
print("\n【四、数据类型】")
print(df.dtypes.to_string())

# 5. 缺失值
print("\n【五、缺失值统计】")
print(df.isnull().sum().to_string())

# 6. 重复值
print("\n【六、重复数据】")
print("重复行数：", df.duplicated().sum())

# 7. 数据基本统计
print("\n【七、数值字段统计】")
print(df.describe().to_string())

print("\n数据检查完成！")
