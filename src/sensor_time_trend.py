
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Arial Unicode MS"
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]

FEATURES = [
    "Temperature", "Humidity",
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138"
]

QUALITY_ORDER = ["优", "良", "合格", "变质"]

# 自动查找数据文件
candidates = []

for p in ROOT.rglob("*.csv"):
    if any(x in p.parts for x in [
        ".venv", "venv", "__pycache__", "outputs"
    ]):
        continue

    name = p.name.lower()

    if name == "minute_data.csv":
        candidates.append((0, p))
    elif "beef" in name and "quality" in name:
        candidates.append((1, p))

if not candidates:
    raise FileNotFoundError(
        "没有找到 minute_data.csv 或原始牛肉品质数据集"
    )

candidates.sort(key=lambda x: x[0])
DATA_PATH = candidates[0][1]

print("使用数据文件：", DATA_PATH)

# 读取数据
for encoding in ["utf-8-sig", "gbk", "utf-8"]:
    try:
        df = pd.read_csv(DATA_PATH, encoding=encoding)
        break
    except UnicodeDecodeError:
        continue
else:
    raise ValueError("无法读取CSV文件")

df.columns = [
    str(c).replace("\ufeff", "").strip()
    for c in df.columns
]

# 识别品质列
class_col = next(
    (c for c in ["class", "Class", "品质", "quality"]
     if c in df.columns),
    None
)

if class_col is None:
    raise ValueError("没有找到品质列")

# 识别时间列
time_col = next(
    (c for c in ["minutes", "minute", "Minutes"]
     if c in df.columns),
    None
)

# 统一品质名称
quality_map = {
    "1": "优", "1.0": "优",
    "2": "良", "2.0": "良",
    "3": "合格", "3.0": "合格",
    "4": "变质", "4.0": "变质"
}

df["_quality"] = (
    df[class_col].astype(str).str.strip()
    .replace(quality_map)
)

df = df[df["_quality"].isin(QUALITY_ORDER)].copy()

# 检查传感器
missing = [f for f in FEATURES if f not in df.columns]

if missing:
    raise ValueError(f"缺少传感器列：{missing}")

for f in FEATURES:
    df[f] = pd.to_numeric(df[f], errors="coerce")

# 准备输出目录
OUT = ROOT / "outputs" / "time_trend"
OUT.mkdir(parents=True, exist_ok=True)

summary = []

print("\n开始进行传感器时间序列分析...")

for sensor in FEATURES:

    fig, ax = plt.subplots(figsize=(12, 6))

    for quality in QUALITY_ORDER:

        part = df[df["_quality"] == quality].copy()

        if part.empty:
            continue

        # 使用实际分钟数；没有时间列时使用样本顺序
        if time_col is not None:
            part["_x"] = pd.to_numeric(
                part[time_col], errors="coerce"
            )
            part = part.dropna(subset=["_x"])
            part = part.sort_values("_x")
        else:
            part["_x"] = np.arange(len(part))

        part = part.dropna(subset=[sensor])

        if len(part) < 5:
            continue

        # 相同时间点取中位数
        part = part.groupby(
            "_x", as_index=False
        )[sensor].median()

        x = part["_x"].to_numpy()
        y = part[sensor].to_numpy()

        # 滚动中位数平滑
        window = min(21, max(3, len(y) // 20))
        smooth = pd.Series(y).rolling(
            window=window,
            center=True,
            min_periods=1
        ).median()

        ax.plot(
            x, smooth,
            label=quality,
            linewidth=1.5
        )

        # 前后10%数据的中位数
        k = max(1, int(len(y) * 0.1))

        first = np.median(y[:k])
        last = np.median(y[-k:])

        change_pct = (
            (last - first) / abs(first) * 100
            if abs(first) > 1e-9 else np.nan
        )

        rho, p_value = spearmanr(x, y)

        summary.append({
            "传感器": sensor,
            "品质": quality,
            "样本数": len(y),
            "前10%中位数": first,
            "后10%中位数": last,
            "变化量": last - first,
            "变化百分比": change_pct,
            "Spearman趋势系数": rho,
            "趋势P值": p_value
        })

    ax.set_title(f"{sensor} 不同品质时间变化趋势")
    ax.set_xlabel(
        "采集时间（分钟）"
        if time_col is not None else "样本顺序"
    )
    ax.set_ylabel(sensor)
    ax.legend()
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        OUT / f"{sensor}_时间趋势.png",
        dpi=200
    )
    plt.close()

# 保存趋势统计结果
result = pd.DataFrame(summary)

result.to_csv(
    OUT / "sensor_time_trend_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n时间趋势分析完成！")
print("输出目录：", OUT)
print("\n趋势统计结果：")
print(result.to_string(index=False))
