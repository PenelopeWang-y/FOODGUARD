
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "forecast"

print("=" * 60)
print("FoodGuard——预测数据时间分布检查")
print("=" * 60)

for horizon in [10, 30, 60]:

    path = DATA_DIR / f"forecast_{horizon}min.csv"

    df = pd.read_csv(path, encoding="utf-8-sig")

    print(f"\n{'=' * 50}")
    print(f"未来 {horizon} 分钟预测数据")
    print(f"总样本数：{len(df)}")

    for quality, group in df.groupby("target_class"):

        print(f"\n品质等级：{quality}")
        print(f"样本数量：{len(group)}")

        print(
            f"当前时间范围："
            f"{group['minutes'].min()} - "
            f"{group['minutes'].max()}"
        )

        print(
            f"目标时间范围："
            f"{group['target_minute'].min()} - "
            f"{group['target_minute'].max()}"
        )

    print("\n未来品质分布：")

    print(
        df["target_class"]
        .value_counts()
        .sort_index()
    )

print("\n检查完成！")
