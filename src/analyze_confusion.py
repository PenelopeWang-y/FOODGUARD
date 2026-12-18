
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

path = "outputs/drift_robustness/drift_robustness_predictions.csv"

df = pd.read_csv(path, encoding="utf-8-sig")

for experiment in [
    "A_原始零值基线",
    "B_零值转缺失",
    "C_零值指示变量",
    "D3_删除MQ138",
    "E_训练集漂移增强"
]:

    sub = df[df["实验"] == experiment]

    cm = confusion_matrix(
        sub["真实品质编码"],
        sub["预测品质编码"],
        labels=[1, 2, 3, 4]
    )

    print("\n", "=" * 50)
    print(experiment)

    print("\n混淆矩阵：")
    print(pd.DataFrame(
        cm,
        index=["真实优", "真实良", "真实合格", "真实变质"],
        columns=["预测优", "预测良", "预测合格", "预测变质"]
    ))

    print("\n分类报告：")
    print(classification_report(
        sub["真实品质编码"],
        sub["预测品质编码"],
        labels=[1, 2, 3, 4],
        target_names=["优", "良", "合格", "变质"],
        zero_division=0
    ))
