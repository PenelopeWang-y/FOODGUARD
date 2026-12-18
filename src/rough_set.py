
from itertools import combinations
import numpy as np
import pandas as pd


# ==================================================
# 1. 基础配置
# ==================================================

SENSOR_MAP = {
    "MQ2": "MQ2_state",
    "MQ3": "MQ3_state",
    "MQ135": "MQ135_state"
}

ATTRS = list(SENSOR_MAP.values())

TARGET = "quality"

SPOILED_LABEL = "变质"
NORMAL_LABEL = "非变质"

REGION_NAMES = ["正域", "负域", "边界域"]


# ==================================================
# 2. 原始字段识别
# ==================================================

def normalize_column(name):
    """统一字段名称，兼容 Mq-2、MQ2 等写法。"""
    return "".join(
        ch.lower() for ch in str(name)
        if ch.isalnum()
    )


def find_sensor_column(df, sensor):
    """自动识别原始传感器字段。"""

    target = normalize_column(sensor)

    for col in df.columns:
        if normalize_column(col) == target:
            return col

    raise ValueError(
        f"未找到传感器字段：{sensor}"
    )


def find_target_column(df):
    """兼容原始 class 和 quality 字段。"""

    for name in ["quality", "class"]:
        if name in df.columns:
            return name

    raise ValueError(
        "未找到品质标签字段 class 或 quality"
    )


# ==================================================
# 3. 拟合离散化阈值
# ==================================================



def fit_discretization(df):
    """
    只使用训练集计算传感器分位数阈值。
    每个传感器最多生成两个阈值。
    """

    thresholds = {}

    for sensor in SENSOR_MAP:

        col = find_sensor_column(df, sensor)

        values = pd.to_numeric(
            df[col],
            errors="coerce"
        ).dropna()

        if len(values) == 0:
            raise ValueError(
                f"{sensor} 没有有效传感器数据"
            )

        if values.nunique() <= 1:
            thresholds[sensor] = []
            continue

        cuts = np.unique(
            np.quantile(
                values,
                [1 / 3, 2 / 3]
            )
        )

        thresholds[sensor] = cuts.tolist()

    return thresholds


def fit_rough_set_model(train_df, fixed_attrs=None):
    """
    训练粗糙集模型。

    fixed_attrs=None：自动寻找最小属性约简。
    fixed_attrs不为空：固定指定属性，用于消融实验。
    """

    # 1. 使用训练集拟合离散化阈值
    thresholds = fit_discretization(train_df)

    # 2. 转换训练数据
    data = prepare_rough_set_data(
        train_df,
        thresholds,
        require_target=True
    )

    # 3. 自动约简或固定属性
    if fixed_attrs is None:

        reducts = find_three_way_reducts(data)

        selected_attrs = list(reducts[0])

        selection_mode = "minimum_reduct"

    else:

        selected_attrs = list(fixed_attrs)

        invalid = [
            attr for attr in selected_attrs
            if attr not in ATTRS
        ]

        if invalid:
            raise ValueError(f"非法属性：{invalid}")

        if not selected_attrs:
            raise ValueError("属性列表不能为空")

        reducts = []

        selection_mode = "fixed_ablation"

    # 4. 构建规则库
    rules = {}

    for group in _equivalence_classes(
        data,
        selected_attrs
    ):

        labels = set(
            data.iloc[group][TARGET]
        )

        key = tuple(
            str(data.iloc[group[0]][a])
            for a in selected_attrs
        )

        rules[key] = _get_region(labels)

    # 5. 返回模型
    return {
        "thresholds": thresholds,
        "attrs": selected_attrs,
        "reducts": reducts,
        "rules": rules,
        "selection_mode": selection_mode
    }



# ==================================================
# 4. 真实传感器数据离散化
# ==================================================

def discretize(df, thresholds=None):
    """
    连续传感器读数转换为离散状态。

    两个阈值：低、中、高
    一个阈值：低、高
    没有阈值：单一状态
    """

    result = df.copy()

    if thresholds is None:
        thresholds = fit_discretization(df)

    for sensor, state_col in SENSOR_MAP.items():

        raw_col = find_sensor_column(
            result,
            sensor
        )

        values = pd.to_numeric(
            result[raw_col],
            errors="coerce"
        ).to_numpy(dtype=float)

        cuts = np.asarray(
            thresholds[sensor],
            dtype=float
        )

        if len(cuts) >= 2:
            labels = ["低", "中", "高"]
        elif len(cuts) == 1:
            labels = ["低", "高"]
        else:
            labels = ["单一"]

        states = np.full(
            len(values),
            "未知",
            dtype=object
        )

        valid = np.isfinite(values)

        indices = np.searchsorted(
            cuts,
            values[valid],
            side="left"
        )

        states[valid] = np.asarray(
            labels
        )[indices]

        result[state_col] = states

    return result


# ==================================================
# 5. 品质标签转换
# ==================================================


def prepare_rough_set_data(
    df,
    thresholds=None,
    require_target=True
):
    """
    将真实CSV转换为粗糙集所需的数据结构。

    class=1、2、3：非变质
    class=4：变质

    thresholds不为空时，强制使用指定阈值重新离散化。
    require_target=False用于没有标签的新样本。
    """

    result = df.copy()

    # =================================
    # 1. 传感器离散化
    # =================================

    # 传入训练集阈值时，必须重新离散化，
    # 确保训练集和测试集使用相同标准。
    if (
        thresholds is not None
        or not all(col in result.columns for col in ATTRS)
    ):
        result = discretize(
            result,
            thresholds
        )

    # =================================
    # 2. 四分类转换为二分类
    # =================================

    if require_target:

        target_col = find_target_column(result)

        raw = result[target_col]

        text = raw.astype("string").str.strip()

        numeric = pd.to_numeric(
            raw,
            errors="coerce"
        )

        numeric_mask = numeric.notna()

        # 数字标签只允许1、2、3、4
        valid_numeric = numeric.isin([1, 2, 3, 4])

        # 文本标签识别
        text_spoiled = (
            text.str.contains("变质", na=False)
            &
            ~text.str.contains("非变质", na=False)
        )

        text_normal = text.str.contains(
            r"非变质|优|良|合格",
            regex=True,
            na=False
        )

        # 检查标签合法性
        valid_text = (
            ~numeric_mask
            &
            (text_spoiled | text_normal)
        )

        valid = (
            (numeric_mask & valid_numeric)
            |
            valid_text
        )

        if not valid.all():

            invalid_values = (
                raw[~valid]
                .astype(str)
                .unique()
                .tolist()
            )

            raise ValueError(
                f"发现缺失或非法品质标签：{invalid_values[:10]}"
            )

        # 生成二分类标签
        spoiled = (
            (numeric_mask & numeric.eq(4))
            |
            text_spoiled
        )

        result[TARGET] = np.where(
            spoiled,
            SPOILED_LABEL,
            NORMAL_LABEL
        )

    return result



# ==================================================
# 6. 等价类划分
# ==================================================

def _equivalence_classes(
    df,
    attrs
):
    """
    根据条件属性组合划分等价类。
    """

    groups = {}

    data = df.reset_index(drop=True)

    for idx, row in data.iterrows():

        key = tuple(
            str(row[a])
            for a in attrs
        )

        groups.setdefault(
            key,
            []
        ).append(idx)

    return list(groups.values())


# ==================================================
# 7. 粗糙集三域划分
# ==================================================

def _get_region(labels):
    """根据等价类标签确定所属区域。"""

    if labels == {SPOILED_LABEL}:
        return "正域"

    if SPOILED_LABEL not in labels:
        return "负域"

    return "边界域"


def three_way_approximation(
    df,
    attrs=None
):
    """
    对变质概念进行三域划分。

    正域：确定属于变质
    负域：确定不属于变质
    边界域：无法确定
    """

    attrs = attrs or ATTRS

    missing = [
        col for col in attrs + [TARGET]
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"粗糙集数据缺少字段：{missing}"
        )

    pos = set()
    neg = set()
    bnd = set()

    data = df.reset_index(drop=True)

    for group in _equivalence_classes(
        data,
        attrs
    ):

        labels = set(
            data.iloc[group][TARGET]
        )

        region = _get_region(labels)

        if region == "正域":
            pos.update(group)

        elif region == "负域":
            neg.update(group)

        else:
            bnd.update(group)

    return {
        "POS": pos,
        "NEG": neg,
        "BND": bnd
    }


# ==================================================
# 8. 最小属性约简
# ==================================================

def find_three_way_reducts(
    df,
    attrs=None
):
    """
    穷举最小属性子集。

    约简标准：
    子集必须保持原始三域的样本划分不变。
    """

    attrs = attrs or ATTRS

    full = three_way_approximation(
        df,
        attrs
    )

    for size in range(1, len(attrs) + 1):

        reducts = []

        for subset in combinations(
            attrs,
            size
        ):

            current = three_way_approximation(
                df,
                list(subset)
            )

            if all(
                current[k] == full[k]
                for k in ["POS", "NEG", "BND"]
            ):
                reducts.append(subset)

        if reducts:
            return reducts

    return [tuple(attrs)]


# ==================================================
# 9. 给样本添加三域标签
# ==================================================

def add_region_labels(
    df,
    regions
):

    result = df.copy().reset_index(drop=True)

    labels = {}

    for idx in regions["POS"]:
        labels[idx] = "正域"

    for idx in regions["NEG"]:
        labels[idx] = "负域"

    for idx in regions["BND"]:
        labels[idx] = "边界域"

    result["分域结果"] = [
        labels.get(i, "未知")
        for i in range(len(result))
    ]

    return result


# ==================================================
# 11. 对新样本进行三域判定
# ==================================================

def predict_rough_regions(
    model,
    new_df
):
    """
    对无标签新样本进行判定。

    已知纯等价类：
        正域 / 负域

    已知混合等价类：
        边界域

    未见过的属性组合：
        边界域（拒绝确定判定）
    """

    data = prepare_rough_set_data(
        new_df,
        thresholds=model["thresholds"],
        require_target=False
    )

    attrs = model["attrs"]

    predictions = []

    for _, row in data.iterrows():

        key = tuple(
            str(row[a])
            for a in attrs
        )

        region = model["rules"].get(
            key,
            "边界域"
        )

        predictions.append(region)

    data["分域结果"] = predictions

    return data
