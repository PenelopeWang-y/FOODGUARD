from pathlib import Path
from datetime import datetime
import io
import itertools
import json
import traceback

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# =========================================================
# FoodGuard - integrated Streamlit application
# Replace the existing project-root app.py with this file.
# Existing models/, outputs/, data/, and src/ folders are reused.
# =========================================================

ROOT = Path(__file__).resolve().parent
RAW_FEATURES = [
    "Temperature", "Humidity",
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138",
]
CLASS_NAMES = {1: "优", 2: "良", 3: "合格", 4: "变质"}
CLASS_ORDER = [1, 2, 3, 4]
ROUGH_SENSOR_MAP = {
    "MQ2": "Mq-2",
    "MQ3": "Mq-3",
    "MQ135": "Mq-135",
}
ROUGH_ATTRS = ["MQ2_state", "MQ3_state", "MQ135_state"]

DIAG_MODEL_PATH = ROOT / "models" / "beef_quality_rf_minute.joblib"
FORECAST_MODEL_DIR = ROOT / "models" / "forecast"
FORECAST_METRICS_PATH = ROOT / "outputs" / "forecast_models" / "forecast_model_comparison.csv"
MINUTE_DATA_PATH = ROOT / "data" / "processed" / "minute_data.csv"
BASELINE_OUTPUT_DIR = ROOT / "outputs" / "baseline"
FORECAST_OUTPUT_DIR = ROOT / "outputs" / "forecast_models"

st.set_page_config(
    page_title="FoodGuard 食品品质诊断平台",
    page_icon="🥩",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ----------------------------- FoodGuard visual system -----------------------------
# Local CSS only: system font stack, no remote fonts, scripts, or image assets.
st.markdown("""
<style>
:root {
    --fg-bg: #F8F5EF;
    --fg-surface: #FFFEFB;
    --fg-surface-soft: #F2EDE4;
    --fg-ink: #292B2A;
    --fg-muted: #77766F;
    --fg-orange: #C87545;
    --fg-orange-dark: #A95D35;
    --fg-orange-soft: #F7E8DC;
    --fg-border: #E8E0D5;
    --fg-shadow: 0 8px 24px rgba(58, 43, 29, .07);
}
html { scroll-behavior: smooth; scroll-padding-top: 76px; }
.stApp, [data-testid="stAppViewContainer"] { background: var(--fg-bg); color: var(--fg-ink); }
[data-testid="stHeader"] { background: rgba(248,245,239,.82); backdrop-filter: blur(12px); }
[data-testid="stMainBlockContainer"] { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #F1ECE3; border-right: 1px solid var(--fg-border); }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: var(--fg-ink); }
html, body, [class*="st-"], [data-testid="stMarkdownContainer"] {
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
    "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
}
h1, h2, h3, h4 { color: #30312E; letter-spacing: -.025em; }
p, label, li { color: #484943; }
[data-testid="stCaptionContainer"] { color: var(--fg-muted); }
/* Hide the icon ligature fallback text while keeping the upload button label. */
.st-key-fg_left_panel [data-testid="stIconMaterial"] {
  font-size: 0 !important; line-height: 0 !important;
}

/* Hero */
.fg-hero {
    position: relative; overflow: hidden; padding: 2.1rem 2.3rem 2rem;
    margin: .2rem 0 1.25rem; border: 1px solid #E9DCCF; border-radius: 24px;
    background: linear-gradient(115deg, #FFFEFB 0%, #FBF2E8 58%, #F6E5D7 100%);
    box-shadow: var(--fg-shadow);
}
.fg-hero:after {
    content: ""; position: absolute; width: 250px; height: 250px; right: -75px; top: -115px;
    border-radius: 50%; border: 1px solid rgba(200,117,69,.22);
    box-shadow: 0 0 0 26px rgba(200,117,69,.045), 0 0 0 54px rgba(200,117,69,.035);
    pointer-events: none;
}
.fg-eyebrow { color: var(--fg-orange-dark); font-size: .78rem; font-weight: 750; letter-spacing: .16em; text-transform: uppercase; }
.fg-hero h1 { margin: .45rem 0 .25rem; font-size: clamp(2.1rem, 4vw, 3.15rem); font-weight: 800; color: #292B2A; }
.fg-hero p { max-width: 780px; margin: .55rem 0 1.15rem; color: #68665F; font-size: 1rem; line-height: 1.8; }
.fg-hero-cta {
    display: inline-flex; align-items: center; gap: .55rem; padding: .72rem 1.1rem;
    color: #fff !important; background: var(--fg-orange); border-radius: 12px;
    text-decoration: none !important; font-weight: 700; box-shadow: 0 5px 14px rgba(169,93,53,.2);
    transition: transform 150ms ease-out, box-shadow 150ms ease-out, background 150ms ease-out;
}
.fg-hero-cta:hover { transform: translateY(-2px); background: var(--fg-orange-dark); box-shadow: 0 9px 20px rgba(169,93,53,.27); }

/* Streamlit tabs become the sticky primary navigation. */
div[data-testid="stTabs"] > div[role="tablist"] {
    position: sticky; top: 0; z-index: 100; gap: .35rem; padding: .55rem .6rem; min-height: 80px;
    transition: min-height 200ms ease-out, padding 200ms ease-out, box-shadow 200ms ease-out;
    margin: .25rem 0 1.25rem; border: 1px solid rgba(232,224,213,.9); border-radius: 16px;
    background: rgba(255,254,251,.88); backdrop-filter: blur(12px);
    box-shadow: 0 5px 18px rgba(58,43,29,.06);
}
div[data-testid="stTabs"] > div[role="tablist"].fg-scrolled {
    min-height: 64px !important; padding: .3rem .6rem !important;
    background: rgba(255,254,251,.91); box-shadow: 0 7px 22px rgba(58,43,29,.10);
}
div[data-testid="stTabs"] button[role="tab"] {
    min-height: 42px; padding: .55rem 1rem; border-radius: 11px; color: #68665F;
    font-weight: 650; transition: background 150ms ease-out, color 150ms ease-out, transform 150ms ease-out;
}
div[data-testid="stTabs"] button[role="tab"]:hover { background: #F6E8DC; color: var(--fg-orange-dark); transform: translateY(-2px); }
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { background: var(--fg-orange-soft); color: var(--fg-orange-dark); }

/* Cards, metrics, buttons, upload panel, tables. */
div[data-testid="stMetric"] {
    padding: 1rem 1.1rem; border: 1px solid var(--fg-border); border-radius: 16px;
    background: var(--fg-surface); box-shadow: 0 3px 12px rgba(58,43,29,.035);
    transition: transform 150ms ease-out, box-shadow 150ms ease-out, background 150ms ease-out;
}
div[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 9px 22px rgba(58,43,29,.10); background: #FCF8F2; }
div[data-testid="stMetricLabel"] { color: var(--fg-muted); }
div[data-testid="stMetricValue"] { color: #34332F; font-weight: 760; }
.stButton > button, .stDownloadButton > button, [data-testid="stFileUploader"] button {
    border-radius: 11px; border: 1px solid #D9B69D; background: #FFF9F3; color: #8E4E2D;
    font-weight: 680; transition: transform 150ms ease-out, box-shadow 150ms ease-out, background 150ms ease-out;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFileUploader"] button:hover {
    transform: translateY(-2px); background: #F4E3D5; border-color: #C87545;
    color: #824326; box-shadow: 0 7px 17px rgba(58,43,29,.12);
}
[data-testid="stFileUploader"] section {
    border: 1.5px dashed #D8B79F; border-radius: 16px; background: rgba(255,254,251,.8);
}
[data-testid="stFileUploader"] section:hover { background: #FBF0E6; border-color: var(--fg-orange); }
[data-testid="stAlert"] { border-radius: 14px; border-width: 1px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--fg-border); border-radius: 13px; overflow: hidden; }
[data-testid="stExpander"] { border: 1px solid var(--fg-border); border-radius: 13px; background: var(--fg-surface); }
hr { border-color: var(--fg-border); }

/* Hover dropdown for the explainability/research-method menu. */
.fg-research-nav { display: flex; align-items: center; gap: .5rem; margin: .1rem 0 1.1rem; }
.fg-dropdown { position: relative; display: inline-block; }
.fg-dropdown-trigger { display: inline-flex; align-items: center; gap: .5rem; padding: .65rem .9rem; border: 1px solid var(--fg-border); border-radius: 11px; background: #FFFEFB; color: #514D46; font-weight: 700; }
.fg-dropdown-menu {
    display: block; visibility: hidden; opacity: 0; pointer-events: none;
    position: absolute; top: 100%; left: 0; min-width: 205px; padding: .45rem;
    border: 1px solid var(--fg-border); border-radius: 13px; background: #FFFEFB;
    box-shadow: 0 12px 28px rgba(58,43,29,.13); z-index: 200;
    transform: translateY(-8px);
    transition: opacity 200ms ease-out 300ms, transform 200ms ease-out 300ms, visibility 0s linear 500ms;
}
.fg-dropdown:hover .fg-dropdown-menu, .fg-dropdown:focus-within .fg-dropdown-menu {
    visibility: visible; opacity: 1; pointer-events: auto; transform: translateY(0);
    transition: opacity 200ms ease-out 120ms, transform 200ms ease-out 120ms, visibility 0s linear 120ms;
}
.fg-dropdown-menu a.fg-active { background: #F7E8DC; color: var(--fg-orange-dark) !important; }
.fg-dropdown-menu a { display: block; padding: .62rem .72rem; border-radius: 8px; color: #514D46 !important; text-decoration: none !important; font-weight: 600; }
.fg-dropdown-menu a:hover { background: #F7E8DC; color: var(--fg-orange-dark) !important; }
.fg-anchor { scroll-margin-top: 84px; height: 1px; }
@media (max-width: 760px) {
    [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
    .fg-hero { padding: 1.5rem; border-radius: 18px; }
    div[data-testid="stTabs"] > div[role="tablist"] { overflow-x: auto; }
}
</style>
""", unsafe_allow_html=True)


# ----------------------------- Shared helpers -----------------------------

def class_text(value):
    try:
        label = int(value)
    except (TypeError, ValueError):
        return f"未知类别（{value}）"
    return f"{label} - {CLASS_NAMES.get(label, '未知')}"


def read_csv_bytes(raw_bytes):
    last_error = None
    for encoding in ("utf-8-sig", "gbk", "utf-8"):
        try:
            frame = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, low_memory=False)
            frame.columns = [str(c).replace("\ufeff", "").strip() for c in frame.columns]
            return frame
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"无法识别CSV编码：{last_error}")


def read_csv_path(path):
    last_error = None
    for encoding in ("utf-8-sig", "gbk", "utf-8"):
        try:
            frame = pd.read_csv(path, encoding=encoding, low_memory=False)
            frame.columns = [str(c).replace("\ufeff", "").strip() for c in frame.columns]
            return frame
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"无法读取文件 {path}：{last_error}")


def prepare_minute_data(raw_df):
    """Aggregate raw sensor rows into one median sensor record per minute."""
    required = RAW_FEATURES + ["minutes"]
    missing = [col for col in required if col not in raw_df.columns]
    if missing:
        raise ValueError(
            "上传文件缺少必要字段：" + "、".join(missing)
            + "。请使用包含 minutes、Temperature、Humidity 和8路MQ传感器的CSV。"
        )

    work = raw_df[required].copy()
    for col in required:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    invalid_time = int(work["minutes"].isna().sum())
    work = work.dropna(subset=["minutes"]).copy()
    if work.empty:
        raise ValueError("minutes字段没有可用的数值时间记录。")

    valid_raw_count = len(work)
    minute_df = (
        work.groupby("minutes", as_index=False)[RAW_FEATURES]
        .median()
        .sort_values("minutes")
        .reset_index(drop=True)
    )

    # Preserve optional labels only for offline data inspection; never use them as model inputs.
    if "class" in raw_df.columns:
        label_work = raw_df[["minutes", "class"]].copy()
        label_work["minutes"] = pd.to_numeric(label_work["minutes"], errors="coerce")
        label_work["class"] = pd.to_numeric(label_work["class"], errors="coerce")
        label_work = label_work.dropna(subset=["minutes", "class"])
        if not label_work.empty:
            label_mode = (
                label_work.groupby("minutes")["class"]
                .agg(lambda s: int(s.mode().iloc[0]))
                .rename("class")
                .reset_index()
            )
            minute_df = minute_df.merge(label_mode, on="minutes", how="left")

    if minute_df.empty:
        raise ValueError("聚合后没有可用的分钟级数据。")
    return minute_df, invalid_time, valid_raw_count


@st.cache_resource(show_spinner=False)
def load_joblib(path_string):
    return joblib.load(path_string)


def unpack_model_bundle(path):
    bundle = load_joblib(str(path))
    if isinstance(bundle, dict) and "pipeline" in bundle:
        return bundle["pipeline"], bundle.get("features", RAW_FEATURES), bundle
    return bundle, RAW_FEATURES, {}


def predict_with_confidence(model, X):
    prediction = np.asarray(model.predict(X))
    probabilities = None
    confidence = None
    if hasattr(model, "predict_proba"):
        try:
            probabilities = np.asarray(model.predict_proba(X))
            confidence = np.max(probabilities, axis=1)
        except Exception:
            probabilities = None
            confidence = None
    return prediction, confidence, probabilities


def select_forecast_model_name(horizon):
    """Select a model only when the validation split supports a valid four-class comparison."""
    if not FORECAST_METRICS_PATH.exists():
        return "RandomForest", "未找到预测模型验证集比较文件，暂用RandomForest基准模型。"
    try:
        metrics = read_csv_path(FORECAST_METRICS_PATH)
        required = {"Horizon", "Model", "Split", "Macro F1 (all 4)", "Balanced Accuracy"}
        if not required.issubset(metrics.columns):
            return "RandomForest", "预测模型比较文件字段不完整，暂用RandomForest基准模型。"

        subset = metrics[
            (pd.to_numeric(metrics["Horizon"], errors="coerce") == horizon)
            & (metrics["Split"].astype(str).str.lower() == "validation")
            & (metrics["Model"].astype(str).isin(["RandomForest", "ExtraTrees"]))
        ].copy()
        if subset.empty:
            return "RandomForest", "没有该预测跨度的验证集记录，暂用RandomForest基准模型。"

        # Do not rank models on a validation split that contains only a subset of classes.
        if "Four-class Evaluation Valid" in subset.columns:
            valid_mask = subset["Four-class Evaluation Valid"].astype(str).str.lower().isin(
                ["true", "1", "yes"]
            )
            subset = subset[valid_mask].copy()
        elif "Class Coverage" in subset.columns:
            subset = subset[subset["Class Coverage"].astype(str).str.strip() == "4/4"].copy()
        else:
            support_cols = [f"Class_{i}_Support" for i in (1, 2, 3, 4)]
            if all(col in subset.columns for col in support_cols):
                for col in support_cols:
                    subset[col] = pd.to_numeric(subset[col], errors="coerce").fillna(0)
                subset = subset[(subset[support_cols] > 0).all(axis=1)].copy()

        if subset.empty:
            return (
                "RandomForest",
                "当前验证集未覆盖全部四个品质类别，不能进行有效四分类模型排名；"
                "暂用RandomForest基准模型，预测结果仅供研究演示。"
            )

        for col in ("Macro F1 (all 4)", "Balanced Accuracy"):
            subset[col] = pd.to_numeric(subset[col], errors="coerce")
        subset = subset.dropna(subset=["Macro F1 (all 4)", "Balanced Accuracy"])
        if subset.empty:
            return "RandomForest", "验证集四分类指标无有效数值，暂用RandomForest基准模型。"

        subset = subset.sort_values(
            ["Macro F1 (all 4)", "Balanced Accuracy"], ascending=False
        )
        return str(subset.iloc[0]["Model"]), "依据覆盖全部四类的验证集Macro-F1及Balanced Accuracy选择。"
    except Exception as exc:
        return "RandomForest", f"读取模型比较结果失败（{exc}），暂用RandomForest基准模型。"


def make_forecast_input(minute_df, feature_columns):
    if len(minute_df) < 10:
        raise ValueError(f"未来预测至少需要连续10个分钟记录；当前只有{len(minute_df)}个。")
    tail = minute_df.tail(10).reset_index(drop=True)
    time_diffs = np.diff(tail["minutes"].to_numpy(dtype=float))
    if not np.all(time_diffs == 1):
        raise ValueError("最后10条分钟记录并非连续的每分钟数据，暂不生成未来预测。")

    row = {}
    for col in feature_columns:
        if "_lag" not in col:
            raise ValueError(f"预测模型特征名称异常：{col}")
        base, lag_text = col.rsplit("_lag", 1)
        lag = int(lag_text)
        if base not in RAW_FEATURES or lag < 0 or lag > 9:
            raise ValueError(f"预测模型包含未知特征：{col}")
        row[col] = tail.iloc[9 - lag][base]
    return pd.DataFrame([row], columns=feature_columns)


def extract_feature_importance(model, feature_names):
    estimator = model
    if hasattr(model, "named_steps"):
        for step_name in reversed(list(model.named_steps.keys())):
            candidate = model.named_steps[step_name]
            if hasattr(candidate, "feature_importances_"):
                estimator = candidate
                break
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_)
        if len(values) == len(feature_names):
            return pd.DataFrame({"特征": feature_names, "重要性": values}).sort_values(
                "重要性", ascending=False
            )
    return pd.DataFrame(columns=["特征", "重要性"])


def build_text_report(file_name, minute_df, diagnosis, forecasts, notes, rough_result=None):
    lines = [
        "FoodGuard 食品品质诊断与预测报告",
        "=" * 56,
        f"生成时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}",
        f"输入文件：{file_name}",
        f"聚合后分钟记录数：{len(minute_df)}",
        f"分钟范围：{minute_df['minutes'].iloc[0]} 至 {minute_df['minutes'].iloc[-1]}",
        "",
        "一、当前品质诊断",
    ]
    if diagnosis:
        lines.extend([
            f"预测类别：{class_text(diagnosis['class'])}",
            f"最大类别得分：{diagnosis['confidence']}",
            f"诊断模型：{diagnosis['model']}",
        ])
    else:
        lines.append("未能完成当前品质诊断。")

    lines.extend(["", "二、未来品质预测"])
    if forecasts:
        for item in forecasts:
            lines.append(
                f"{item['horizon']}分钟后：{class_text(item['class'])}；"
                f"模型={item['model']}；最大类别得分={item['confidence']}"
            )
    else:
        lines.append("未能完成未来预测。")

    if rough_result:
        lines.extend([
            "", "三、粗糙集可解释分析",
            f"当前样本三域判定：{rough_result.get('current_region', '未计算')}",
            f"最小属性约简：{rough_result.get('reduct_text', '未计算')}",
            "说明：粗糙集仅作为研究性解释模块，不替代四分类诊断模型。",
        ])

    lines.extend(["", "四、数据与模型说明"])
    lines.extend(f"- {note}" for note in notes)
    lines.extend([
        "",
        "重要提示：本系统为基于给定数据集的研究/演示原型。",
        "模型输出不等同于食品安全检测、实验室检验或监管认证，",
        "不得单独用于食品放行、食用安全或商业质量判定。",
    ])
    return "\n".join(lines)


# ----------------------------- Rough-set engine -----------------------------
# Implemented in this app so the page remains compatible with the current
# project even if src/rough_set.py is an older teaching-demo version.

def _rough_discretize(frame, thresholds):
    result = frame.copy()
    for attr, source_col in ROUGH_SENSOR_MAP.items():
        t1, t2 = thresholds[attr]
        values = pd.to_numeric(result[source_col], errors="coerce")
        result[f"{attr}_state"] = np.select(
            [values <= t1, values <= t2], ["低", "中"], default="高"
        )
        result.loc[values.isna(), f"{attr}_state"] = "缺失"
    return result


def _rough_regions(frame, attrs, target_col="_spoiled"):
    regions = {"POS": set(), "NEG": set(), "BND": set()}
    groups = frame.reset_index(drop=True).groupby(attrs, dropna=False, sort=False).indices
    labels = frame.reset_index(drop=True)[target_col].to_numpy()
    for indices in groups.values():
        values = set(int(labels[i]) for i in indices)
        if values == {1}:
            regions["POS"].update(int(i) for i in indices)
        elif values == {0}:
            regions["NEG"].update(int(i) for i in indices)
        else:
            regions["BND"].update(int(i) for i in indices)
    return regions


def _rough_reducts(frame):
    full = _rough_regions(frame, ROUGH_ATTRS)
    for size in range(1, len(ROUGH_ATTRS) + 1):
        found = []
        for subset in itertools.combinations(ROUGH_ATTRS, size):
            current = _rough_regions(frame, list(subset))
            if all(current[key] == full[key] for key in ("POS", "NEG", "BND")):
                found.append(tuple(subset))
        if found:
            return found
    return [tuple(ROUGH_ATTRS)]


def run_rough_set_analysis(labeled_df, current_minute_df):
    required = list(ROUGH_SENSOR_MAP.values()) + ["class"]
    missing = [c for c in required if c not in labeled_df.columns]
    if missing:
        raise ValueError(f"本地标注数据缺少字段：{missing}")

    data = labeled_df[required].copy()
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna().copy()
    data = data[data["class"].isin(CLASS_ORDER)].reset_index(drop=True)
    if len(data) < 20 or data["class"].nunique() < 2:
        raise ValueError("可用标注样本不足，或品质类别不完整，无法建立粗糙集规则。")

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

    train_raw, test_raw = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["class"],
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    thresholds = {}
    for attr, source_col in ROUGH_SENSOR_MAP.items():
        q1, q2 = train_raw[source_col].quantile([1 / 3, 2 / 3]).to_list()
        thresholds[attr] = [float(q1), float(q2)]

    train = _rough_discretize(train_raw, thresholds)
    test = _rough_discretize(test_raw, thresholds)
    train["_spoiled"] = (train["class"] == 4).astype(int)
    test["_spoiled"] = (test["class"] == 4).astype(int)

    reducts = _rough_reducts(train)
    selected_attrs = list(reducts[0])
    train_regions = _rough_regions(train, selected_attrs)

    train_labels = {}
    for region_name, indices in (("正域", train_regions["POS"]),
                                 ("负域", train_regions["NEG"]),
                                 ("边界域", train_regions["BND"])):
        for idx in indices:
            train_labels[idx] = region_name
    train["分域结果"] = [train_labels[i] for i in range(len(train))]

    # Rules are learned only from the training partition.
    rule_map = {}
    rule_rows = []
    grouped = train.groupby(selected_attrs, dropna=False, sort=False)
    for key, group in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        labels = set(group["_spoiled"].astype(int).tolist())
        if labels == {1}:
            region = "正域"
        elif labels == {0}:
            region = "负域"
        else:
            region = "边界域"
        rule_map[key_tuple] = region
        row = {attr: value for attr, value in zip(selected_attrs, key_tuple)}
        row.update({
            "训练样本数": int(len(group)),
            "变质样本数": int(group["_spoiled"].sum()),
            "非变质样本数": int((1 - group["_spoiled"]).sum()),
            "变质比例": float(group["_spoiled"].mean()),
            "分域结果": region,
        })
        rule_rows.append(row)

    # Apply training rules to the held-out stratified sample. Unseen combinations abstain.
    test_regions = []
    for _, row in test.iterrows():
        key = tuple(row[attr] for attr in selected_attrs)
        test_regions.append(rule_map.get(key, "边界域"))
    test["分域结果"] = test_regions
    known_mask = test["分域结果"].isin(["正域", "负域"])
    coverage = float(known_mask.mean()) if len(test) else 0.0
    metrics = {
        "coverage": coverage,
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "confusion_matrix": None,
    }
    if known_mask.any():
        y_true = test.loc[known_mask, "_spoiled"].astype(int).to_numpy()
        y_pred = (test.loc[known_mask, "分域结果"] == "正域").astype(int).to_numpy()
        metrics.update({
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        })

    # Classify the latest uploaded sensor point with the learned rule table.
    current = current_minute_df.tail(1).copy()
    current_states = {}
    if not current.empty:
        for attr, source_col in ROUGH_SENSOR_MAP.items():
            value = pd.to_numeric(current.iloc[0][source_col], errors="coerce")
            if pd.isna(value):
                current_states[f"{attr}_state"] = "缺失"
            else:
                t1, t2 = thresholds[attr]
                current_states[f"{attr}_state"] = "低" if value <= t1 else ("中" if value <= t2 else "高")
        current_key = tuple(current_states.get(attr, "缺失") for attr in selected_attrs)
        current_region = rule_map.get(current_key, "边界域")
    else:
        current_key = tuple()
        current_region = "无法判定"

    reduct_text = "；".join(", ".join(x.replace("_state", "") for x in reduct) for reduct in reducts)
    return {
        "thresholds": thresholds,
        "train": train,
        "test": test,
        "train_regions": train_regions,
        "reducts": reducts,
        "selected_attrs": selected_attrs,
        "rule_map": rule_map,
        "rule_table": pd.DataFrame(rule_rows),
        "metrics": metrics,
        "test_class_distribution": test["class"].value_counts().sort_index(),
        "current_states": current_states,
        "current_key": current_key,
        "current_region": current_region,
        "reduct_text": reduct_text,
    }


def load_optional_text(path):
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        try:
            return path.read_text(encoding="gbk")
        except Exception:
            return None


def dataframe_csv_bytes(frame):
    return frame.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


# ============================= Multipage FoodGuard UI =============================

# Keep all styling local: no CDN, remote fonts, external scripts, or remote images.
st.markdown("""
<style>
:root {
  --fg-bg: #F8F5EF;
  --fg-surface: #FFFEFB;
  --fg-soft: #F2EDE4;
  --fg-ink: #292B2A;
  --fg-muted: #77766F;
  --fg-orange: #C87545;
  --fg-orange-dark: #A95D35;
  --fg-orange-soft: #F7E8DC;
  --fg-border: #E8E0D5;
}
html { scroll-behavior: smooth; scroll-padding-top: 92px; }
.stApp, [data-testid="stAppViewContainer"] { background: var(--fg-bg); color: var(--fg-ink); }
[data-testid="stHeader"] { background: rgba(248,245,239,.86); backdrop-filter: blur(12px); }
[data-testid="stMainBlockContainer"] { max-width: 1440px; padding-top: 1.3rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #F1ECE3; border-right: 1px solid var(--fg-border); }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
html, body, [class*="st-"], [data-testid="stMarkdownContainer"] {
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
  "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
}
h1, h2, h3, h4 { color: #30312E; letter-spacing: -.025em; }
p, label, li { color: #484943; }
[data-testid="stCaptionContainer"] { color: var(--fg-muted); }
/* Fixed upload dock: independent of Streamlit's collapsible sidebar state. */
.st-key-fg_left_panel {
  /* Align the fixed upload panel below Streamlit's top toolbar. */
  position: fixed !important; left: 0 !important; top: 3.5rem !important; bottom: 0 !important;
  z-index: 1100 !important; box-sizing: border-box !important;
  width: 300px !important; height: auto !important; overflow-y: auto !important;
  padding: 1.35rem 1.1rem 1.5rem !important;
  background: #F1ECE3 !important; border-right: 1px solid #E8E0D5 !important;
  box-shadow: 5px 0 22px rgba(58,43,29,.035) !important;
}
.st-key-fg_left_panel [data-testid="stVerticalBlock"] { gap: .75rem; }
.st-key-fg_left_panel [data-testid="stFileUploader"] {
  border: 1px dashed #D9B99F; border-radius: 13px; padding: .55rem;
  background: rgba(255,254,251,.72);
}
[data-testid="stMainBlockContainer"] {
  width: calc(100vw - 340px) !important; max-width: calc(100vw - 340px) !important;
  margin-left: 300px !important; margin-right: 24px !important;
  padding-left: 24px !important; padding-right: 24px !important;
}
/* On compact browser windows, move the upload panel above the content.
   Use a generous breakpoint because browser zoom changes the CSS viewport width. */
@media screen and (max-width: 1200px) {
  html body .st-key-fg_left_panel {
    position: relative !important; inset: auto !important; left: auto !important;
    top: auto !important; bottom: auto !important; z-index: 1 !important;
    display: block !important; box-sizing: border-box !important;
    width: 100% !important; max-width: 100% !important;
    height: auto !important; min-height: 0 !important; max-height: none !important;
    margin: 0 0 1rem !important; padding: 1rem 1.1rem !important;
    border-right: 0 !important; border-bottom: 1px solid #E8E0D5 !important;
    box-shadow: none !important; overflow: visible !important;
  }
  html body [data-testid="stMainBlockContainer"] {
    position: relative !important; box-sizing: border-box !important;
    width: 100% !important; max-width: 100% !important;
    margin: 0 auto !important; padding: 1rem !important;
  }
}
@media screen and (max-width: 600px) {
  html body .st-key-fg_left_panel { padding: .75rem !important; }
  html body .st-key-fg_left_panel [data-testid="stFileUploader"] { padding: .35rem !important; }
}

/* Sticky top navigation: real clickable page links, not radio controls. */
.st-key-fg_top_nav {
  position: sticky; top: 2.75rem; z-index: 1000;
  margin: .15rem 0 1.5rem; padding: .58rem .68rem;
  border: 1px solid rgba(232,224,213,.94); border-radius: 15px;
  background: rgba(255,254,251,.92); backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  box-shadow: 0 5px 18px rgba(58,43,29,.055);
  transition: padding 200ms ease-out, box-shadow 200ms ease-out, background 200ms ease-out;
}
.st-key-fg_top_nav.fg-scrolled {
  padding-top: .30rem; padding-bottom: .30rem;
  background: rgba(255,254,251,.96); box-shadow: 0 7px 22px rgba(58,43,29,.12);
}
.st-key-fg_top_nav [data-testid="stHorizontalBlock"] { gap: .3rem; align-items: center; }
.st-key-fg_top_nav .stButton { width: 100%; }
.st-key-fg_top_nav .stButton > button {
  width: 100%; min-height: 42px; padding: .52rem .38rem;
  border: 1px solid transparent; border-radius: 10px;
  background: transparent; color: #68665F; white-space: nowrap;
  font-size: .94rem; font-weight: 680;
  transition: background 150ms ease-out, color 150ms ease-out,
              border-color 150ms ease-out, transform 150ms ease-out, box-shadow 150ms ease-out;
}
.st-key-fg_top_nav .stButton > button:hover {
  background: #F6E8DC; border-color: #EBD2C0; color: #A95D35;
  transform: translateY(-2px); box-shadow: 0 4px 10px rgba(169,93,53,.09);
}
.st-key-fg_top_nav .stButton > button[kind="primary"] {
  background: #F7E8DC; border-color: #E8CDB8; color: #A95D35;
  box-shadow: inset 0 -2px 0 rgba(200,117,69,.34);
}
.st-key-fg_top_nav .stButton > button[kind="primary"]:hover {
  background: #F1DCCB; border-color: #DDB99F; color: #8F4E2D;
}
@media (max-width: 900px) {
  .st-key-fg_top_nav { overflow-x: auto; }
  .st-key-fg_top_nav [data-testid="stHorizontalBlock"] { min-width: 850px; }
}

/* Hero and page headings. */
.fg-hero {
  position: relative; overflow: hidden; padding: 2.6rem 2.7rem 2.4rem;
  margin: .2rem 0 1.5rem; border: 1px solid #E9DCCF; border-radius: 26px;
  background: linear-gradient(115deg, #FFFEFB 0%, #FBF2E8 58%, #F6E5D7 100%);
  box-shadow: 0 8px 24px rgba(58,43,29,.07);
}
.fg-hero:after {
  content: ""; position: absolute; width: 270px; height: 270px; right: -75px; top: -125px;
  border-radius: 50%; border: 1px solid rgba(200,117,69,.22);
  box-shadow: 0 0 0 28px rgba(200,117,69,.045), 0 0 0 58px rgba(200,117,69,.035);
  pointer-events: none;
}
.fg-eyebrow { color: var(--fg-orange-dark); font-size: .78rem; font-weight: 760; letter-spacing: .16em; text-transform: uppercase; }
.fg-hero h1 { margin: .55rem 0 .35rem; font-size: clamp(2.6rem, 5vw, 4.1rem); font-weight: 820; color: #292B2A; }
.fg-hero p { max-width: 800px; margin: .7rem 0 1.2rem; color: #68665F; font-size: 1.02rem; line-height: 1.9; }
.fg-page-kicker { color: var(--fg-orange-dark); font-size: .76rem; font-weight: 760; letter-spacing: .14em; }
.fg-page-title { font-size: 2rem; font-weight: 800; margin: .25rem 0 .3rem; color: var(--fg-ink); }
.fg-page-desc { color: var(--fg-muted); margin-bottom: 1.3rem; }
.fg-hero-cta {
  display: inline-flex; align-items: center; gap: .55rem; padding: .78rem 1.15rem;
  color: #fff !important; background: var(--fg-orange); border-radius: 12px;
  text-decoration: none !important; font-weight: 720; box-shadow: 0 5px 14px rgba(169,93,53,.2);
  transition: transform 150ms ease-out, box-shadow 150ms ease-out, background 150ms ease-out;
}
.fg-hero-cta:hover { transform: translateY(-2px); background: var(--fg-orange-dark); box-shadow: 0 9px 20px rgba(169,93,53,.27); }

/* Cards, metrics, inputs, tables. */
div[data-testid="stMetric"], div[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--fg-border); border-radius: 16px;
}
div[data-testid="stMetric"] {
  padding: .95rem 1.05rem; border: 1px solid var(--fg-border); border-radius: 16px;
  background: var(--fg-surface); box-shadow: 0 3px 12px rgba(58,43,29,.035);
  transition: transform 150ms ease-out, box-shadow 150ms ease-out, background 150ms ease-out;
}
div[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 9px 22px rgba(58,43,29,.10); background: #FCF8F2; }
div[data-testid="stMetricLabel"] { color: var(--fg-muted); }
div[data-testid="stMetricValue"] { color: #34332F; font-weight: 760; }
.stButton > button, .stDownloadButton > button, [data-testid="stFileUploader"] button {
  border-radius: 11px; border: 1px solid #D9B69D; background: #FFF9F3; color: #8E4E2D;
  font-weight: 680; transition: transform 150ms ease-out, box-shadow 150ms ease-out, background 150ms ease-out;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFileUploader"] button:hover {
  transform: translateY(-2px); background: #F4E3D5; border-color: #C87545;
  color: #824326; box-shadow: 0 7px 17px rgba(58,43,29,.12);
}
.stButton > button[kind="primary"] { background: var(--fg-orange); color: #fff; border-color: var(--fg-orange); }
.stButton > button[kind="primary"]:hover { background: var(--fg-orange-dark); color: #fff; }
[data-testid="stFileUploader"] section { border: 1.5px dashed #D8B79F; border-radius: 16px; background: rgba(255,254,251,.8); }
[data-testid="stFileUploader"] section:hover { background: #FBF0E6; border-color: var(--fg-orange); }
[data-testid="stAlert"] { border-radius: 14px; border-width: 1px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--fg-border); border-radius: 13px; overflow: hidden; }
[data-testid="stExpander"] { border: 1px solid var(--fg-border); border-radius: 13px; background: var(--fg-surface); }
hr { border-color: var(--fg-border); }

/* Research dropdown with a continuous hover bridge. */
.fg-research-nav { display: flex; align-items: center; gap: .5rem; margin: .1rem 0 1.1rem; }
.fg-dropdown { position: relative; display: inline-block; }
.fg-dropdown-trigger { display: inline-flex; align-items: center; gap: .5rem; padding: .65rem .9rem; border: 1px solid var(--fg-border); border-radius: 11px; background: #FFFEFB; color: #514D46; font-weight: 700; }
.fg-dropdown-menu {
  display: block; visibility: hidden; opacity: 0; pointer-events: none;
  position: absolute; top: 100%; left: 0; min-width: 205px; padding: .45rem;
  border: 1px solid var(--fg-border); border-radius: 13px; background: #FFFEFB;
  box-shadow: 0 12px 28px rgba(58,43,29,.13); z-index: 200; transform: translateY(-8px);
  transition: opacity 200ms ease-out 300ms, transform 200ms ease-out 300ms, visibility 0s linear 500ms;
}
.fg-dropdown:hover .fg-dropdown-menu, .fg-dropdown:focus-within .fg-dropdown-menu {
  visibility: visible; opacity: 1; pointer-events: auto; transform: translateY(0);
  transition: opacity 200ms ease-out 120ms, transform 200ms ease-out 120ms, visibility 0s linear 120ms;
}
.fg-dropdown-menu a { display: block; padding: .62rem .72rem; border-radius: 8px; color: #514D46 !important; text-decoration: none !important; font-weight: 600; }
.fg-dropdown-menu a:hover, .fg-dropdown-menu a.fg-active { background: #F7E8DC; color: var(--fg-orange-dark) !important; }
.fg-anchor { scroll-margin-top: 100px; height: 1px; }
.fg-feature-card { padding: 1.1rem 1.15rem; border: 1px solid var(--fg-border); border-radius: 17px; background: #FFFEFB; min-height: 145px; box-shadow: 0 4px 14px rgba(58,43,29,.035); transition: transform 150ms ease-out, box-shadow 150ms ease-out, background 150ms ease-out; }
.fg-feature-card:hover { transform: translateY(-2px); box-shadow: 0 9px 22px rgba(58,43,29,.10); background: #FCF8F2; }
.fg-feature-no { color: var(--fg-orange); font-size: .75rem; font-weight: 800; letter-spacing: .12em; }
.fg-feature-title { color: #34332F; font-size: 1.08rem; font-weight: 760; margin: .35rem 0; }
.fg-feature-desc { color: #77766F; font-size: .9rem; line-height: 1.65; }
@media (max-width: 760px) { .fg-hero { padding: 1.6rem; } .fg-hero:after { opacity: .45; } }
</style>
""", unsafe_allow_html=True)

# Persistent left upload panel. It is rendered in the main page rather than
# Streamlit's collapsible sidebar, so visitors always see the CSV uploader.
with st.container(key="fg_left_panel"):
    st.markdown(
        """<div style="display:flex; align-items:center; gap:10px; padding:8px 0 4px;">
        <span aria-hidden="true" style="font-size:42px; line-height:1.1;">🥩</span>
        <span style="font-size:30px; font-weight:800; letter-spacing:-1px; line-height:1.15; color:#292820;">FoodGuard</span>
        </div>""",
        unsafe_allow_html=True,
    )
    st.caption("食品品质智能诊断与预测平台")
    st.divider()
    st.markdown("### 数据输入")
    uploaded_file = st.file_uploader(
        "上传传感器 CSV 文件", type=["csv"], key="fg_sensor_csv",
        help="必需字段：minutes、Temperature、Humidity、Mq-2、Mq-3、Mq-4、Mq-5、Mq-135、Mq-136、Mq-137、Mq-138。class可选。",
    )
    if uploaded_file is not None:
        st.success(f"已选择：{uploaded_file.name}")
    st.divider()
    st.caption("模型文件状态")
    st.write("诊断模型：", "已找到" if DIAG_MODEL_PATH.exists() else "未找到")
    st.write("预测模型：", "已找到" if FORECAST_MODEL_DIR.exists() else "未找到")
    st.write("标注训练数据：", "已找到" if MINUTE_DATA_PATH.exists() else "未找到")
    st.divider()
    st.caption("当前版本")
    st.write("多页面交互版 · 本地模型推理")

PAGES = ["首页", "数据总览", "品质诊断", "未来预测", "可解释分析", "模型评估", "结果中心"]
if "fg_current_page" not in st.session_state:
    st.session_state["fg_current_page"] = "首页"

# A real page switcher: only the selected page's content is rendered.
def go_to_page(page_name):
    st.session_state["fg_current_page"] = page_name

# A compact horizontal button bar gives each page a clear hover and active state.
with st.container(key="fg_top_nav"):
    nav_columns = st.columns([.78, 1.0, .98, .98, 1.12, .98, .98], gap="small")
    for nav_column, page_name in zip(nav_columns, PAGES):
        with nav_column:
            st.button(
                page_name,
                key=f"fg_nav_{PAGES.index(page_name)}",
                type="primary" if st.session_state["fg_current_page"] == page_name else "secondary",
                use_container_width=True,
                on_click=go_to_page,
                args=(page_name,),
            )
current_page = st.session_state["fg_current_page"]

# Sticky navigation + magnetic homepage CTA + local-page scrollspy. No remote assets.
components.html("""
<script>
(() => {
  const doc = window.parent.document;
  const win = window.parent;
  const attach = () => {
    // Upload panel is part of the main document and no longer depends on sidebar JS.
    const nav = doc.querySelector('.st-key-fg_top_nav');
    if (nav && !nav.dataset.fgStickyBound) {
      nav.dataset.fgStickyBound = '1';
      const update = () => nav.classList.toggle('fg-scrolled', win.scrollY > 80);
      win.addEventListener('scroll', update, {passive:true}); update();
    }
    const cta = [...doc.querySelectorAll('button')].find(b => b.innerText.includes('开始品质诊断'));
    if (cta && !cta.dataset.fgMagneticBound) {
      cta.dataset.fgMagneticBound = '1';
      cta.style.transition = 'translate 220ms cubic-bezier(.2,.8,.2,1), transform 150ms ease-out, box-shadow 150ms ease-out';
      doc.addEventListener('pointermove', event => {
        const r = cta.getBoundingClientRect(), dx = event.clientX-(r.left+r.width/2), dy = event.clientY-(r.top+r.height/2);
        const d = Math.hypot(dx,dy);
        cta.style.translate = d < 80 && d > 0 ? `${dx/d*Math.min(12,d*.30)}px ${dy/d*Math.min(12,d*.30)}px` : '0 0';
      }, {passive:true});
      doc.addEventListener('pointerleave', () => { cta.style.translate = '0 0'; });
    }
    const anchors = [...doc.querySelectorAll('.fg-anchor[id^="fg-"]')];
    const links = [...doc.querySelectorAll('.fg-dropdown-menu a[href^="#fg-"]')];
    if (anchors.length && links.length && !doc.documentElement.dataset.fgSpyBound) {
      doc.documentElement.dataset.fgSpyBound = '1';
      const observer = new IntersectionObserver(entries => entries.forEach(entry => {
        if (entry.isIntersecting) links.forEach(link => link.classList.toggle('fg-active', link.getAttribute('href') === `#${entry.target.id}`));
      }), {root:null, rootMargin:'-105px 0px -68% 0px', threshold:0});
      anchors.forEach(a => observer.observe(a));
    }
  };
  attach();
  const mo = new MutationObserver(attach); mo.observe(doc.body,{childList:true,subtree:true});
  win.setTimeout(() => mo.disconnect(), 5000);
})();
</script>
""", height=0, scrolling=False)

# Shared upload processing. The original CSV handling and aggregation rules are unchanged.
raw_data = None
minute_data = pd.DataFrame()
invalid_time_count = 0
valid_raw_count = 0
missing_sensor_count = 0
continuous = False
notes = []
data_error = None
if uploaded_file is not None:
    try:
        raw_data = read_csv_bytes(uploaded_file.getvalue())
        minute_data, invalid_time_count, valid_raw_count = prepare_minute_data(raw_data)
        notes = [
            f"原始CSV记录数：{len(raw_data)}；有效时间记录数：{valid_raw_count}。",
            f"因minutes无效而排除的记录数：{invalid_time_count}。",
            "每分钟传感器特征采用中位数聚合。",
            "缺失传感器值保留为NaN，由训练时保存的模型Pipeline按其预处理步骤处理（如包含插补器）。",
        ]
        if len(minute_data) < 10:
            notes.append("分钟记录少于10条，无法构建未来预测所需的10分钟历史窗口。")
        missing_sensor_count = int(minute_data[RAW_FEATURES].isna().sum().sum())
        continuous = bool(len(minute_data) <= 1 or np.all(np.diff(minute_data["minutes"].to_numpy(dtype=float)) == 1))
    except Exception as exc:
        data_error = str(exc)


def render_page_heading(kicker, title, description):
    st.markdown(
        f'<div class="fg-page-kicker">{kicker}</div><div class="fg-page-title">{title}</div><div class="fg-page-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def compute_diagnosis(frame):
    result, table, probs, importance, error = None, pd.DataFrame(), None, pd.DataFrame(), None
    if not DIAG_MODEL_PATH.exists():
        return result, table, probs, importance, f"没有找到诊断模型：{DIAG_MODEL_PATH.relative_to(ROOT)}"
    try:
        model, features, bundle = unpack_model_bundle(DIAG_MODEL_PATH)
        missing = [col for col in features if col not in frame.columns]
        if missing:
            return result, table, probs, importance, f"诊断模型需要的特征缺失：{missing}"
        pred, conf, proba = predict_with_confidence(model, frame[features])
        table = frame[["minutes"]].copy()
        table["预测类别编号"] = pred.astype(int)
        table["预测类别"] = [class_text(x) for x in pred]
        if conf is not None:
            table["最大类别得分"] = conf.astype(float)
        latest_conf = float(conf[-1]) if conf is not None else None
        result = {"class": int(pred[-1]), "confidence": latest_conf, "model": "Random Forest（分钟级）"}
        if proba is not None:
            classes = getattr(model, "classes_", CLASS_ORDER)
            probs = pd.DataFrame({"品质类别": [class_text(c) for c in classes], "模型得分": proba[-1]}).set_index("品质类别")
        importance = extract_feature_importance(model, features)
        return result, table, probs, importance, None
    except Exception as exc:
        return result, table, probs, importance, f"诊断模型加载或预测失败：{exc}"


def compute_forecasts(frame):
    results, errors = [], []
    if len(frame) < 10:
        return results, ["至少需要10条分钟级记录才能进行未来预测。"]
    tail_times = frame.tail(10)["minutes"].to_numpy(dtype=float)
    if not np.all(np.diff(tail_times) == 1):
        return results, ["最后10条记录的分钟时间不连续，请上传连续时间段数据后再预测。"]
    for horizon in (10, 30, 60):
        model_name, selection_note = select_forecast_model_name(horizon)
        model_path = FORECAST_MODEL_DIR / f"foodguard_{model_name}_{horizon}min.joblib"
        if not model_path.exists():
            alternate = "ExtraTrees" if model_name == "RandomForest" else "RandomForest"
            alternate_path = FORECAST_MODEL_DIR / f"foodguard_{alternate}_{horizon}min.joblib"
            if alternate_path.exists():
                model_name, model_path = alternate, alternate_path
                selection_note += "；首选模型文件缺失，改用另一已保存模型。"
            else:
                errors.append(f"缺少{horizon}分钟预测模型文件。")
                continue
        try:
            model, features, _ = unpack_model_bundle(model_path)
            if len(features) != 100:
                raise ValueError(f"模型特征数量为{len(features)}，预期为100。")
            x_future = make_forecast_input(frame, features)
            pred, conf, proba = predict_with_confidence(model, x_future)
            confidence = float(conf[0]) if conf is not None else None
            item = {"horizon": horizon, "class": int(pred[0]), "model": model_name, "confidence": confidence, "selection_note": selection_note}
            if proba is not None:
                classes = getattr(model, "classes_", CLASS_ORDER)
                item["probabilities"] = pd.DataFrame({"品质类别": [class_text(c) for c in classes], "模型得分": proba[0], "预测跨度": f"{horizon}分钟"})
            results.append(item)
        except Exception as exc:
            errors.append(f"{horizon}分钟预测失败：{exc}")
    return results, errors


# ============================= PAGE: HOME =============================
if current_page == "首页":
    st.markdown("""
    <div class="fg-hero">
      <div class="fg-eyebrow">SMART FOOD QUALITY · SENSOR INTELLIGENCE</div>
      <h1>FoodGuard</h1>
      <p><strong>食品品质智能诊断与预测平台</strong><br>
      基于电子鼻传感器数据，实现食品品质四分类诊断、未来趋势预测、可解释规则分析与根因溯源。</p>
      <div style="color:#A95D35;font-weight:700;letter-spacing:.04em">从数据输入，到品质诊断，再到未来预测。</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("开始品质诊断 →", type="primary", key="fg_home_cta", on_click=go_to_page, args=("品质诊断",)):
        pass
    st.markdown("### 一个入口，完成食品品质智能分析")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("品质诊断", "四分类")
    c2.metric("趋势预测", "10 / 30 / 60分钟")
    c3.metric("传感器输入", "10项特征")
    c4.metric("可解释方法", "3类")
    st.markdown("### 平台功能")
    feature_cols = st.columns(3)
    feature_data = [
        ("01", "数据总览", "CSV读取、分钟聚合、缺失值与零值审计、传感器趋势。", "数据总览"),
        ("02", "品质诊断", "调用已训练分类模型，识别当前食品品质类别并展示特征贡献。", "品质诊断"),
        ("03", "未来预测", "基于最近10分钟连续传感器记录，预测未来10、30、60分钟品质。", "未来预测"),
        ("04", "可解释分析", "结合粗糙集、故障树和图论，展示规则分析与根因候选。", "可解释分析"),
        ("05", "模型评估", "查看诊断模型与未来预测模型的实验评价记录。", "模型评估"),
        ("06", "结果中心", "汇总本次诊断与预测结果，导出CSV和完整报告。", "结果中心"),
    ]
    for i, (number, title, desc, page_name) in enumerate(feature_data):
        with feature_cols[i % 3]:
            st.markdown(f'<div class="fg-feature-card"><div class="fg-feature-no">FOODGUARD / {number}</div><div class="fg-feature-title">{title}</div><div class="fg-feature-desc">{desc}</div></div>', unsafe_allow_html=True)
            st.button(f"进入{title} →", key=f"home_go_{number}", use_container_width=True, on_click=go_to_page, args=(page_name,))
    st.markdown("### 使用流程")
    st.markdown("**01 上传CSV**　→　**02 查看数据质量**　→　**03 运行品质诊断**　→　**04 查看趋势预测**　→　**05 导出分析报告**")
    if uploaded_file is None:
        st.info("请先在左侧上传传感器CSV文件。也可以先浏览各功能页面，了解平台结构。")
    elif data_error:
        st.error(f"数据读取或处理失败：{data_error}")
    else:
        st.success(f"数据已载入：原始记录 {len(raw_data)} 条，聚合后 {len(minute_data)} 个分钟记录。可从上方导航进入各分析页面。")
        if not continuous:
            st.warning("分钟时间轴存在间断。当前诊断仍可运行，但未来预测要求最后10条记录连续。")

# ============================= PAGE: DATA OVERVIEW =============================
elif current_page == "数据总览":
    render_page_heading("DATA WORKSPACE", "数据总览与质量审计", "查看上传数据的时间完整性、传感器质量、统计特征与分钟级趋势。")
    if uploaded_file is None:
        st.info("请先从左侧边栏上传传感器 CSV 文件。")
    elif data_error:
        st.error(f"数据读取或处理失败：{data_error}")
    else:
        st.success(f"CSV读取成功：原始记录 {len(raw_data)} 条，聚合后 {len(minute_data)} 个分钟记录。")
        if not continuous:
            st.warning("分钟时间轴存在间断。当前诊断仍可运行，但未来预测只会在最后10条记录连续时执行。")
        if missing_sensor_count:
            st.warning(f"检测到 {missing_sensor_count} 个传感器缺失值，请检查数据质量。")
        first_time = minute_data["minutes"].iloc[0]
        last_time = minute_data["minutes"].iloc[-1]
        duration = float(last_time - first_time) if len(minute_data) > 1 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("原始记录", f"{len(raw_data):,}")
        m2.metric("分钟级记录", f"{len(minute_data):,}")
        m3.metric("时间跨度", f"{duration:g} 分钟")
        m4.metric("缺失传感器值", f"{missing_sensor_count:,}")

        status_cols = st.columns(3)
        status_cols[0].metric("时间轴连续性", "连续" if continuous else "存在间断")
        status_cols[1].metric("有效时间记录", f"{valid_raw_count:,}")
        status_cols[2].metric("无效时间记录", f"{invalid_time_count:,}")

        st.markdown("#### 传感器数据质量")
        quality_rows = []
        for col in RAW_FEATURES:
            series = pd.to_numeric(minute_data[col], errors="coerce")
            valid = series.dropna()
            quality_rows.append({
                "传感器": col,
                "缺失数": int(series.isna().sum()),
                "缺失比例": float(series.isna().mean()),
                "零值数": int((series == 0).sum()),
                "零值比例": float((series == 0).mean()),
                "最小值": float(valid.min()) if len(valid) else np.nan,
                "中位数": float(valid.median()) if len(valid) else np.nan,
                "最大值": float(valid.max()) if len(valid) else np.nan,
            })
        quality_df = pd.DataFrame(quality_rows)
        st.dataframe(
            quality_df.style.format({"缺失比例": "{:.1%}", "零值比例": "{:.1%}", "最小值": "{:.3f}", "中位数": "{:.3f}", "最大值": "{:.3f}"}),
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### 传感器趋势")
        selected_sensors = st.multiselect(
            "选择要查看的传感器",
            RAW_FEATURES,
            default=["Temperature", "Humidity", "Mq-2", "Mq-135"],
            key="overview_sensor_selection",
        )
        if selected_sensors:
            st.line_chart(minute_data.set_index("minutes")[selected_sensors], width="stretch")
        else:
            st.caption("请选择至少一个传感器以显示趋势。")

        left, right = st.columns(2)
        with left:
            st.markdown("#### 传感器相关性")
            corr = minute_data[RAW_FEATURES].corr(numeric_only=True)
            st.dataframe(corr.round(2), width="stretch")
        with right:
            st.markdown("#### 最新分钟传感器读数")
            latest = minute_data.iloc[-1]
            latest_table = pd.DataFrame({"传感器": RAW_FEATURES, "最新读数": [latest[c] for c in RAW_FEATURES]})
            st.dataframe(latest_table, width="stretch", hide_index=True)

        if "class" in minute_data.columns and minute_data["class"].notna().any():
            st.markdown("#### 上传文件自带品质标签分布（仅用于数据检查）")
            label_counts = minute_data["class"].dropna().astype(int).map(CLASS_NAMES).value_counts().rename_axis("品质类别").to_frame("样本数")
            st.bar_chart(label_counts, width="stretch")
            st.caption("上传标签仅用于数据分布检查，不参与新样本诊断模型输入。")

        st.markdown("#### 分钟级数据预览")
        st.dataframe(minute_data.tail(30), width="stretch", hide_index=True)
        st.download_button(
            "下载聚合后的分钟级数据CSV",
            data=dataframe_csv_bytes(minute_data),
            file_name="foodguard_minute_data.csv",
            mime="text/csv",
            key="download_minute_data",
        )


# ============================= PAGE: DIAGNOSIS =============================
elif current_page == "品质诊断":
    render_page_heading("QUALITY DIAGNOSIS", "当前食品品质诊断", "调用已训练的分钟级四分类模型，输出最新品质类别、模型得分与传感器特征重要性。")
    if uploaded_file is None:
        st.info("请先在页面顶部上传传感器 CSV 文件。")
    elif data_error:
        st.error(f"数据读取或处理失败：{data_error}")
    else:
        diagnosis_result, diagnosis_table, diagnosis_probabilities, diagnosis_importance, diagnosis_error = compute_diagnosis(minute_data)
        if diagnosis_error:
            st.error(diagnosis_error)
            st.code("python .\\src\\train_minute_baseline.py", language="powershell")
        elif diagnosis_result is not None:
            latest_class = diagnosis_result["class"]
            latest_conf = diagnosis_result["confidence"]
            left, right = st.columns([1, 2])
            with left:
                st.metric("最新分钟预测品质", class_text(latest_class))
                st.metric("最大类别得分", f"{latest_conf:.1%}" if latest_conf is not None else "未提供")
                st.caption("模型得分反映分类器对各类别的相对输出，不代表食品安全概率。")
                if latest_conf is not None and latest_conf < 0.60:
                    st.warning("当前最大类别得分偏低，建议结合原始数据和其他检测手段复核。")
            with right:
                st.markdown("#### 最新分钟各品质类别得分")
                if diagnosis_probabilities is not None:
                    st.bar_chart(diagnosis_probabilities, width="stretch")
                else:
                    st.info("当前模型未提供 predict_proba，暂不显示类别得分图。")
            st.markdown("#### 最近20分钟诊断记录")
            st.dataframe(diagnosis_table.tail(20), width="stretch", hide_index=True)
            st.markdown("#### 历史诊断类别变化")
            history_counts = diagnosis_table["预测类别"].value_counts().reindex([class_text(c) for c in CLASS_ORDER], fill_value=0).rename_axis("预测类别").to_frame("样本数")
            st.bar_chart(history_counts, width="stretch")
            if not diagnosis_importance.empty:
                st.markdown("#### 诊断模型传感器特征重要性")
                st.bar_chart(diagnosis_importance.head(15).set_index("特征"), width="stretch")
                st.caption("特征重要性表示模型训练中的相对贡献，不代表因果关系。")

# ============================= PAGE: FORECAST =============================
elif current_page == "未来预测":
    render_page_heading("FUTURE FORECAST", "未来10 / 30 / 60分钟品质预测", "基于最近10个连续分钟的传感器历史特征，调用已训练模型预测未来品质类别。")
    if uploaded_file is None:
        st.info("请先在页面顶部上传传感器 CSV 文件。")
    elif data_error:
        st.error(f"数据读取或处理失败：{data_error}")
    else:
        forecast_results, forecast_errors = compute_forecasts(minute_data)
        for msg in forecast_errors:
            st.warning(msg)
        if forecast_results:
            forecast_cols = st.columns(3)
            for idx, item in enumerate(forecast_results):
                with forecast_cols[idx]:
                    with st.container(border=True):
                        st.metric(f"{item['horizon']}分钟后", class_text(item["class"]))
                        st.metric("最大类别得分", f"{item['confidence']:.1%}" if item["confidence"] is not None else "未提供")
                        st.write(f"使用模型：**{item['model']}**")
                        st.caption(item["selection_note"])
            st.markdown("#### 三个预测跨度汇总")
            forecast_summary = pd.DataFrame([{"预测跨度": f"{x['horizon']}分钟", "预测类别": class_text(x["class"]), "模型": x["model"], "最大类别得分": x["confidence"]} for x in forecast_results])
            st.dataframe(forecast_summary.style.format({"最大类别得分": lambda x: "未提供" if pd.isna(x) else f"{x:.1%}"}), width="stretch", hide_index=True)
            probability_rows = []
            for item in forecast_results:
                if "probabilities" in item:
                    for _, row in item["probabilities"].iterrows():
                        probability_rows.append({"预测跨度": item["horizon"], "品质类别": row["品质类别"], "模型得分": row["模型得分"]})
            if probability_rows:
                st.markdown("#### 不同预测跨度的类别得分")
                probability_df = pd.DataFrame(probability_rows)
                st.bar_chart(probability_df.pivot(index="品质类别", columns="预测跨度", values="模型得分").fillna(0), width="stretch")
        if FORECAST_METRICS_PATH.exists():
            try:
                forecast_comparison = read_csv_path(FORECAST_METRICS_PATH)
                st.markdown("#### 预测模型验证 / 测试指标")
                st.dataframe(forecast_comparison, width="stretch", hide_index=True)
                if {"Horizon", "Model", "Split", "Macro F1 (all 4)"}.issubset(forecast_comparison.columns):
                    chart_df = forecast_comparison.copy()
                    chart_df["Macro F1 (all 4)"] = pd.to_numeric(chart_df["Macro F1 (all 4)"], errors="coerce")
                    chart_df = chart_df[chart_df["Split"].astype(str).str.lower() == "validation"]
                    if not chart_df.empty:
                        st.markdown("#### 验证集四类Macro-F1对比")
                        st.line_chart(chart_df.pivot_table(index="Horizon", columns="Model", values="Macro F1 (all 4)", aggfunc="mean"), width="stretch")
                st.caption("请重点核对各类别support。若某次测试集只包含变质类，Accuracy不能代表四分类能力。")
            except Exception as exc:
                st.warning(f"读取预测模型比较结果失败：{exc}")
        else:
            st.info("尚未找到 outputs/forecast_models/forecast_model_comparison.csv。")

# ============================= PAGE: EXPLAINABILITY =============================
elif current_page == "可解释分析":
    render_page_heading("EXPLAINABLE ANALYSIS", "可解释分析与规则溯源", "粗糙集、故障树和图论作为研究性解释工具，辅助理解传感器状态与潜在根因。")
    if uploaded_file is None:
        st.info("请先在页面顶部上传传感器 CSV 文件。")
    elif data_error:
        st.error(f"数据读取或处理失败：{data_error}")
    else:
        rough_result = None
        rough_export = pd.DataFrame()
        st.info("本页把粗糙集真实标注数据分析与故障树/图论教学规则分开展示。它们是解释性研究工具，不替代主诊断模型。")
        st.markdown("""
        <div class="fg-research-nav">
          <div class="fg-dropdown">
            <div class="fg-dropdown-trigger">研究方向 <span aria-hidden="true">⌄</span></div>
            <div class="fg-dropdown-menu">
              <a href="#fg-rough-set">粗糙集 · 三域规则</a>
              <a href="#fg-fault-tree">故障树 · 规则推理</a>
              <a href="#fg-graph-trace">图论 · 根因溯源</a>
            </div>
          </div>
          <span style="color:#8A8177;font-size:.88rem">悬停展开，选择方法查看对应分析</span>
        </div>
        <div id="fg-rough-set" class="fg-anchor"></div>
        """, unsafe_allow_html=True)

        st.markdown("### 4.1 粗糙集：真实标注数据驱动")
        if not MINUTE_DATA_PATH.exists():
            st.warning(f"未找到粗糙集训练数据：{MINUTE_DATA_PATH.relative_to(ROOT)}。请先确认 minute_data.csv 已放在 data/processed/ 下。")
        else:
            try:
                rough_source = read_csv_path(MINUTE_DATA_PATH)
                rough_result = run_rough_set_analysis(rough_source, minute_data)
                rm1, rm2, rm3, rm4 = st.columns(4)
                rm1.metric("训练样本", f"{len(rough_result['train']):,}")
                rm2.metric("测试样本", f"{len(rough_result['test']):,}")
                rm3.metric("规则组合", f"{len(rough_result['rule_table']):,}")
                rm4.metric("最小约简属性数", f"{len(rough_result['selected_attrs'])}")

                st.markdown("#### 当前样本判定")
                region = rough_result["current_region"]
                if region == "正域":
                    st.warning("当前传感器组合落入正域：训练规则支持‘变质’目标概念。请结合主模型和其他检测结果复核。")
                elif region == "负域":
                    st.success("当前传感器组合落入负域：训练规则支持‘非变质’目标概念；不等同于‘优’或食品安全放行。")
                else:
                    st.warning("当前传感器组合落入边界域/未知组合：现有规则证据不足，系统拒绝给出确定结论。")
                st.write("当前离散状态：", rough_result["current_states"])
                st.write("采用属性约简：", rough_result["reduct_text"])

                st.markdown("#### 训练集离散化阈值")
                threshold_rows = []
                for attr, bounds in rough_result["thresholds"].items():
                    threshold_rows.append({"传感器": attr, "低/中分界值": bounds[0], "中/高分界值": bounds[1]})
                st.dataframe(pd.DataFrame(threshold_rows), width="stretch", hide_index=True)
                st.caption("阈值由训练集三分位数计算，仅用于当前数据集的离散化，不是食品安全标准或通用传感器阈值。")

                st.markdown("#### 属性约简")
                reduct_rows = [{"约简编号": i + 1, "属性组合": ", ".join(x.replace("_state", "") for x in reduct)} for i, reduct in enumerate(rough_result["reducts"])]
                st.dataframe(pd.DataFrame(reduct_rows), width="stretch", hide_index=True)

                st.markdown("#### 三域规则表")
                st.dataframe(rough_result["rule_table"], width="stretch", hide_index=True)
                region_counts = rough_result["train"]["分域结果"].value_counts().reindex(["正域", "负域", "边界域"], fill_value=0).to_frame("样本数")
                st.bar_chart(region_counts, width="stretch")

                st.markdown("#### 分层留出集初步验证")
                metrics = rough_result["metrics"]
                v1, v2, v3, v4 = st.columns(4)
                v1.metric("确定判定覆盖率", f"{metrics['coverage']:.1%}")
                v2.metric("确定判定准确率", f"{metrics['accuracy']:.1%}" if metrics["accuracy"] is not None else "无确定样本")
                v3.metric("Precision", f"{metrics['precision']:.3f}" if metrics["precision"] is not None else "—")
                v4.metric("Recall / F1", f"{metrics['recall']:.3f} / {metrics['f1']:.3f}" if metrics["recall"] is not None else "—")
                st.write("测试集四分类分布：")
                st.dataframe(rough_result["test_class_distribution"].rename_axis("class").to_frame("样本数"), width="stretch")
                if metrics["confusion_matrix"] is not None:
                    cm = pd.DataFrame(
                        metrics["confusion_matrix"],
                        index=["真实非变质", "真实变质"],
                        columns=["预测非变质", "预测变质"],
                    )
                    st.write("确定判定样本的二分类混淆矩阵：")
                    st.dataframe(cm, width="stretch")
                st.warning("这是随机分层留出集的初步结果。分钟级相邻记录存在时间相关性，可能产生信息泄漏；不能将其当作独立批次或未来时间段的泛化性能。")

                rough_export = rough_result["rule_table"].copy()
                st.download_button(
                    "下载粗糙集规则表CSV",
                    data=dataframe_csv_bytes(rough_export),
                    file_name="foodguard_rough_set_rules.csv",
                    mime="text/csv",
                    key="download_rough_rules",
                )
            except Exception as exc:
                st.error(f"粗糙集分析失败：{exc}")
                with st.expander("查看错误详情"):
                    st.code(traceback.format_exc())

        st.divider()
        st.markdown('<div id="fg-fault-tree" class="fg-anchor"></div>', unsafe_allow_html=True)
        st.markdown("### 4.2 故障树：规则推理演示")
        try:
            from src.fault_tree import explain_fault_tree, facts_from_row, forward_chain
            st.code(explain_fault_tree(), language="text")
            if not minute_data.empty:
                current = minute_data.iloc[-1]
                # The current point is discretized against the rough-set thresholds when available.
                if rough_result is not None:
                    states = rough_result["current_states"]
                else:
                    states = {}
                    for attr, source_col in ROUGH_SENSOR_MAP.items():
                        states[f"{attr}_state"] = "高" if pd.notna(current[source_col]) and float(current[source_col]) >= 50 else "低"
                fact_row = pd.Series({
                    "MQ2_state": states.get("MQ2_state", "缺失"),
                    "MQ3_state": states.get("MQ3_state", "缺失"),
                    "MQ135_state": states.get("MQ135_state", "缺失"),
                })
                facts = facts_from_row(fact_row)
                conclusion, matched_ids, trace = forward_chain(facts)
                st.write("当前规则事实：", sorted(facts) if facts else "无")
                st.write("匹配割集：", matched_ids if matched_ids else "未匹配")
                st.write("规则推理结果：", conclusion)
                st.code("\n".join(trace), language="text")
            st.caption("故障树表达式是项目教学规则假设，不是经过食品实验验证的变质机理或监管判定标准。")
        except Exception as exc:
            st.warning(f"故障树模块暂不可用：{exc}")

        st.divider()
        st.markdown('<div id="fg-graph-trace" class="fg-anchor"></div>', unsafe_allow_html=True)
        st.markdown("### 4.3 图论：机理关系与根因候选")
        try:
            from src.graph_trace import build_mechanism_graph, rank_root_candidates
            graph = build_mechanism_graph()
            edge_rows = []
            for source, target, attrs in graph.edges(data=True):
                edge_rows.append({"起点": source, "关系": target, "机理说明": attrs.get("evidence", "待核实")})
            st.dataframe(pd.DataFrame(edge_rows), width="stretch", hide_index=True)

            if not minute_data.empty:
                if rough_result is not None:
                    states = rough_result["current_states"]
                else:
                    states = {}
                    for attr, source_col in ROUGH_SENSOR_MAP.items():
                        value = pd.to_numeric(minute_data.iloc[-1][source_col], errors="coerce")
                        states[f"{attr}_state"] = "高" if pd.notna(value) and value >= 50 else "低"
                anomaly_nodes = [
                    f"{sensor}响应异常"
                    for sensor in ("MQ2", "MQ3", "MQ135")
                    if states.get(f"{sensor}_state") == "高"
                ]
                ranked = rank_root_candidates(graph, anomaly_nodes)
                if ranked:
                    root_df = pd.DataFrame([
                        {
                            "根因候选": x["root"],
                            "平均路径长度": x["avg_path_length"],
                            "中间节点平均出度": x["avg_intermediate_outdegree"],
                            "覆盖异常节点数": x["coverage"],
                        }
                        for x in ranked[:10]
                    ])
                    st.dataframe(root_df, width="stretch", hide_index=True)
                else:
                    st.info("当前样本没有可用于图论排序的异常传感器节点。")

            dot_lines = ["digraph FoodGuard {", 'rankdir="LR";', 'node [shape=box, style="rounded,filled", fillcolor="#EAF2F8", color="#6C8EBF"];']
            for source, target, attrs in graph.edges(data=True):
                label = str(attrs.get("evidence", "")).replace('"', "'")
                dot_lines.append(f'"{source}" -> "{target}" [label="{label}"];')
            dot_lines.append("}")
            with st.expander("查看传感器机理关系图", expanded=False):
                st.graphviz_chart("\n".join(dot_lines))
            st.caption("图中的机理关系为研究假设，需结合权威文献和实验进一步验证；根因候选排序不等同于真实因果诊断。")
        except Exception as exc:
            st.warning(f"图论模块暂不可用：{exc}")


# ============================= PAGE: MODEL EVALUATION =============================
elif current_page == "模型评估":
    render_page_heading("MODEL EVALUATION", "模型评价与实验记录", "查看诊断模型与未来预测模型的评价指标、分类结果和实验对比。")
    st.caption("展示训练脚本保存的实验指标。请同时检查类别support、数据划分方式和时间泄漏风险。")

    baseline_report_path = BASELINE_OUTPUT_DIR / "evaluation.txt"
    baseline_report = load_optional_text(baseline_report_path)
    if baseline_report:
        st.markdown("#### 当前品质诊断模型评价报告")
        st.code(baseline_report, language="text")
    else:
        st.info(f"未找到诊断评价报告：{baseline_report_path.relative_to(ROOT)}")

    baseline_predictions_path = BASELINE_OUTPUT_DIR / "test_predictions.csv"
    if not baseline_predictions_path.exists():
        baseline_predictions_path = BASELINE_OUTPUT_DIR / "predictions.csv"
    if baseline_predictions_path.exists():
        try:
            pred_df = read_csv_path(baseline_predictions_path)
            true_col = next((c for c in ["class", "target_class", "true_class", "actual_class"] if c in pred_df.columns), None)
            pred_col = next((c for c in ["predicted_class", "prediction", "y_pred"] if c in pred_df.columns), None)
            if true_col and pred_col:
                from sklearn.metrics import confusion_matrix, classification_report
                y_true = pd.to_numeric(pred_df[true_col], errors="coerce")
                y_pred = pd.to_numeric(pred_df[pred_col], errors="coerce")
                valid = y_true.notna() & y_pred.notna()
                if valid.any():
                    cm = confusion_matrix(y_true[valid], y_pred[valid], labels=CLASS_ORDER)
                    st.markdown("#### 诊断模型混淆矩阵")
                    st.dataframe(
                        pd.DataFrame(cm, index=[class_text(x) for x in CLASS_ORDER], columns=[class_text(x) for x in CLASS_ORDER]),
                        width="stretch",
                    )
                    st.code(classification_report(
                        y_true[valid], y_pred[valid], labels=CLASS_ORDER,
                        target_names=[class_text(x) for x in CLASS_ORDER], zero_division=0
                    ), language="text")
            else:
                st.caption("预测结果文件未包含可识别的真实标签列和预测标签列，暂不计算混淆矩阵。")
        except Exception as exc:
            st.warning(f"读取诊断预测结果失败：{exc}")

    st.divider()
    st.markdown("#### 未来预测模型比较")
    if FORECAST_METRICS_PATH.exists():
        try:
            metrics_df = read_csv_path(FORECAST_METRICS_PATH)
            st.dataframe(metrics_df, width="stretch", hide_index=True)
            numeric_metric = next((c for c in ["Macro F1 (all 4)", "Balanced Accuracy", "Accuracy"] if c in metrics_df.columns), None)
            if numeric_metric and {"Horizon", "Model", "Split"}.issubset(metrics_df.columns):
                chart_data = metrics_df.copy()
                chart_data[numeric_metric] = pd.to_numeric(chart_data[numeric_metric], errors="coerce")
                split_choice = st.selectbox(
                    "查看数据划分",
                    sorted(chart_data["Split"].dropna().astype(str).unique().tolist()),
                    index=0,
                    key="evaluation_split_choice",
                )
                selected = chart_data[chart_data["Split"].astype(str) == split_choice]
                pivot = selected.pivot_table(index="Horizon", columns="Model", values=numeric_metric, aggfunc="mean")
                st.markdown(f"#### {split_choice}：{numeric_metric}对比")
                if not pivot.empty:
                    st.line_chart(pivot, width="stretch")
            st.caption("如果某个测试划分的四分类support只包含class 4，则该划分的Accuracy/Observed Macro-F1不能说明四分类泛化能力。")
        except Exception as exc:
            st.warning(f"读取预测模型比较文件失败：{exc}")
    else:
        st.info("未找到预测模型比较文件。")

    forecast_report = load_optional_text(FORECAST_OUTPUT_DIR / "forecast_model_report.txt")
    if forecast_report:
        with st.expander("查看未来预测模型详细报告"):
            st.code(forecast_report, language="text")


# ============================= PAGE: RESULTS =============================
elif current_page == "结果中心":
    render_page_heading("RESULTS CENTER", "结果中心与报告导出", "汇总本次上传数据的品质诊断和未来预测结果，并导出CSV与完整文本报告。")
    if uploaded_file is None:
        st.info("请先在页面顶部上传传感器 CSV 文件。")
    elif data_error:
        st.error(f"数据读取或处理失败：{data_error}")
    else:
        diagnosis_result, diagnosis_table, diagnosis_probabilities, diagnosis_importance, diagnosis_error = compute_diagnosis(minute_data)
        forecast_results, forecast_errors = compute_forecasts(minute_data)
        rough_result = None
        rough_export = pd.DataFrame()
        if MINUTE_DATA_PATH.exists():
            try:
                rough_result = run_rough_set_analysis(read_csv_path(MINUTE_DATA_PATH), minute_data)
                rough_export = rough_result["rule_table"].copy()
            except Exception:
                pass
        export_rows = []
        if diagnosis_result is not None:
            export_rows.append({
                "任务": "当前品质诊断",
                "预测时间跨度": "当前",
                "预测类别": class_text(diagnosis_result["class"]),
                "模型": diagnosis_result["model"],
                "最大类别得分": pd.to_numeric(diagnosis_result["confidence"], errors="coerce"),
            })
        for item in forecast_results:
            export_rows.append({
                "任务": "未来品质预测",
                "预测时间跨度": f"{item['horizon']}分钟",
                "预测类别": class_text(item["class"]),
                "模型": item["model"],
                "最大类别得分": item["confidence"],
            })

        if export_rows:
            result_df = pd.DataFrame(export_rows)
            st.markdown("#### 当前运行结果")
            st.dataframe(
                result_df.style.format({"最大类别得分": lambda x: "未提供" if pd.isna(x) else f"{x:.4f}"}),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "下载诊断与预测结果CSV",
                data=dataframe_csv_bytes(result_df),
                file_name="foodguard_prediction_results.csv",
                mime="text/csv",
                key="download_prediction_results",
            )
        else:
            st.info("当前没有可导出的模型结果。请确认模型文件存在且上传数据满足要求。")

        report_text = build_text_report(
            uploaded_file.name,
            minute_data,
            diagnosis_result,
            [
                {**x, "confidence": f"{x['confidence']:.4f}" if x["confidence"] is not None else "未提供"}
                for x in forecast_results
            ],
            notes,
            rough_result,
        )
        st.download_button(
            "下载完整诊断与预测报告TXT",
            data=report_text.encode("utf-8-sig"),
            file_name="foodguard_full_report.txt",
            mime="text/plain",
            key="download_full_report",
        )

        if not diagnosis_table.empty:
            st.markdown("#### 全部分钟诊断结果")
            st.download_button(
                "下载分钟级诊断结果CSV",
                data=dataframe_csv_bytes(diagnosis_table),
                file_name="foodguard_minute_diagnosis.csv",
                mime="text/csv",
                key="download_minute_diagnosis",
            )
        if not rough_export.empty:
            st.download_button(
                "下载粗糙集规则表CSV",
                data=dataframe_csv_bytes(rough_export),
                file_name="foodguard_rough_set_rules.csv",
                mime="text/csv",
                key="download_rough_rules_center",
            )

        st.markdown("#### 系统运行说明")
        st.write("- 当前诊断：使用已训练的分钟级四分类模型。")
        st.write("- 未来预测：使用最近10个连续分钟记录，分别预测10、30、60分钟后的品质类别。")
        st.write("- 粗糙集：使用本地带class标签的minute_data.csv建立二分类‘变质/非变质’规则，并对上传数据最新时刻进行规则匹配。")
        st.write("- 故障树和图论：作为研究性解释原型展示，不参与主模型的预测结果。")


st.divider()
st.caption(
    "FoodGuard 研究原型｜模型输出仅用于课程/项目研究与演示，不替代实验室检测、食品安全检验或监管认证。"
    "请勿单独依据模型输出决定食品放行或食用。"
)
