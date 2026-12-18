from pathlib import Path
from datetime import datetime
import pandas as pd

from .rough_set import discretize, three_way_approximation, find_three_way_reducts, add_region_labels
from .fault_tree import facts_from_row, forward_chain, explain_fault_tree
from .graph_trace import build_mechanism_graph, rank_root_candidates

OUTPUT_FIELDS = [
    "样本ID",
    "分域结果",
    "约简属性集",
    "判定结论",
    "满足的割集编号",
    "根因排序列表",
    "是否规则库外",
]

def run_demo(input_csv: str, output_dir: str = "outputs") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(input_csv)
    required = {"sample_id", "MQ2", "MQ3", "MQ135", "quality"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"CSV缺少必要字段：{sorted(missing)}")

    data = discretize(raw)
    regions = three_way_approximation(data)
    reducts = find_three_way_reducts(data)
    data = add_region_labels(data, regions)
    reduct_text = "；".join(",".join(a.replace("_state", "") for a in r) for r in reducts)

    graph = build_mechanism_graph()
    results = []
    trace_lines = []

    for _, row in data.iterrows():
        sample_id = str(row["sample_id"])
        region = row["分域结果"]
        facts = facts_from_row(row)
        matched_ids = []
        roots_text = "NA"
        rule_outside = "否"

        trace_lines.append(f"===== {sample_id} =====")
        trace_lines.append(f"离散化：MQ2={row['MQ2_state']}，MQ3={row['MQ3_state']}，MQ135={row['MQ135_state']}")
        trace_lines.append(f"分域：{region}")

        if region == "边界域":
            conclusion = "拒绝判定"
            rule_outside = "否"
            trace_lines.append("边界域：同一条件等价类包含不同品质标签，证据不足，拒绝判定。")
            trace_lines.append("按系统设计，边界域样本不进入变质故障树推理和根因溯源。")
        elif region == "负域":
            conclusion = "优"
            trace_lines.append("负域：当前二分类最小案例中，可明确排除“变质”目标概念，因此判为“优”。")
        else:
            conclusion, matched_ids, reasoning = forward_chain(facts)
            trace_lines.extend(reasoning)
            if conclusion == "拒绝判定":
                rule_outside = "是"
                trace_lines.append("正域样本未匹配规则库，标记为规则库外并拒绝判定。")
            else:
                anomaly_nodes = []
                for sensor in ("MQ2", "MQ3", "MQ135"):
                    if row[f"{sensor}_state"] == "高":
                        anomaly_nodes.append(f"{sensor}响应异常")
                ranked = rank_root_candidates(graph, anomaly_nodes)
                roots_text = "；".join(
                    f"{x['root']}(路径均长={x['avg_path_length']:.1f},中间出度均值={x['avg_intermediate_outdegree']:.2f},覆盖={x['coverage']})"
                    for x in ranked[:3]
                ) or "NA"
                trace_lines.append("异常节点：" + ("、".join(anomaly_nodes) if anomaly_nodes else "无"))
                trace_lines.append("根因候选排序：" + roots_text)

        results.append({
            "样本ID": sample_id,
            "分域结果": region,
            "约简属性集": reduct_text,
            "判定结论": conclusion,
            "满足的割集编号": "；".join(matched_ids) if matched_ids else "NA",
            "根因排序列表": roots_text,
            "是否规则库外": rule_outside,
        })
        trace_lines.append("")

    result_df = pd.DataFrame(results, columns=OUTPUT_FIELDS)
    result_df.to_csv(out / "diagnosis_output.csv", index=False, encoding="utf-8-sig")

    (out / "fault_tree.txt").write_text(explain_fault_tree(), encoding="utf-8")
    (out / "reasoning_trace.txt").write_text("\n".join(trace_lines), encoding="utf-8")

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    log = [
        f"运行时间：{timestamp}",
        "数据来源：课程设计第一周教学模拟数据（非真实电子鼻测量数据）",
        "随机种子：无随机过程，结果由固定样本和规则确定",
        f"样本数量：{len(data)}",
        f"正域样本：{len(regions['POS'])}",
        f"负域样本：{len(regions['NEG'])}",
        f"边界域样本：{len(regions['BND'])}",
        f"三域保持型约简：{reduct_text}",
        "离散化阈值：各传感器读数>=50为高，否则为低（仅用于模拟案例）",
    ]
    (out / "run_log.txt").write_text("\n".join(log), encoding="utf-8")

    print("\n=== 离散化决策表 ===")
    print(data[["sample_id", "MQ2_state", "MQ3_state", "MQ135_state", "quality", "分域结果"]].to_string(index=False))
    print("\n=== 三域统计 ===")
    print(f"正域：{sorted(regions['POS'])}（样本数 {len(regions['POS'])}）")
    print(f"负域：{sorted(regions['NEG'])}（样本数 {len(regions['NEG'])}）")
    print(f"边界域：{sorted(regions['BND'])}（样本数 {len(regions['BND'])}）")
    print(f"约简属性集：{reduct_text}")
    print("\n=== 七字段诊断输出 ===")
    print(result_df.to_string(index=False))
    print(f"\n结果已保存到：{out.resolve()}")
