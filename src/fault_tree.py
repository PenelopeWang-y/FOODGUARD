from dataclasses import dataclass

BASIC_EVENTS = {
    "E1": "MQ2高",
    "E2": "MQ3高",
    "E3": "MQ135高",
}

# 顶事件的与门输入组合；不同组合之间由或门连接。
# 顶事件 = (E1 AND E2) OR (E1 AND E3)
FAULT_TREE_TERMS = [
    frozenset({"E1", "E2"}),
    frozenset({"E1", "E3"}),
]

@dataclass(frozen=True)
class CutSetRule:
    cutset_id: str
    event_ids: frozenset[str]
    events: frozenset[str]
    conclusion: str
    description: str

def compute_minimal_cut_sets(terms: list[frozenset[str]]) -> list[frozenset[str]]:
    """对“若干与门项通过或门连接”的故障树表达式进行最小化，删除非最小超集。"""
    unique_terms = sorted(set(terms), key=lambda x: (len(x), sorted(x)))
    minimal = []
    for term in unique_terms:
        if not any(existing.issubset(term) for existing in minimal):
            minimal.append(term)
    return minimal

def _build_cut_set_rules() -> list[CutSetRule]:
    rules = []
    for index, event_ids in enumerate(compute_minimal_cut_sets(FAULT_TREE_TERMS), start=1):
        event_names = frozenset(BASIC_EVENTS[event_id] for event_id in event_ids)
        desc = " 与 ".join(sorted(event_names)) + " 同时成立"
        rules.append(CutSetRule(
            f"MCS{index}", event_ids, event_names, "变质", desc
        ))
    return rules

CUT_SETS = _build_cut_set_rules()

def facts_from_row(row) -> set[str]:
    facts = set()
    for sensor in ("MQ2", "MQ3", "MQ135"):
        if row[f"{sensor}_state"] == "高":
            facts.add(f"{sensor}高")
    return facts

def matching_cut_sets(facts: set[str]) -> list[CutSetRule]:
    """某最小割集中的基本事件全部为真，即认为该割集满足。"""
    return [rule for rule in CUT_SETS if rule.events.issubset(facts)]

def forward_chain(facts: set[str]) -> tuple[str, list[str], list[str]]:
    """返回：结论、满足的割集编号、逐步推理轨迹。"""
    trace = [f"初始事实：{', '.join(sorted(facts)) if facts else '无'}"]
    matched = matching_cut_sets(facts)
    if not matched:
        trace.append("未匹配任何最小割集，规则库暂不支持变质结论。")
        return "拒绝判定", [], trace

    ids = []
    for rule in matched:
        ids.append(rule.cutset_id)
        ids_text = " AND ".join(sorted(rule.event_ids))
        names_text = " AND ".join(sorted(rule.events))
        trace.append(
            f"匹配 {rule.cutset_id}：{ids_text}（{names_text}）"
            f" → {rule.conclusion}（{rule.description}）"
        )
    trace.append(f"推理结论：{matched[0].conclusion}")
    return matched[0].conclusion, ids, trace

def explain_fault_tree() -> str:
    lines = [
        "顶事件：食品品质变质",
        "基本事件：E1=MQ2高；E2=MQ3高；E3=MQ135高",
        "逻辑表达式：(E1 AND E2) OR (E1 AND E3)",
        "最小割集计算：对各与门项去重，并删除包含其他割集的非最小超集。",
    ]
    for rule in CUT_SETS:
        lines.append(
            f"{rule.cutset_id} = {{{', '.join(sorted(rule.event_ids))}}} "
            f"= {{{', '.join(sorted(rule.events))}}}"
        )
    lines.append("说明：每个割集中的任意一个基本事件缺失，都不能触发对应与门。")
    return "\n".join(lines)
