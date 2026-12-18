import networkx as nx

def build_mechanism_graph() -> nx.DiGraph:
    """
    最小案例用的教学骨架图。
    注意：边上的文字是待文献核实的机理假设，不可直接当作正式文献证据。
    """
    graph = nx.DiGraph()
    edges = [
        ("储存温度异常", "微生物繁殖", "储存条件可能影响微生物生长"),
        ("微生物繁殖", "蛋白质降解", "微生物活动可能促进蛋白质降解"),
        ("蛋白质降解", "挥发性含氮物质积累", "蛋白质降解可产生含氮挥发性产物"),
        ("挥发性含氮物质积累", "MQ2响应异常", "MOS通道对挥发性混合气体产生响应，需核实具体敏感性"),
        ("挥发性含氮物质积累", "MQ3响应异常", "MOS通道对挥发性混合气体产生响应，需核实具体敏感性"),
        ("脂质氧化", "挥发性有机物增加", "脂质氧化可形成挥发性氧化产物"),
        ("挥发性有机物增加", "MQ135响应异常", "MOS通道对挥发性混合气体产生响应，需核实具体敏感性"),
    ]
    for source, target, evidence in edges:
        graph.add_edge(source, target, evidence=evidence)
    return graph

def rank_root_candidates(graph: nx.DiGraph, anomaly_nodes: list[str]) -> list[dict]:
    """
    按老师给出的排序思想实现：
    1. 平均最短路径长度短者优先；
    2. 路径中间节点平均出度低者优先；
    3. 覆盖异常节点数多者优先。
    采用字典序排序：(平均路径长度升序, 中间节点平均出度升序, 覆盖数降序)。
    """
    candidates = []
    for candidate in graph.nodes:
        if candidate in anomaly_nodes:
            continue
        paths = []
        covered = []
        intermediate_outdegrees = []
        for anomaly in anomaly_nodes:
            if anomaly not in graph:
                continue
            try:
                path = nx.shortest_path(graph, candidate, anomaly)
            except nx.NetworkXNoPath:
                continue
            paths.append(path)
            covered.append(anomaly)
            for node in path[1:-1]:
                intermediate_outdegrees.append(graph.out_degree(node))

        if not covered:
            continue

        path_lengths = [len(path) - 1 for path in paths]
        avg_length = sum(path_lengths) / len(path_lengths)
        avg_intermediate_outdegree = (
            sum(intermediate_outdegrees) / len(intermediate_outdegrees)
            if intermediate_outdegrees else 0.0
        )
        candidates.append({
            "root": candidate,
            "avg_path_length": avg_length,
            "avg_intermediate_outdegree": avg_intermediate_outdegree,
            "coverage": len(covered),
            "paths": paths,
        })

    candidates.sort(
        key=lambda item: (
            item["avg_path_length"],
            item["avg_intermediate_outdegree"],
            -item["coverage"],
            item["root"],
        )
    )
    return candidates
