from pathlib import Path

import networkx as nx
import numpy as np
from tqdm import tqdm

from utils import haversine


PROJECT_ROOT = Path(__file__).resolve().parent

# 配置未显式传入时使用的本地数据集路径，主要用于兼容原有函数调用方式。
DEFAULT_DATASET_PATHS = {
    "small_boston": "datasets/small_boston.graphml",
    "manhattan_4k": "datasets/manhatten.graphml",
    "boston_8k": "datasets/boston.graphml",
    "nyc_54k": "datasets/nyc.graphml",
}


def _node_sort_key(node):
    """为 GraphML 原始节点生成稳定排序键。

    输入：GraphML 中的节点编号，通常是数字字符串。
    输出：优先按整数、无法转为整数时按字符串排序的二元组。
    """
    try:
        return 0, int(node)
    except (TypeError, ValueError):
        return 1, str(node)


def _read_position(node, attributes, graph_path):
    """从 OSM GraphML 节点属性读取经纬度。

    逻辑：优先使用 OSMnx 常见的 x/y 字段，同时兼容原代码使用的 lon/lat 字段。
    输入：节点编号、节点属性和数据文件路径。
    输出：[经度, 纬度] 两个浮点数。
    """
    longitude = attributes.get("x", attributes.get("lon"))
    latitude = attributes.get("y", attributes.get("lat"))
    if longitude is None or latitude is None:
        raise ValueError(f"地图 {graph_path} 的节点 {node} 缺少 x/y 或 lon/lat 坐标")
    return [float(longitude), float(latitude)]


def load_road_graph(dataset_name, dataset_config=None):
    """读取、规范化并返回论文算法需要的强连通有向道路图。

    逻辑：读取本地 GraphML，截取最大强连通分量，将节点稳定重编号为整数，使用原论文
    代码的“边端点 Haversine 距离”作为 weight，且保留 MultiDiGraph 结构。
    输入：配置中的数据集名称和可选的数据集配置字典。
    输出：节点含 pos/original_id、边含公里制 weight 的 MultiDiGraph。
    """
    if dataset_config is None:
        if dataset_name not in DEFAULT_DATASET_PATHS:
            raise KeyError(f"未知数据集：{dataset_name}")
        dataset_config = {"path": DEFAULT_DATASET_PATHS[dataset_name]}

    graph_path = Path(dataset_config["path"])
    if not graph_path.is_absolute():
        graph_path = PROJECT_ROOT / graph_path
    if not graph_path.is_file():
        raise FileNotFoundError(f"找不到道路图文件：{graph_path}")

    raw_graph = nx.read_graphml(graph_path)
    if not raw_graph.is_directed():
        raise ValueError(f"论文算法要求有向图，但 {graph_path.name} 是无向图")
    if raw_graph.number_of_nodes() == 0:
        raise ValueError(f"道路图 {graph_path.name} 不包含节点")

    # 论文问题定义要求道路图强连通；本地 OSM 图均包含少量不可双向到达的边缘节点。
    components = list(nx.strongly_connected_components(raw_graph))
    largest_component = max(components, key=len)
    component_graph = raw_graph.subgraph(largest_component)
    ordered_nodes = sorted(component_graph.nodes, key=_node_sort_key)
    node_mapping = {original_id: index for index, original_id in enumerate(ordered_nodes)}

    graph = nx.MultiDiGraph()
    for original_id in ordered_nodes:
        position = _read_position(original_id, component_graph.nodes[original_id], graph_path)
        graph.add_node(node_mapping[original_id], pos=position, original_id=str(original_id))

    if component_graph.is_multigraph():
        edges = component_graph.edges(keys=True, data=True)
        for start, end, _, attributes in edges:
            new_start = node_mapping[start]
            new_end = node_mapping[end]
            start_position = graph.nodes[new_start]["pos"]
            end_position = graph.nodes[new_end]["pos"]
            graph.add_edge(
                new_start,
                new_end,
                weight=haversine(start_position, end_position),
                original_osmid=str(attributes.get("osmid", "")),
            )
    else:
        for start, end, attributes in component_graph.edges(data=True):
            new_start = node_mapping[start]
            new_end = node_mapping[end]
            start_position = graph.nodes[new_start]["pos"]
            end_position = graph.nodes[new_end]["pos"]
            graph.add_edge(
                new_start,
                new_end,
                weight=haversine(start_position, end_position),
                original_osmid=str(attributes.get("osmid", "")),
            )

    if not nx.is_strongly_connected(graph):
        raise ValueError(f"数据集 {dataset_name} 规范化后仍不是强连通图")

    graph.graph.update(
        {
            "dataset_name": dataset_name,
            "source_path": str(graph_path),
            "raw_nodes": raw_graph.number_of_nodes(),
            "raw_edges": raw_graph.number_of_edges(),
            "strong_components": len(components),
            "removed_nodes": raw_graph.number_of_nodes() - graph.number_of_nodes(),
            "distance_unit": "km",
            "weight_mode": "endpoint_haversine",
        }
    )
    return graph


def build_full_pairwise_distance(graph, show_progress=True):
    """按原项目结构构造卡车和无人机的完整全节点对距离。

    逻辑：truck 使用所有源节点 Dijkstra 最短路，drone 使用任意两节点间 Haversine
    距离；不使用惰性计算、稀疏替代或其他算法优化。
    输入：规范化后的强连通道路图，以及是否显示进度条。
    输出：{'truck': {u: {v: 距离}}, 'drone': {u: {v: 距离}}}。
    """
    total_nodes = graph.number_of_nodes()
    truck_rows = nx.all_pairs_dijkstra_path_length(graph, weight="weight")
    if show_progress:
        truck_rows = tqdm(truck_rows, total=total_nodes, desc="卡车全节点对距离", unit="源点")
    truck_distance = {source: dict(lengths) for source, lengths in truck_rows}

    nodes = list(graph.nodes)
    drone_sources = nodes
    if show_progress:
        drone_sources = tqdm(nodes, total=total_nodes, desc="无人机全节点对距离", unit="源点")
    drone_distance = {
        source: {
            target: haversine(graph.nodes[source]["pos"], graph.nodes[target]["pos"])
            for target in nodes
        }
        for source in drone_sources
    }
    return {"truck": truck_distance, "drone": drone_distance}


def generate_random_instances(graph, num, depots, cities, seed=0):
    """在同一张图上生成论文所需的一组随机多智能体实例。

    逻辑：与原代码一致，固定 NumPy 种子，并在每个实例中无放回抽取仓库和客户。
    输入：道路图、实例数、仓库数、客户数和随机种子。
    输出：两个等长列表，分别保存每个实例的仓库节点数组和客户节点数组。
    """
    if graph.number_of_nodes() < depots + cities:
        raise ValueError(
            f"地图只有 {graph.number_of_nodes()} 个节点，无法无放回抽取 {depots} 个仓库和 {cities} 个客户"
        )
    np.random.seed(seed)
    all_depots, all_cities = [], []
    graph_nodes = list(graph.nodes)
    for _ in range(num):
        locations = np.random.choice(graph_nodes, depots + cities, replace=False)
        np.random.shuffle(locations)
        all_depots.append(locations[:depots])
        all_cities.append(locations[depots:])
    return all_depots, all_cities


def _multiagent_instance(dataset_name, num, depots, cities, dataset_config=None, graph=None, distance=None, seed=0):
    """为一个已注册数据集构造原接口格式的多智能体实例。

    输入：数据集名称、实例参数、可选配置，以及可复用的图和全节点对距离。
    输出：(graph, depots_list, cities_list, distance)，保持原项目调用结构不变。
    """
    if (graph is None) != (distance is None):
        raise ValueError("graph 和 distance 必须同时传入或同时省略")
    if graph is None:
        graph = load_road_graph(dataset_name, dataset_config)
        distance = build_full_pairwise_distance(graph)
    all_depots, all_cities = generate_random_instances(graph, num, depots, cities, seed=seed)
    return graph, all_depots, all_cities, distance


def multiagent_instance_on_manhattan(num, depots, cities, dataset_config=None, graph=None, distance=None, seed=0):
    """使用 datasets/manhatten.graphml 生成 Manhattan 4k 论文实例。"""
    return _multiagent_instance(
        "manhattan_4k", num, depots, cities, dataset_config, graph, distance, seed
    )


def multiagent_instance_on_boston(num, depots, cities, dataset_config=None, graph=None, distance=None, seed=0):
    """使用 datasets/boston.graphml 生成 Boston 8k 论文实例。"""
    return _multiagent_instance(
        "boston_8k", num, depots, cities, dataset_config, graph, distance, seed
    )


def multiagent_instance_on_small_boston(num, depots, cities, dataset_config=None, graph=None, distance=None, seed=0):
    """使用 datasets/small_boston.graphml 生成小图验证实例。"""
    return _multiagent_instance(
        "small_boston", num, depots, cities, dataset_config, graph, distance, seed
    )


def multiagent_instance_on_nyc(num, depots, cities, dataset_config=None, graph=None, distance=None, seed=0):
    """使用 datasets/nyc.graphml 生成 NYC 54k 实例。"""
    return _multiagent_instance(
        "nyc_54k", num, depots, cities, dataset_config, graph, distance, seed
    )


def manhattan():
    """兼容原调用：读取并返回 Manhattan 4k 道路图，不计算距离。"""
    return load_road_graph("manhattan_4k")


def boston():
    """读取并返回本地 Boston 8k 道路图，不进行在线下载。"""
    return load_road_graph("boston_8k")


def cambridge():
    """兼容原函数名：返回配置中的本地 Boston 8k 道路图。"""
    return boston()


def multiagent_instance_on_cambridge(
    num,
    depots,
    cities,
    dataset_config=None,
    graph=None,
    distance=None,
    seed=0,
):
    """兼容原函数名：将原 Cambridge 实验入口映射到本地 Boston 8k。

    输入输出与 multiagent_instance_on_boston 完全一致；额外参数只负责复用已经构造好的
    图和原结构全节点对距离，避免同一次实验重复预处理。
    """
    return multiagent_instance_on_boston(
        num,
        depots,
        cities,
        dataset_config=dataset_config,
        graph=graph,
        distance=distance,
        seed=seed,
    )


def random_multiagent_instance(graph, num_depots, num_destinations):
    """从给定图中无放回抽取一个多仓库、多客户实例。"""
    all_depots, all_cities = generate_random_instances(
        graph, num=1, depots=num_depots, cities=num_destinations, seed=0
    )
    return graph, all_depots[0], all_cities[0]


def small_instance(num, nodes, depots, cities):
    """兼容原小规模入口，从 Manhattan 4k 中截取一个连通测试子图。

    输入：实例数、子图节点数、仓库数和客户数。
    输出：原项目使用的 (subgraph, depots_list, cities_list, distance)。
    """
    graph = manhattan()
    if nodes > graph.number_of_nodes():
        raise ValueError(f"请求 {nodes} 个小图节点，但地图只有 {graph.number_of_nodes()} 个节点")

    start = 0
    selected = list(nx.bfs_tree(graph, source=start))[:nodes]
    subgraph = graph.subgraph(selected).copy()
    if not nx.is_strongly_connected(subgraph):
        raise ValueError("按原 BFS 方式截取的小图不是强连通图，请改用 small_boston 数据集进行验证")
    distance = build_full_pairwise_distance(subgraph, show_progress=False)
    all_depots, all_cities = generate_random_instances(subgraph, num, depots, cities, seed=0)
    return subgraph, all_depots, all_cities, distance
