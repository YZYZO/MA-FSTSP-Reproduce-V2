import argparse
import csv
import html
import json
from pathlib import Path

import folium
import matplotlib as mpl

# Linux 服务器通常没有图形界面，必须在导入 pyplot 前固定为无界面后端。
mpl.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import yaml
from branca.element import Element

from problem import load_road_graph
from utils import haversine


PROJECT_ROOT = Path(__file__).resolve().parent

# 每个 depot 使用独立颜色；超过列表长度时循环使用，避免额外配色依赖。
DEPOT_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.formatter.use_mathtext"] = True


def _read_json(path):
    """读取一个 UTF-8 JSON 文件并返回解析后的对象。"""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def _read_jsonl(path):
    """读取 JSONL 文件中的全部非空记录；文件不存在时返回空列表。"""
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))
    return records


def _load_run_config(run_dir):
    """读取一次实验保存的配置快照，兼容修改前后的两种数据集层级。"""
    config_path = Path(run_dir) / "config.resolved.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"实验目录缺少配置快照：{config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"配置快照不是字典结构：{config_path}")
    return config


def _get_dataset_config(config, dataset_name):
    """从新旧配置结构中取得指定数据集参数。

    输入：配置快照和结果记录中的数据集名称。
    输出：数据集配置字典；旧结果中的 datasets.registry 会被自动识别。
    """
    datasets = config.get("datasets", {})
    if "registry" in datasets:
        registry = datasets["registry"]
    else:
        registry = datasets
    if dataset_name not in registry:
        raise KeyError(f"配置快照中找不到数据集：{dataset_name}")
    return registry[dataset_name]


def _dataset_parameter(dataset_config, name, default=None):
    """读取数据集参数，并兼容旧配置中嵌套在 paper 下的字段。"""
    if name in dataset_config:
        return dataset_config[name]
    return dataset_config.get("paper", {}).get(name, default)


def load_successful_metrics(run_dir):
    """读取一个实验目录中成功完成的 STSP 指标。

    输入：包含 metrics.csv 的实验目录。
    输出：成功指标字典列表；失败记录仍留在 CSV 中，但不进入统计图。
    """
    metrics_path = Path(run_dir) / "metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"实验目录中缺少 metrics.csv：{metrics_path}")

    rows = []
    with metrics_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row.get("status") != "success":
                continue
            rows.append(
                {
                    "dataset": row["dataset"],
                    "customer_count": int(row["customer_count"]),
                    "instance_index": int(row["instance_index"]),
                    "cost": float(row["cost"]),
                    "elapsed_seconds": float(row["elapsed_seconds"]),
                }
            )
    return rows


def plot_summary(run_dir):
    """为一次实验生成 STSP 成本和求解时间统计图。

    输入：实验结果目录。
    输出：生成的 PDF 和 PNG 路径；无成功记录时返回空列表。
    """
    run_dir = Path(run_dir)
    rows = load_successful_metrics(run_dir)
    if not rows:
        return []

    customer_counts = sorted({row["customer_count"] for row in rows})
    costs = [
        [row["cost"] for row in rows if row["customer_count"] == customer_count]
        for customer_count in customer_counts
    ]
    elapsed_times = [
        [row["elapsed_seconds"] for row in rows if row["customer_count"] == customer_count]
        for customer_count in customer_counts
    ]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].boxplot(costs, patch_artist=True, showfliers=True)
    axes[0].set_title("STSP Cost")
    axes[0].set_xlabel("Customers")
    axes[0].set_ylabel("Cost")
    axes[0].set_xticks(range(1, len(customer_counts) + 1), customer_counts)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot(elapsed_times, patch_artist=True, showfliers=True)
    axes[1].set_title("STSP Solving Time")
    axes[1].set_xlabel("Customers")
    axes[1].set_ylabel("Time (s)")
    axes[1].set_xticks(range(1, len(customer_counts) + 1), customer_counts)
    axes[1].grid(axis="y", alpha=0.3)

    for axis in axes:
        for patch in axis.artists:
            patch.set_facecolor("C0")
    figure.tight_layout()

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = plots_dir / "stsp-summary.pdf"
    png_path = plots_dir / "stsp-summary.png"
    figure.savefig(pdf_path, bbox_inches="tight")
    figure.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return [pdf_path, png_path]


def _node_position(graph, node):
    """将图节点的 [经度, 纬度] 转换为 Folium 使用的 [纬度, 经度]。"""
    position = graph.nodes[node]["pos"]
    return [float(position[1]), float(position[0])]


def _expand_truck_route(graph, key_route):
    """把 STSP 保存的卡车关键节点扩展为沿道路行驶的完整几何路线。

    逻辑：对每对相邻且不同的关键节点计算 weight 最短路，重复节点保留在关键路线
    统计中但不重复绘制。
    输入：规范化道路图和卡车关键节点列表。
    输出：完整道路节点列表与总道路距离（公里）。
    """
    if not key_route:
        return [], 0.0

    expanded = [key_route[0]]
    total_distance = 0.0
    for start, end in zip(key_route[:-1], key_route[1:]):
        if start == end:
            continue
        segment = nx.shortest_path(graph, start, end, weight="weight")
        total_distance += nx.shortest_path_length(graph, start, end, weight="weight")
        expanded.extend(segment[1:])
    return expanded, float(total_distance)


def _iter_drone_sorties(route):
    """按无人机编号遍历统一解格式中的所有 [起飞, 客户, 降落] 架次。"""
    for drone_index, sorties in enumerate(route.get("drone", [])):
        for sortie in sorties:
            if len(sortie) != 3:
                raise ValueError(f"无人机路线必须包含三个节点，实际为：{sortie}")
            yield drone_index, sortie


def _assigned_customer_groups(solution, customers):
    """根据最终 truck/drone 路线恢复每个 depot 实际服务的客户集合。"""
    customer_set = set(customers)
    groups = []
    assigned = set()
    for route in solution:
        group = []
        for node in route.get("truck", []):
            if node in customer_set and node not in group:
                group.append(node)
        for _, sortie in _iter_drone_sorties(route):
            customer = sortie[1]
            if customer in customer_set and customer not in group:
                group.append(customer)
        groups.append(group)
        assigned.update(group)
    return groups, [customer for customer in customers if customer not in assigned]


def _popup_table(title, rows):
    """生成与示例 HTML 相似的路线详情弹窗表格。"""
    body = "".join(
        "<tr>"
        f"<th style='text-align:left;padding:2px 8px 2px 0'>{html.escape(str(key))}</th>"
        f"<td style='padding:2px 0'>{html.escape(str(value))}</td>"
        "</tr>"
        for key, value in rows
    )
    return f"<b>{html.escape(title)}</b><table>{body}</table>"


def _sidebar_html(
    run_dir,
    dataset_name,
    dataset_config,
    config,
    metadata,
    metric,
    instance,
    groups,
    route_stats,
):
    """生成示例风格的右侧实验信息、图例、分组和路线统计面板。"""
    display_name = dataset_config.get("display_name", dataset_name)
    algorithm = config["algorithm"]
    depots = instance["depots"]
    customers = instance["cities"]
    drones = _dataset_parameter(dataset_config, "drones_per_truck", 0)
    graph_summary = metadata.get("graph", {})

    group_details = "".join(
        "<details class='ma-details'>"
        f"<summary>Depot {index} node {depot} ({len(group)} customers)</summary>"
        f"<div class='ma-list'>{html.escape(', '.join(map(str, group)) or 'None')}</div>"
        "</details>"
        for index, (depot, group) in enumerate(zip(depots, groups))
    )
    route_details = "".join(
        "<details class='ma-details'>"
        f"<summary>Depot {stat['depot_index']} routes</summary>"
        f"<div>Truck distance: {stat['truck_distance']:.6f} km</div>"
        f"<div>Truck key stops: {stat['truck_stops']}</div>"
        f"<div>Expanded road nodes: {stat['expanded_nodes']}</div>"
        f"<div>Drone sorties: {stat['drone_sorties']}</div>"
        f"<div>Drone total distance: {stat['drone_distance']:.6f} km</div>"
        "</details>"
        for stat in route_stats
    )

    return f"""
    <style>
      .ma-sidebar {{
        position: fixed; top: 12px; right: 12px; bottom: 12px; width: 380px;
        z-index: 9999; overflow: auto; background: rgba(255, 255, 255, 0.96);
        border: 1px solid #cbd5e1; box-shadow: 0 10px 30px rgba(15, 23, 42, 0.18);
        border-radius: 6px; padding: 12px 14px; color: #111827;
        font-family: Arial, sans-serif; font-size: 12px; line-height: 1.42;
      }}
      .ma-sidebar h2 {{ margin: 0 0 8px 0; font-size: 16px; }}
      .ma-sidebar h3 {{ margin: 12px 0 6px; font-size: 13px;
        border-bottom: 1px solid #e5e7eb; padding-bottom: 3px; }}
      .ma-kv {{ display: grid; grid-template-columns: 132px 1fr; gap: 3px 8px; }}
      .ma-key {{ color: #475569; }}
      .ma-value, .ma-list {{ overflow-wrap: anywhere; }}
      .ma-details {{ margin: 4px 0; padding: 4px 0; border-bottom: 1px solid #f1f5f9; }}
      .ma-details summary {{ cursor: pointer; font-weight: 600; }}
      .ma-list {{ margin-top: 3px; color: #334155; }}
      .ma-line {{ display: inline-block; width: 30px; height: 0; margin-right: 6px;
        vertical-align: middle; }}
      .ma-truck {{ border-top: 4px solid #1f77b4; }}
      .ma-drone {{ border-top: 3px dashed #111827; }}
      .ma-dot {{ display: inline-block; width: 10px; height: 10px; margin-right: 8px;
        border-radius: 50%; vertical-align: middle; }}
      .ma-depot {{ background: #1f77b4; }}
      .ma-customer {{ background: #fff; border: 2px solid #1f77b4; }}
      @media (max-width: 720px) {{
        .ma-sidebar {{ width: 300px; max-height: 45%; bottom: auto; }}
      }}
    </style>
    <div class="ma-sidebar">
      <h2>{html.escape(str(display_name))} Run Details</h2>
      <h3>Legend</h3>
      <div><span class="ma-line ma-truck"></span>Truck route: solid, depot color</div>
      <div><span class="ma-line ma-drone"></span>Drone sortie: dark dashed line</div>
      <div><span class="ma-dot ma-depot"></span>Depot</div>
      <div><span class="ma-dot ma-customer"></span>Customer</div>
      <h3>Inputs</h3>
      <div class="ma-kv">
        <div class="ma-key">Customers</div><div class="ma-value">{len(customers)}</div>
        <div class="ma-key">Instance</div><div class="ma-value">{instance['instance_index']}</div>
        <div class="ma-key">Depots</div><div class="ma-value">{len(depots)}</div>
        <div class="ma-key">Drones/truck</div><div class="ma-value">{drones}</div>
        <div class="ma-key">Limit</div><div class="ma-value">{algorithm['drone_distance_limit_km']}</div>
        <div class="ma-key">Speed</div><div class="ma-value">{algorithm['drone_speed_ratio']}</div>
        <div class="ma-key">Theta</div><div class="ma-value">{html.escape(str(tuple(algorithm['theta'])))}</div>
        <div class="ma-key">Depot nodes</div><div class="ma-value">{html.escape(', '.join(map(str, depots)))}</div>
        <div class="ma-key">Customer nodes</div><div class="ma-value">{html.escape(', '.join(map(str, customers)))}</div>
      </div>
      <h3>Files</h3>
      <div class="ma-kv">
        <div class="ma-key">Run directory</div><div class="ma-value">{html.escape(str(run_dir))}</div>
        <div class="ma-key">Dataset</div><div class="ma-value">{html.escape(str(dataset_config['path']))}</div>
      </div>
      <h3>Results</h3>
      <div class="ma-kv">
        <div class="ma-key">Objective</div><div class="ma-value">{metric['cost']:.6f}</div>
        <div class="ma-key">Solve time</div><div class="ma-value">{metric['elapsed_seconds']:.3f}s</div>
        <div class="ma-key">Run elapsed</div><div class="ma-value">{float(metadata.get('elapsed_seconds', 0.0)):.3f}s</div>
        <div class="ma-key">Road nodes</div><div class="ma-value">{graph_summary.get('nodes', '')}</div>
        <div class="ma-key">Road edges</div><div class="ma-value">{graph_summary.get('edges', '')}</div>
      </div>
      <h3>Customer Groups</h3>
      {group_details}
      <h3>Route Stats</h3>
      {route_details}
    </div>
    """


def plot_solution_map(run_dir, instance_index=0):
    """把一个已保存的 STSP 解绘制为示例风格的交互式 HTML 道路地图。

    逻辑：读取配置、实例和解，重新载入同一 GraphML；卡车路线沿道路最短路展开，
    无人机架次按直线虚线绘制，每个 depot 是可独立开关的图层。
    输入：实验结果目录和实例编号。
    输出：生成的 road-size-*-instance-*-solution.html 路径。
    """
    run_dir = Path(run_dir).resolve()
    config = _load_run_config(run_dir)
    metadata = _read_json(run_dir / "metadata.json")
    metrics = {
        row["instance_index"]: row for row in load_successful_metrics(run_dir)
    }
    instances = {
        int(record["instance_index"]): record
        for record in _read_jsonl(run_dir / "instances.jsonl")
    }
    solutions = {
        int(record["instance_index"]): record
        for record in _read_jsonl(run_dir / "solutions.jsonl")
    }
    if instance_index not in metrics:
        raise KeyError(f"实例 {instance_index} 没有成功指标")
    if instance_index not in instances or instance_index not in solutions:
        raise KeyError(f"实例 {instance_index} 缺少 instances.jsonl 或 solutions.jsonl 记录")

    metric = metrics[instance_index]
    instance = instances[instance_index]
    solution_record = solutions[instance_index]
    dataset_name = solution_record.get("dataset", metric["dataset"])
    dataset_config = _get_dataset_config(config, dataset_name)
    graph = load_road_graph(dataset_name, dataset_config)

    depots = [int(node) for node in instance["depots"]]
    customers = [int(node) for node in instance["cities"]]
    solution = solution_record["solution"]
    groups, unassigned_customers = _assigned_customer_groups(solution, customers)

    center_nodes = depots + customers
    center_lat = sum(_node_position(graph, node)[0] for node in center_nodes) / len(center_nodes)
    center_lon = sum(_node_position(graph, node)[1] for node in center_nodes) / len(center_nodes)
    map_object = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        tiles="CartoDB positron",
        control_scale=True,
        prefer_canvas=True,
    )

    route_stats = []
    all_bounds = [_node_position(graph, node) for node in center_nodes]
    limit = float(config["algorithm"]["drone_distance_limit_km"])
    speed = float(config["algorithm"]["drone_speed_ratio"])

    for depot_index, (depot, route) in enumerate(zip(depots, solution)):
        color = DEPOT_COLORS[depot_index % len(DEPOT_COLORS)]
        group = groups[depot_index] if depot_index < len(groups) else []
        layer = folium.FeatureGroup(
            name=f"{dataset_config.get('display_name', dataset_name)} depot {depot_index}",
            show=True,
        )

        folium.CircleMarker(
            location=_node_position(graph, depot),
            radius=7,
            color="#111827",
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=1.0,
            popup=(
                f"Depot {depot_index}<br>Node: {depot}<br>"
                f"Assigned customers: {len(group)}"
            ),
            tooltip=f"Depot {depot_index}: node {depot}",
        ).add_to(layer)

        for customer in group:
            folium.CircleMarker(
                location=_node_position(graph, customer),
                radius=5,
                color=color,
                weight=3,
                fill=True,
                fill_color="#ffffff",
                fill_opacity=1.0,
                popup=f"Customer node: {customer}<br>Assigned depot: {depot_index}",
                tooltip=f"Depot {depot_index} customer: node {customer}",
            ).add_to(layer)

        key_route = [int(node) for node in route.get("truck", [])]
        expanded_route, truck_distance = _expand_truck_route(graph, key_route)
        truck_locations = [_node_position(graph, node) for node in expanded_route]
        all_bounds.extend(truck_locations)
        if len(truck_locations) >= 2:
            truck_popup = _popup_table(
                f"Depot {depot_index} truck route",
                [
                    ("type", "truck"),
                    ("depot node", depot),
                    ("key route", ", ".join(map(str, key_route))),
                    ("expanded nodes", len(expanded_route)),
                    ("distance", f"{truck_distance:.6f} km"),
                    ("segments", max(len(key_route) - 1, 0)),
                ],
            )
            folium.PolyLine(
                truck_locations,
                color=color,
                weight=5,
                opacity=0.9,
                popup=folium.Popup(truck_popup, max_width=520),
                tooltip=(
                    f"Truck route · depot {depot_index} · "
                    f"{truck_distance:.6f} km"
                ),
            ).add_to(layer)

        drone_distance = 0.0
        drone_sorties = 0
        for drone_index, sortie in _iter_drone_sorties(route):
            launch, customer, recovery = (int(node) for node in sortie)
            launch_pos = graph.nodes[launch]["pos"]
            customer_pos = graph.nodes[customer]["pos"]
            recovery_pos = graph.nodes[recovery]["pos"]
            sortie_distance = haversine(launch_pos, customer_pos) + haversine(
                customer_pos, recovery_pos
            )
            drone_distance += sortie_distance
            drone_sorties += 1
            locations = [
                _node_position(graph, launch),
                _node_position(graph, customer),
                _node_position(graph, recovery),
            ]
            all_bounds.extend(locations)
            drone_popup = _popup_table(
                f"Depot {depot_index} drone {drone_index} sortie",
                [
                    ("type", "drone"),
                    ("depot node", depot),
                    ("nodes", f"{launch}, {customer}, {recovery}"),
                    ("launch", launch),
                    ("customer", customer),
                    ("recovery", recovery),
                    ("distance", f"{sortie_distance:.6f} km"),
                    ("flight time", f"{sortie_distance / speed:.6f}"),
                    ("limit", limit),
                    ("status", "within limit" if sortie_distance <= limit else "over limit"),
                ],
            )
            folium.PolyLine(
                locations,
                color="#111827",
                weight=3,
                opacity=0.9,
                dash_array="8 7",
                popup=folium.Popup(drone_popup, max_width=460),
                tooltip=(
                    f"Drone {drone_index} sortie · depot {depot_index} · "
                    f"customer {customer}"
                ),
            ).add_to(layer)

        route_stats.append(
            {
                "depot_index": depot_index,
                "truck_distance": truck_distance,
                "truck_stops": len(key_route),
                "expanded_nodes": len(expanded_route),
                "drone_sorties": drone_sorties,
                "drone_distance": drone_distance,
            }
        )
        layer.add_to(map_object)

    if unassigned_customers:
        layer = folium.FeatureGroup(name="Unassigned customers", show=True)
        for customer in unassigned_customers:
            folium.CircleMarker(
                location=_node_position(graph, customer),
                radius=5,
                color="#64748b",
                weight=3,
                fill=True,
                fill_color="#ffffff",
                fill_opacity=1.0,
                popup=f"Unassigned customer node: {customer}",
            ).add_to(layer)
        layer.add_to(map_object)

    folium.LayerControl(position="topleft", collapsed=False).add_to(map_object)
    if len(all_bounds) > 1:
        map_object.fit_bounds(all_bounds, padding=(20, 20))

    sidebar = _sidebar_html(
        run_dir,
        dataset_name,
        dataset_config,
        config,
        metadata,
        metric,
        instance,
        groups,
        route_stats,
    )
    map_object.get_root().html.add_child(Element(sidebar))

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    output_path = plots_dir / (
        f"road-size-{metric['customer_count']}-"
        f"instance-{instance_index:03d}-solution.html"
    )
    map_object.save(output_path)
    return output_path


def plot_run_directory(run_dir, instance_index=None):
    """为一次实验生成统计图和一个或全部成功实例的 HTML 地图。

    输入：实验目录；可选实例编号，省略时绘制全部成功实例。
    输出：所有生成文件的路径列表。
    """
    run_dir = Path(run_dir)
    rows = load_successful_metrics(run_dir)
    if not rows:
        print(f"跳过绘图，实验目录没有成功记录：{run_dir}")
        return []

    output_paths = plot_summary(run_dir)
    indices = [instance_index] if instance_index is not None else [
        row["instance_index"] for row in rows
    ]
    for index in sorted(set(indices)):
        output_paths.append(plot_solution_map(run_dir, index))

    print(f"绘图结果已保存：{run_dir / 'plots'}")
    return output_paths


def discover_run_directories(result_root):
    """查找 result 根目录下所有包含 metrics.csv 的实验目录。"""
    result_root = Path(result_root)
    if not result_root.is_absolute():
        result_root = PROJECT_ROOT / result_root
    if not result_root.exists():
        return []
    return sorted(
        {path.parent for path in result_root.rglob("metrics.csv")},
        key=lambda path: path.stat().st_mtime,
    )


def main():
    """解析绘图参数，在 Windows 或无图形界面的 Linux 上生成结果文件。"""
    parser = argparse.ArgumentParser(description="绘制 MA-FSTSP 的统计图和 HTML 道路路线")
    parser.add_argument("--run-dir", help="包含实验结果文件的单次实验目录")
    parser.add_argument(
        "--result-root",
        default="result",
        help="未指定 run-dir 时扫描的结果根目录",
    )
    parser.add_argument("--instance", type=int, help="只绘制指定实例编号的 HTML 地图")
    args = parser.parse_args()

    if args.run_dir:
        run_directories = [Path(args.run_dir)]
    else:
        run_directories = discover_run_directories(args.result_root)
    if not run_directories:
        raise FileNotFoundError("没有找到包含 metrics.csv 的实验目录")

    for run_dir in run_directories:
        plot_run_directory(run_dir, instance_index=args.instance)


if __name__ == "__main__":
    main()
