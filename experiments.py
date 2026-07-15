import copy
import csv
import gc
import json
import platform
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import gurobipy as gp
import numpy as np
import yaml
from tqdm import tqdm

from problem import (
    build_full_pairwise_distance,
    load_road_graph,
    multiagent_instance_on_cambridge,
    multiagent_instance_on_manhattan,
    multiagent_instance_on_nyc,
    multiagent_instance_on_small_boston,
)
from src.fstsp import MultiAgentFlyingSidekickTSP


PROJECT_ROOT = Path(__file__).resolve().parent


def load_config(config_path="config.yaml"):
    """读取并校验实验参数。

    逻辑：相对路径始终以项目根目录为基准；配置只保存数据路径和参数，不保存或查找
    Python 函数名。
    输入：配置文件的相对路径或绝对路径。
    输出：解析后的配置字典。
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("配置文件顶层必须是字典结构")

    _validate_config(config)
    return config


def _validate_config(config):
    """校验当前 STSP 实验必需的数据文件和参数。

    输入：完整配置字典。
    输出：无；发现缺失项时抛出带中文说明的异常。
    """
    if config.get("algorithm", {}).get("name") != "stsp":
        raise ValueError("当前实验入口只支持 algorithm.name: stsp")

    datasets = config.get("datasets", {})
    required_datasets = {"small_boston", "manhattan_4k", "boston_8k", "nyc_54k"}
    missing_datasets = required_datasets - set(datasets)
    if missing_datasets:
        raise ValueError(f"配置缺少数据集：{sorted(missing_datasets)}")

    for dataset_name, dataset_config in datasets.items():
        for field in ("path", "depots", "drones_per_truck"):
            if field not in dataset_config:
                raise ValueError(f"数据集 {dataset_name} 缺少字段：{field}")
        data_path = Path(dataset_config["path"])
        if not data_path.is_absolute():
            data_path = PROJECT_ROOT / data_path
        if not data_path.is_file():
            raise FileNotFoundError(f"数据集 {dataset_name} 的文件不存在：{data_path}")


def _to_jsonable(value):
    """把 NumPy 对象、Path 和嵌套容器转换为 JSON 可序列化对象。

    输入：实验产生的任意常见 Python/NumPy 数据。
    输出：只包含标准 JSON 类型的对象。
    """
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _parameter_token(value):
    """生成可同时用于 Windows 和 Linux 目录名的短参数文本。"""
    return str(value).replace(".", "p").replace(" ", "")


class ResultRecorder:
    """集中管理一次 STSP 实验的目录、日志、实例、解和指标文件。"""

    def __init__(self, config, dataset_name, dataset_config):
        """创建本次实验目录并初始化所有增量结果文件。

        输入：已写入 run 信息的配置、数据集名称和该数据集的配置。
        输出：无；实验目录通过 run_dir 属性访问。
        """
        self.config = config
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.started_at = datetime.now()
        self.started_perf = time.perf_counter()
        self.result_count = 0

        output_root = Path(config["output"]["root"])
        if not output_root.is_absolute():
            output_root = PROJECT_ROOT / output_root
        output_root.mkdir(parents=True, exist_ok=True)

        run = config["run"]
        algorithm = config["algorithm"]
        theta = "-".join(_parameter_token(item) for item in algorithm["theta"])
        directory_name = (
            f"{self.started_at:%Y%m%d-%H%M%S}-{dataset_name}-paper-stsp-"
            f"p{dataset_config['depots']}-c{run['customers']}-"
            f"k{dataset_config['drones_per_truck']}-"
            f"l{_parameter_token(algorithm['drone_distance_limit_km'])}-"
            f"s{_parameter_token(algorithm['drone_speed_ratio'])}-theta{theta}-"
            f"seed{config['paper']['seed']}"
        )
        self.run_dir = self._create_unique_directory(output_root / directory_name)
        self.plots_dir = self.run_dir / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # 这些路径构成一次实验的完整、可增量恢复的结果集合。
        self.metrics_path = self.run_dir / "metrics.csv"
        self.instances_path = self.run_dir / "instances.jsonl"
        self.solutions_path = self.run_dir / "solutions.jsonl"
        self.log_path = self.run_dir / "run.log"
        self.metadata_path = self.run_dir / "metadata.json"

        self._write_config_snapshot()
        self._initialize_metrics()
        self._write_metadata(status="running")

    @staticmethod
    def _create_unique_directory(candidate):
        """创建不覆盖历史结果的目录，同名时追加递增编号。"""
        path = candidate
        suffix = 1
        while path.exists():
            path = candidate.with_name(f"{candidate.name}-{suffix:02d}")
            suffix += 1
        path.mkdir(parents=True)
        return path

    def _write_config_snapshot(self):
        """保存本次实验实际使用的配置和明确的 run 参数。"""
        with (self.run_dir / "config.resolved.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(self.config, file, allow_unicode=True, sort_keys=False)

    def _initialize_metrics(self):
        """创建指标 CSV 并写入固定表头。"""
        fields = [
            "dataset",
            "algorithm",
            "customer_count",
            "instance_index",
            "cost",
            "elapsed_seconds",
            "status",
            "error",
        ]
        with self.metrics_path.open("w", encoding="utf-8-sig", newline="") as file:
            csv.DictWriter(file, fieldnames=fields).writeheader()

    def log(self, message):
        """将带时间的消息同时写入终端和本次实验日志。"""
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    def record_instance(self, customer_count, instance_index, depots, cities):
        """增量保存一次随机实例的仓库和客户节点。"""
        if not self.config["output"].get("save_instances", True):
            return
        payload = {
            "dataset": self.dataset_name,
            "customer_count": customer_count,
            "instance_index": instance_index,
            "depots": depots,
            "cities": cities,
        }
        self._append_jsonl(self.instances_path, payload)

    def record_result(
        self,
        customer_count,
        instance_index,
        cost,
        elapsed_seconds,
        status,
        error="",
        solution=None,
    ):
        """增量保存一次 STSP 求解的指标及可选路线解。"""
        row = {
            "dataset": self.dataset_name,
            "algorithm": "stsp",
            "customer_count": customer_count,
            "instance_index": instance_index,
            "cost": cost,
            "elapsed_seconds": elapsed_seconds,
            "status": status,
            "error": error,
        }
        with self.metrics_path.open("a", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            writer.writerow(_to_jsonable(row))
        self.result_count += 1

        if solution is not None and self.config["output"].get("save_solutions", True):
            self._append_jsonl(
                self.solutions_path,
                {
                    "dataset": self.dataset_name,
                    "customer_count": customer_count,
                    "instance_index": instance_index,
                    "cost": cost,
                    "solution": solution,
                },
            )

    @staticmethod
    def _append_jsonl(path, payload):
        """向 JSONL 文件追加一条记录并立即关闭文件，降低中断丢失风险。"""
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(_to_jsonable(payload), ensure_ascii=False) + "\n")

    def finalize(self, status, graph_summary=None, error=""):
        """写入实验最终状态、总耗时、图规模和错误摘要。"""
        self._write_metadata(status, graph_summary=graph_summary, error=error)

    def _write_metadata(self, status, graph_summary=None, error=""):
        """覆盖写入可供绘图和环境核对使用的元数据。"""
        payload = {
            "status": status,
            "dataset": self.dataset_name,
            "dataset_file": self.dataset_config["path"],
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": time.perf_counter() - self.started_perf,
            "recorded_results": self.result_count,
            "graph": graph_summary or {},
            "error": error,
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
            },
        }
        with self.metadata_path.open("w", encoding="utf-8") as file:
            json.dump(_to_jsonable(payload), file, ensure_ascii=False, indent=2)


def _configure_solver(config):
    """按配置设置 Gurobi 环境，不修改 STSP 模型或求解逻辑。"""
    solver = config["solver"]
    gp.setParam("TimeLimit", float(solver["time_limit_seconds"]))
    gp.setParam("Threads", int(solver["threads"]))
    gp.setParam("MIPGap", float(solver["mip_gap"]))
    gp.setParam("Seed", int(config["paper"]["seed"]))


def _resolved_run_config(config, dataset_name, num, size):
    """生成与本次函数实参一致、可独立复现的配置快照。"""
    resolved = copy.deepcopy(config)
    resolved["run"] = {
        "dataset": dataset_name,
        "repeats": int(num),
        "customers": int(size),
    }
    return resolved


def _graph_summary(graph):
    """提取写入 metadata.json 的道路图规模和规范化信息。"""
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "strongly_connected": True,
        "raw_nodes": graph.graph.get("raw_nodes"),
        "raw_edges": graph.graph.get("raw_edges"),
        "strong_components": graph.graph.get("strong_components"),
        "removed_nodes": graph.graph.get("removed_nodes"),
        "distance_unit": graph.graph.get("distance_unit"),
        "weight_mode": graph.graph.get("weight_mode"),
    }


def _run_stsp_experiment(config, dataset_name, num, size, instance_function):
    """在明确指定的数据集和实例函数上运行一次 STSP 实验。

    逻辑：读取本地地图，按原项目结构构造完整 truck/drone 全节点对距离，生成随机
    实例，调用原 MultiAgentFlyingSidekickTSP.solve，并增量保存结果和图表。
    输入：配置、固定数据集名称、实例数、客户数和直接传入的 problem.py 实例函数。
    输出：本次实验结果目录。
    """
    resolved = _resolved_run_config(config, dataset_name, num, size)
    dataset_config = resolved["datasets"][dataset_name]
    algorithm = resolved["algorithm"]
    recorder = ResultRecorder(resolved, dataset_name, dataset_config)
    graph = None
    distance = None
    summary = {}

    try:
        recorder.log(f"读取地图：{dataset_config['path']}")
        graph = load_road_graph(dataset_name, dataset_config)
        summary = _graph_summary(graph)
        recorder.log(
            f"最大强连通图：{graph.number_of_nodes()} 个节点，"
            f"{graph.number_of_edges()} 条边；开始构造原结构完整全节点对距离"
        )
        distance = build_full_pairwise_distance(graph, show_progress=True)
        recorder.log("完整 truck/drone 全节点对距离构造完成")

        graph, all_depots, all_cities, distance = instance_function(
            num,
            int(dataset_config["depots"]),
            size,
            dataset_config=dataset_config,
            graph=graph,
            distance=distance,
            seed=int(resolved["paper"]["seed"]),
        )
        _configure_solver(resolved)

        costs = []
        elapsed_times = []
        for instance_index in tqdm(range(num), desc=f"{dataset_name} STSP", unit="实例"):
            depots = all_depots[instance_index]
            cities = all_cities[instance_index]
            recorder.record_instance(size, instance_index, depots, cities)

            # 固定可控随机源；不改变原 STSP 的数学模型和三阶段求解过程。
            seed = int(resolved["paper"]["seed"]) + instance_index
            np.random.seed(seed)
            random.seed(seed)
            started = time.perf_counter()
            try:
                model = MultiAgentFlyingSidekickTSP(
                    graph,
                    depots,
                    cities,
                    distance,
                    int(dataset_config["drones_per_truck"]),
                    limit=float(algorithm["drone_distance_limit_km"]),
                    speed=float(algorithm["drone_speed_ratio"]),
                    theta=tuple(float(value) for value in algorithm["theta"]),
                )
                solution, cost = model.solve()
                elapsed = time.perf_counter() - started
                costs.append(float(cost))
                elapsed_times.append(elapsed)
                recorder.record_result(
                    size,
                    instance_index,
                    float(cost),
                    elapsed,
                    status="success",
                    solution=solution,
                )
                recorder.log(
                    f"实例 {instance_index + 1}/{num} 完成："
                    f"cost={float(cost):.6f}, time={elapsed:.3f}s"
                )
            except Exception as error:
                elapsed = time.perf_counter() - started
                error_text = f"{type(error).__name__}: {error}"
                recorder.record_result(
                    size,
                    instance_index,
                    "",
                    elapsed,
                    status="failed",
                    error=error_text,
                )
                recorder.log(f"实例 {instance_index + 1}/{num} 失败：{error_text}")
                if resolved["paper"].get("stop_on_error", True):
                    raise

        average_cost = float(np.mean(costs)) if costs else float("nan")
        average_time = float(np.mean(elapsed_times)) if elapsed_times else float("nan")
        recorder.log(
            f"STSP 平均 cost={average_cost:.6f}，平均求解时间={average_time:.3f}s"
        )
        recorder.finalize(status="success", graph_summary=summary)

        if resolved["output"].get("save_plots", True):
            try:
                from plot import plot_run_directory

                plot_run_directory(recorder.run_dir)
            except Exception as plot_error:
                # 绘图失败不覆盖已经成功保存的实验数据，只记录错误供单独重画。
                recorder.log(
                    f"自动绘图失败：{type(plot_error).__name__}: {plot_error}"
                )
        return recorder.run_dir
    except Exception as error:
        error_text = f"{type(error).__name__}: {error}"
        recorder.log(error_text)
        recorder.log(traceback.format_exc())
        recorder.finalize(status="failed", graph_summary=summary, error=error_text)
        raise
    finally:
        # 完成一张地图后释放原结构的巨大距离字典，再进入下一张地图。
        del distance
        del graph
        gc.collect()


def test_small_instance(num, size, config=None):
    """使用 small_boston.graphml 运行 num 个、每个含 size 个客户的 STSP 实验。"""
    config = config or load_config()
    return _run_stsp_experiment(
        config,
        "small_boston",
        num,
        size,
        multiagent_instance_on_small_boston,
    )


def test_manhattan(num, size, config=None):
    """使用 manhatten.graphml 运行 num 个、每个含 size 个客户的 STSP 实验。"""
    config = config or load_config()
    return _run_stsp_experiment(
        config,
        "manhattan_4k",
        num,
        size,
        multiagent_instance_on_manhattan,
    )


def test_cambridge(num, size, config=None):
    """兼容原函数名，使用本地 boston.graphml 运行 STSP 实验。"""
    config = config or load_config()
    return _run_stsp_experiment(
        config,
        "boston_8k",
        num,
        size,
        multiagent_instance_on_cambridge,
    )


def test_nyc(num, size, config=None):
    """使用 nyc.graphml 运行 STSP；该入口默认不在 main() 中执行。"""
    config = config or load_config()
    return _run_stsp_experiment(
        config,
        "nyc_54k",
        num,
        size,
        multiagent_instance_on_nyc,
    )


def main():
    """按原仓库风格直接调用需要运行的实验函数。

    需要选择地图时，直接注释或取消注释下面对应的 test_* 调用；config.yaml 只提供
    数据路径和固定参数，不参与实验函数查找。
    """
    config = load_config("config.yaml")
    size = 20

    test_small_instance(1, size, config)
    test_manhattan(1, size, config)
    test_cambridge(1, size, config)


if __name__ == "__main__":
    main()
