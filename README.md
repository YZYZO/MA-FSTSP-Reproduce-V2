# MA-FSTSP 道路网络卡车—无人机协同配送

本项目是论文 **Optimization of Multi-Agent Flying Sidekick Traveling Salesman Problem over Road Networks** 的本地工程化版本。

- 作者：[Ruixiao Yang](https://scholar.google.com/citations?user=c0W8nfwAAAAJ)、[Chuchu Fan](https://aeroastro.mit.edu/people/chuchu-fan/)
- AAAI 2026 论文：[论文页面](https://ojs.aaai.org/index.php/AAAI/article/view/40971)
- arXiv 预印本：[arXiv:2408.11187](https://arxiv.org/abs/2408.11187)
- 原始代码仓库：[Brelliothe/MA-FSTSP](https://github.com/Brelliothe/MA-FSTSP)

当前版本以保留论文 STSP 三阶段主算法为前提，完成了本地 GraphML 数据读取、实验配置、结果持久化和可视化等工程化改造。`src/fstsp.py` 的算法主体与原仓库一致。

## 1. 算法简介

MA-FSTSP 研究多组卡车—无人机协同配送问题。每组包含一辆卡车和若干架无人机：

- 卡车只能沿道路网络行驶；
- 无人机可以在道路节点起飞和回收，并直接飞往客户；
- 每个客户由卡车或无人机服务一次；
- 无人机受到飞行距离和载荷限制；
- 优化目标是降低所有卡车组的总配送时间。

论文主算法包含三个阶段：

1. 使用 Set-MST 将客户分配给不同仓库和卡车组；
2. 使用 Set-TSP MILP 确定每个卡车组的客户访问顺序；
3. 使用动态规划联合计算卡车路线和无人机派遣方案。

## 2. 本地化工作

相对于原仓库，本项目主要进行了以下工程化调整：

- 使用 `datasets/` 中的本地 GraphML 文件，不在运行时访问 OpenStreetMap；
- 自动提取道路图最大强连通分量，并稳定地将 GraphML 节点重编号为整数；
- 兼容 GraphML 的 `x/y` 和 `lon/lat` 坐标字段；
- 保留原算法使用的完整 truck/drone 全节点对距离结构；
- 使用 `config.yaml` 集中管理数据路径、算法参数、Gurobi 参数和输出开关；
- 在 `experiments.py::main()` 中直接选择需要运行的地图；
- 将指标、实例、解、日志、配置快照和元数据增量保存到 `result/`；
- 支持静态图、PDF 和 Folium 交互式道路地图；
- Matplotlib 使用无界面后端，可在 Windows 或无桌面的 Linux 服务器上运行；
- 修复原仓库 `Baseline` 构造函数引用未定义 `name` 的问题，并调整 `src` 包内导入。

本地化实验入口当前只运行论文的 STSP 主算法。LRMP、HC-VNS 和 LP 文件仍保留在 `src/` 中，但不在默认入口中执行。

## 3. 项目结构

```text
MA-FSTSP-main/
├─ config.yaml          # 数据集、算法、求解器和输出配置
├─ experiments.py       # 实验入口与结果记录
├─ problem.py           # GraphML 读取、图规范化和随机实例生成
├─ plot.py              # 实验汇总图与交互式路线图
├─ utils.py             # 距离、MST 分组等公共函数
├─ src/
│  ├─ fstsp.py          # 论文 STSP 三阶段主算法
│  ├─ baseline.py       # 算法基类
│  ├─ hc_vns.py         # HC-VNS 基线
│  ├─ lp.py             # LP/下界模型
│  └─ lrmp.py           # 列生成相关基线
├─ datasets/            # 本地道路网络 GraphML 数据
├─ files/               # 论文和项目说明文档
└─ result/              # 运行后生成的实验结果
```

## 4. 环境要求

当前项目已在以下本地环境中验证：

```text
Python 3.11.15
NetworkX 3.1
NumPy 1.25.1
Gurobi 10.0.1
```

本机 Python 路径：

```text
D:\Anaconda3\envs\MA-FSTSP\python.exe
```

Gurobi 必须具有有效许可证。可使用以下命令检查环境：

```powershell
conda activate MA-FSTSP
python --version
python -c "import gurobipy as gp; print(gp.gurobi.version())"
python -m pip check
```

如需重新创建环境，可先创建 Conda 环境，再安装 `requirements.txt`：

```powershell
conda create -n MA-FSTSP python=3.11
conda activate MA-FSTSP
python -m pip install -r requirements.txt
```

> `requirements.txt` 来自原项目依赖快照，包含 CUDA、Triton 等平台相关依赖。在 Windows 或无 GPU 环境中可能需要根据实际平台调整安装项。Gurobi 版本还需要与本机许可证兼容。

## 5. 数据集与配置

数据集配置位于 `config.yaml`：

| 配置名称 | 文件 | 默认仓库数 | 每辆卡车无人机数 |
|---|---|---:|---:|
| `small_boston` | `datasets/small_boston.graphml` | 2 | 2 |
| `manhattan_4k` | `datasets/manhatten.graphml` | 5 | 3 |
| `boston_8k` | `datasets/boston.graphml` | 10 | 3 |
| `nyc_54k` | `datasets/nyc.graphml` | 5 | 3 |

默认算法参数为：

```yaml
algorithm:
  name: stsp
  drone_distance_limit_km: 1.5
  drone_speed_ratio: 1.6
  theta: [0.5, 0.5]
```

常用配置还包括：

- `paper.seed`：随机种子；
- `solver.time_limit_seconds`：单个 Gurobi 模型时间上限；
- `solver.threads`：Gurobi 线程数，`0` 表示自动选择；
- `solver.mip_gap`：允许的 MIP gap；
- `output.*`：结果、实例、解和图表保存开关。

## 6. 启动实验

### 6.1 先选择要运行的地图

实验函数由 `experiments.py::main()` 直接调用。首次运行建议只保留小地图：

```python
config = load_config("config.yaml")
size = 20

test_small_instance(1, size, config)
# test_manhattan(1, size, config)
# test_cambridge(1, size, config)
```

其中：

- 第一个参数是随机实例数量；
- `size` 是每个实例的客户数量；
- `test_cambridge()` 是为兼容原仓库保留的函数名，本地实际读取 `boston.graphml`；
- NYC 可通过 `test_nyc()` 启动，默认不调用。

### 6.2 运行

激活环境后，在项目根目录执行：

```powershell
conda activate MA-FSTSP
python experiments.py
```

也可以直接使用当前环境的 Python：

```powershell
& "D:\Anaconda3\envs\MA-FSTSP\python.exe" experiments.py
```

### 6.3 大地图运行警告

程序会预先构造 truck 和 drone 两套完整全节点对距离字典，时间和空间复杂度均至少包含 `O(V²)` 项。

- `small_boston` 适合功能验证；
- `manhattan_4k` 需要较长的预处理时间和较大内存；
- `boston_8k` 可能占用 8 GB 以上内存；
- `nyc_54k` 按当前完整距离结构通常不具备直接运行条件。

建议一次只运行一张地图，并先从少量客户和单个实例开始。不要在未评估内存的情况下同时启用所有大地图实验。

## 7. 实验输出

每次运行会创建独立目录：

```text
result/<时间-数据集-参数>/
├─ config.resolved.yaml # 本次实际配置
├─ metadata.json        # 环境、图规模和运行状态
├─ metrics.csv          # 成本、时间和状态
├─ instances.jsonl      # 仓库与客户实例
├─ solutions.jsonl      # 卡车路线与无人机架次
├─ run.log              # 运行日志
└─ plots/
   ├─ *-summary.png
   ├─ *-summary.pdf
   └─ *-solution.html
```

文件采用增量保存，即使程序中途停止，已经完成的实例通常仍可保留。

## 8. 重新绘图

无需重新求解，可直接对已有结果目录绘图：

```powershell
python plot.py --run-dir "result/<运行目录名称>"
```

不指定 `--run-dir` 时，绘图脚本会查找 `result/` 下的实验目录。

## 9. 已知限制

### 9.1 无人机输出是架次集合

Phase 3 的动态规划正确限制同时使用的无人机数量，但原仓库会将所有无人机架次写入 `drone[0]`。因此：

- 总成本和论文算法对比不受明显影响；
- `solutions.jsonl` 不能直接视为完整的逐架无人机执行时间表；
- 异构无人机、逐机电量或仿真控制需要额外增加批次和无人机分配层。

详细说明见：[无人机调度输出说明](files/无人机调度输出说明.md)。

### 9.2 Gurobi 临时文件

Gurobi 求解或进程异常中断时，项目根目录可能出现 `Q*.tmp` 等临时文件。程序运行期间不要删除；确认没有 Python/Gurobi 求解进程后，可再判断是否清理。

### 9.3 论文复现范围

本地数据文件、最大强连通分量提取和稳定重编号会改变随机实例中的具体道路节点。因此，本项目适合验证主算法、开展扩展实验和进行统一条件下的算法比较，但现有本地数据不能直接视为论文原始实验表格的逐项复现。

## 10. 引用

如本项目或原论文对研究有帮助，请引用：

```bibtex
@inproceedings{yang2026optimization,
  title={Optimization of Multi-Agent Flying Sidekick Traveling Salesman Problem over Road Networks},
  author={Yang, Ruixiao and Fan, Chuchu},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2026}
}
```
