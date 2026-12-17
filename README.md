# CoPace

**面向异构 GPU 集群的 CPU 供给感知与自适应并行联合调度**

[调度器源码](copace/scheduler/policy.py) · [模拟器](simulator.py) · [论文实验](experiments/) · [实验报告](reports/) · [结果表](results/) · [论文图件](figures/)

训练作业换用更快的 GPU 或并行计划时，CPU 端也要在相同时间内准备更多样本。部分流水线还会在首尾阶段各读取一次输入。CoPace 将读取开销纳入候选配置的速度预测，在同一个调度周期内决定 GPU 类型、卡数、放置位置、CPU 配额和可用的并行计划。优化目标是整批作业的**平均完成时间（JCT）**。

CoPace 沿用 [Arena · EuroSys 2026](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a) 的集群模拟器、GPU 性能查询与迁移约束。论文实验用 CPU 即可回放。归档数据中完整策略沿用原标识 `Joint`，与命令行的 `copace` 对应。

## 先跑一个例子

在已验证的 Windows x64、Python 3.10 环境中执行以下命令。Git 会按固定提交下载 Arena。若已有模拟器环境，可直接使用其中的 Python。

```powershell
git clone https://github.com/liuyang12-bb/CoPace.git
cd CoPace
git submodule update --init -- vendor/arena
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe simulator.py --input examples/tiny
```

[示例输入](examples/tiny/)取自 W3 的前 12 个作业，适合检查安装。后文的 `python` 指该虚拟环境的解释器。离线复核已存结果只需要 Python 标准库。

**仅初始化一层子模块。** Arena 上游的 `traces/elasticflow-traces` 没有登记下载地址，递归克隆会报错。CoPace 的实验使用本仓库的作业输入和 Arena 已附带的轨迹。若已遇到递归克隆报错，进入 CoPace 目录执行 `git submodule update --init -- vendor/arena` 即可。

| 要做什么 | 命令 |
| --- | --- |
| 查看策略与负载 | `python simulator.py --list` |
| 回放主实验中的 CoPace 并逐作业核对 | `python simulator.py --workload W1 --policy copace --seed 53101 --verify` |
| 在同一窗口回放 Arena 基线 | `python simulator.py --workload W1 --policy arena --seed 53101 --verify` |
| 查看消融矩阵 | `python -m experiments.run ablation --dry-run` |
| 复算已归档的统计结果 | `python -m experiments.analysis.verify` |
| 从原始表重绘论文图 | `python -m experiments.analysis.plot --output runs/figures` |

新运行写入 `runs/` 下的独立目录。`metrics.json` 给出平均 JCT、P95 JCT 和平均累计排队时间，`jobs.csv` 给出逐作业时钟，`rounds.jsonl.gz` 和 `slots.jsonl.gz` 分别保留执行速度与物理分配。`--verify` 在模拟结束后才读取参考作业时钟。[完整复现步骤](experiments/README.md)

## 代码从哪里看

```mermaid
flowchart LR
    IN["作业轨迹与性能表"] --> EVT["到达或完成事件"]
    EVT --> Q["多级队列<br/>同级短作业优先"]
    Q --> GPU["GPU 目标与候选放置"]
    GPU --> EST["试算 CPU 配额<br/>比较并行计划"]
    EST --> U["比较有效进度<br/>扣除重配成本"]
    U --> PLACE["提交可行放置<br/>确定配额与计划"]
    PLACE --> RUN["按有效速度推进<br/>更新剩余工作量"]
    RUN --> EVT
    RUN --> OUT["作业时钟与统计结果"]
    classDef input fill:#e6f1ff,stroke:#4672a4,color:#162f46
    classDef joint fill:#daf4ee,stroke:#19766e,color:#123936
    class IN,OUT input
    class GPU,EST,U,PLACE joint
```

| 层次 | 入口 | 主要职责 |
| --- | --- | --- |
| 运行入口 | [simulator.py](simulator.py) · [configs](configs/) | 选择单个窗口、策略和加载预算 |
| 调度策略 | [CoPace](copace/scheduler/policy.py) · [队列](copace/scheduler/queue.py) · [目标分配](copace/scheduler/targets.py) | 给出候选目标，决定作业顺序和放置优先级 |
| 资源决策 | [评分](copace/scheduler/scoring.py) · [成对调整](copace/scheduler/exchange.py) · [CPU 配额](copace/scheduler/quotas.py) | 比较重配后进度，约束迁移次数与节点容量 |
| 性能模型 | [加载器与 AP](copace/models/loader.py) · [主机响应](copace/models/host.py) · [执行速度](copace/models/service.py) | 预测候选方案与推进实际执行使用同一组资源规则 |
| 模拟引擎 | [Arena 适配](copace/engine/arena.py) · [作业进度](copace/engine/ledger.py) | 生成事件、执行原生放置与迁移、记录重配和完成时间 |
| 对比基线 | [五种外部基线](copace/baselines/) | SRTF-Tune、Sia-MIP、Gavel-TP、AFS-L、AFS-Host |
| 论文材料 | [输入](data/) · [实验](experiments/) · [结果](results/) · [报告](reports/) · [图片](figures/) | 从输入构造到逐作业结果、统计比较、绘图 |

详细的调用顺序、目标函数和约束见[调度器设计](copace/README.md)。

## 论文结果

42 个节点共 128 张 GPU，A100、V100、A40、A10 各 32 张。每个场景使用 8 个配对窗口，每窗 320 个作业。下表为 CoPace 相对 Arena 基线的降幅，正值表示用时缩短。P95 在同一场景的全部 2,560 个作业上计算。

| 场景 | 平均 JCT | P95 JCT | 平均累计排队 |
| --- | ---: | ---: | ---: |
| W1　90% 图像作业、四卡请求，加载预算 1/4 | 32.14% | 15.64% | 60.63% |
| W2　与 W1 相同，加载预算 1/8 | 34.15% | 21.05% | 58.24% |
| W3　60% 图像作业，混合卡数 | 26.70% | 12.14% | 47.58% |
| W4　Philly 原始到达间隔 | 20.06% | 21.13% | 31.09% |
| W5　Philly 压缩到达间隔 | 17.98% | 22.67% | 26.85% |

![主实验中 CoPace 相对三种基线的平均 JCT、P95 和排队时间变化](figures/main.png)

在新的四卡作业窗口中，两档加载预算下的平均 JCT 相对 Arena 分别下降 **30.67%** 和 **33.73%**。在两个以单卡为主的 Philly 场景中，Sia-MIP 的平均 JCT 略低于 CoPace。详见[主实验与全部基线](reports/main.md)、[机制消融](reports/ablation.md)、[独立复验](reports/confirmation.md)、[CPU 实测](reports/contention.md)及[敏感性与局限](reports/sensitivity.md)。

### 数据边界

- 集群结果来自离线模拟。GPU 布局参考速度含 Arena 直接记录与回退结果，替代并行计划按估计速度比例换算。[性能表核验](experiments/profiles/)
- CPU 数据管线在本机测量。主机响应形状借用 Synergy 模板，加载预算是实验变量。内存表示输入缓存容量，完整策略主动调整 CPU，缓存按占用份额分配。[实测代码](experiments/cpu/)
- W1–W3 使用合成作业，W4 和 W5 来自同一组 [Philly 脱敏事件](data/philly/ATTRIBUTION.md)。模型、卡型和敏感性标签经过映射。[负载生成](experiments/workloads/)
- `arena` 对应共用执行模型的 Arena 调度对照，`SRTF-Tune` 为 Synergy 思路在当前异构环境的适配。官方 Synergy 同构对照单独列入补充结果。

原始逐作业数据来自 [ArenaCpu 论文归档](https://github.com/liuyang12-bb/ArenaCpu/tree/af14874793a9646b63e42b8a0b3db0522bcea085)。本项目提供独立的运行入口，复现实验无需本地旧仓库。
