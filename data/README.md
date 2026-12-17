# 输入数据与来源

[运行说明](../experiments/) · [实验结果](../results/) · [CPU 实测](../experiments/cpu/) · [数据表核查](../experiments/profiles/)

| 数据 | 来源及用途 |
| --- | --- |
| [cluster.json](cluster.json) | 模拟节点数量。每节点卡数沿用 Arena 硬件定义，可在 [topology](../copace/__init__.py) 核对。 |
| [profiles/gpu.json](profiles/gpu.json) | `模型键 → 布局键 → [样本/秒, 是否直接命中]`。基于 [Arena](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a) 中的 `optimal` 表和原查询逻辑，771 个布局中 313 个直接命中。原数据库随子模块提供。 |
| [profiles/plans.csv](profiles/plans.csv) | Arena 的 1,534 条并行计划估计。完整度数集合等筛选后使用 137 条，涉及 35 个布局，其中 27 个有多种计划可选。 |
| [profiles/host.json](profiles/host.json) | [Synergy](https://github.com/msr-fiddle/synergy/tree/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c) 归一化 CPU 和缓存响应模板。保留原模型、文件、摘要。向模拟作业分配模板属于实验假设。 |
| [cpu](cpu/) | 本地 CPU 标定、图像清单、文本和双进程训练路径的观测。完整外部训练数据不随仓库分发。竞争实测位于 [results/contention](../results/contention/)。 |
| [philly](philly/) | 八个窗口的匿名作业事件。按 Microsoft Research [CC BY 4.0 来源声明](philly/ATTRIBUTION.md)使用。 |
| [workloads](workloads/) | 合成、Philly 回放与独立复验的冻结输入，由[负载构造程序](../experiments/workloads/)生成。 |

## 一个模拟窗口需要哪些文件

复制 [examples/tiny](../examples/tiny/) 到新目录即可编辑。示例沿用 W3 种子 53101 的前 12 条原始请求、标签和优先级。切片后未重标定负载强度，示例结果不能作为论文数据。

| 文件 | 约定 |
| --- | --- |
| `simulate_trace_philly.csv` | 采用原有八列顺序，首条提交时间 300 秒，按时间非降序排列。ID 必须唯一。请求模型、批量、GPU 型号与紧凑布局需有直接记录。原始迭代数除以 5 后向下取整得到模拟迭代数。 |
| `labels.json` | 原始作业 ID 到 `low_sensitivity`、`cpu_sensitive` 或 `cpu_cache_sensitive` 的映射。 |
| `priorities.json` | 行号从 1 开始，补零至作业总数的位数，前缀为 `job_`。例如 12 条作业的首个键为 `job_01`。取值 1 至 3，1 优先级最高。 |
| `window.json` | `jobs` 是行数，`rounds` 是到达轮数。若最后提交时刻为 $t$，则轮数为 $\max(1,\lceil(t-300)/300\rceil)$。自定义输入需填 `beta`，表示每卡满载时可分给加载器的等效 CPU 核数。论文矩阵从[场景定义](../configs/workloads.json)读取该值。 |

在项目根目录运行 `python simulator.py --input examples/tiny --policy copace`。支持额外指定 `--output` 为尚不存在的结果目录。

## 解释性能键

模型键 `wide_resnet_500M_256` 表示 Wide-ResNet 500M、全局批量 256。布局键 `2_a10_2_n_2_d` 表示两台 A10 节点，每台两卡，共四卡。AP 顺序为 `(PP, DP, MP)`。数据库中只给出布局最优速度时，不能据此断言每个替代计划都做过实测。
