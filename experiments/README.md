# 复现论文实验

[项目首页](../README.md) · [矩阵配置](../configs/experiments.json) · [场景定义](../configs/workloads.json) · [原始数据](../data/) · [统计结果](../results/) · [论文报告](../reports/)

## 1　准备与输入校验

按[首页](../README.md)初始化 Arena 子模块，安装 `requirements.txt`。模拟器的参考环境为 Windows x64 和 Python 3.10.10。CPU 采集需要单独的 PyTorch 环境，回放与归档分析无需安装 PyTorch。

```bash
python -m unittest tests.test_simulator experiments.cpu.test_cpu -v
python -m experiments.profiles --check
python -m experiments.workloads --check
python -m experiments.cpu.analyze --check
```

[性能数据](profiles/)核对 GPU 速率、候选计划和主机模板。[负载生成](workloads/)重建 40 个输入窗口。[CPU 实测](cpu/)说明如何采集、校准和核验数据。

## 2　先比较同一批作业

```bash
python -m experiments.run main --workload W1 --seed 53101 --policy copace --policy arena --workers 2 --verify --output runs/pair
python -m experiments.analysis.compare runs/pair
```

`runs/pair/runs.csv` 按窗口记录各策略指标，`comparisons.csv` 从本次运行的逐作业时钟计算配对降幅。输出目录必须为新目录。只有同时提供完整的八个配对窗口时才计算 95% 区间。对照的排队时间为零时不计算相对降幅。

## 3　批量运行

```bash
python -m experiments.run main --workers 2 --verify --output runs/main
python -m experiments.run ablation --workers 2 --verify --output runs/ablation
python -m experiments.run confirmation --workers 2 --verify --output runs/confirmation
python -m experiments.run calibration --workers 2 --verify --output runs/calibration
python -m experiments.analysis.compare runs/main
```

可加 `--dry-run` 仅列出任务，或重复指定 `--policy`、`--seed`、`--workload` 来筛选。每个窗口和策略在独立进程中运行，固定哈希种子及数值库线程数。若任一回放失败，批处理保留其余结果和失败日志并返回非零状态。

| 实验 | 负载 | 窗口种子 | 策略数 | 回放次数 |
| --- | --- | --- | ---: | ---: |
| `main` 主实验 | W1–W5 | 合成 53101–53108，Philly 58001–58008 | 7 | 280 |
| `ablation` 消融 | W1–W3 | 53101–53108 | 7 | 168 |
| `confirmation` 独立窗口 | W1、W2 | 62401–62408 | 8 | 128 |
| `calibration` 实测响应 | W1、W2 | 53101–53108 | 3 | 48 |

四条命令共执行 624 次，其中主实验与消融共用的 24 个完整策略窗口会分别重跑。原归档去重后为 600 次。实测响应实验在执行阶段使用 [CPU 竞争实测曲线](../results/calibration/response.json)，预测仍使用原模型。

### 策略名称

| 命令行 | 归档标记 | 改动范围 |
| --- | --- | --- |
| `copace` | Joint | 完整策略 |
| `arena` | S0 | 保留 Arena 的 GPU 决策，采用共同执行层与多级队列，同级按到达顺序 |
| `fixed` | Fixed | 固定 GPU 估计最快的并行计划 |
| `no-cpu` | GQHA | 关闭主动 CPU 分配 |
| `no-host` | GQCA | GPU 放置预测不考虑主机供给，执行仍受限 |
| `no-short` | GHCA | 取消同级短作业优先 |
| `no-gpu` | QCA | 回到 Arena 的 GPU 决策，连同主机放置预估一起关闭 |
| `gpu-short` | GQ | 只保留 GPU 决策与同级短作业优先 |

五种异构适配策略使用 `SRTF-Tune`、`Sia-MIP`、`Gavel-TP`、`AFS-L` 和 `AFS-Host`。实现范围见[对比基线](../copace/baselines/)。主实验和消融以 [configs](../configs/) 中的策略组合为准。

## 4　统计核验与绘图

```bash
python -m experiments.analysis.verify
python -m experiments.analysis.plot --output runs/figures
```

第一条命令直接读取 [results](../results/) 的作业和 CPU 时钟，复算 69 组对照、132 行分模型指标及 20 行预算差。第二条命令从归档表重绘五组图片。字体与单图命令见[图件说明](../figures/)。补充敏感性实验保留[汇总表](../results/sensitivity/)和[口径说明](../reports/sensitivity.md)，其历史运行环境与专用启动脚本见[原始存档](https://github.com/liuyang12-bb/ArenaCpu/tree/af14874793a9646b63e42b8a0b3db0522bcea085/tools)，不纳入四组主矩阵。

## 5　自定义输入与额外核查

```bash
python simulator.py --input examples/tiny --policy copace
python simulator.py --input examples/tiny --policy arena
python simulator.py --workload W1 --seed 53101 --direct
```

`--input` 使用[四文件窗口格式](../data/README.md)。`--direct` 限制 GPU **布局**必须有官方直接记录，AP 间的比值仍取自 Arena 估计。自定义输入和直接命中实验均不能用 `--verify` 与主实验的 B 组时钟比较。
