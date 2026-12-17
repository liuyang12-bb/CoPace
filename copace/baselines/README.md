# 对照策略

[回放入口](replay.py)用同一个事件循环执行五种策略。每次作业到达或完成时重新分配 GPU，每 300 秒按实际占用推进训练。节点内的 CPU 和缓存份额、并行计划及重配置扣时由[执行模型](../models/service.py)统一记账。各项均为适配当前异构集群的实现。

| 策略 | 决策过程 | 实现 |
| --- | --- | --- |
| SRTF-Tune | 按估计剩余执行时间排序，保留请求卡数，选择可用的最快 GPU 类型。放置后按理想需求尝试分配 CPU 与缓存，不足时依次回退自身或同节点作业的配额。 | [排序和放置](srtf.py) · [Synergy-TUNE 适配](tune.py) |
| Gavel-TP | 固定卡数，以总吞吐为目标求解整数规划。每次接纳新作业时至多改变三个在运行作业的 GPU 类型。 | [接纳与求解](gavel.py) |
| Sia-MIP | 在离散卡数和 GPU 类型中优化归一化吞吐，计入等待惩罚和预计重配置开销。采用 Arena 的效用指数 0.5。 | [整数规划](sia.py) |
| AFS-L | 先按最小可行配置的预计时长分配，再按增量效率比较同一 GPU 类型的扩卡机会。 | [分配规则](afs.py) |
| AFS-Host | 保留 AFS-L 的排序和扩卡规则，使用按主机供给计算的吞吐报价，执行时启用主动 CPU 分配和并行计划选择。 | [报价逻辑](replay.py) · [分配规则](afs.py) |

除 SRTF-Tune 自行按主机需求打包外，其余四种策略共用[物理放置](placement.py)。获得新物理槽位时收取一次重配置费用，按新卡数 $n$ 扣除 $\min(10n,40)$ 秒。只释放槽位不产生费用。

在仓库根目录可单独检查 AFS 的分配边界和 Sia-MIP 的整数解。后者会用小规模穷举交叉验证目标函数。

```bash
python -m copace.baselines.afs
python -m copace.baselines.sia
```

[主实验结果](../../results/main/summary.csv) · [五场景报告](../../reports/main.md) · [敏感性分析](../../reports/sensitivity.md)
