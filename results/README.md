# 实验结果与复算

写作时先看 [69 组对照](summary/effects.csv) 和 [132 行分模型结果](summary/models.csv)。表中的 `Joint` 是 CoPace 在实验中的原始标识，`S0` 指 Arena 基线，`SRTF-Tune` 指 Synergy 的异构适配。以下主体数据逐字节保留自 [ArenaCpu 论文版](https://github.com/liuyang12-bb/ArenaCpu/tree/af14874793a9646b63e42b8a0b3db0522bcea085/results)，目录按实验用途整理。

| 实验 | 汇总与明细 | 原始观测 |
| --- | --- | --- |
| 主实验 | [五种负载与六种对照](main/summary.csv) · [绝对耗时](main/arms.csv) · [逐窗比较](main/pairs.csv) · [区间](main/intervals.csv) | [89,600 行作业时钟](main/jobs.csv.gz) |
| 消融 | [21 组对照](ablation/summary.csv) · [绝对耗时](ablation/arms.csv) · [资源统计](ablation/resources.csv) · [区间](ablation/intervals.csv) | [53,760 行作业时钟](ablation/jobs.csv.gz) |
| 独立窗口 | [14 组对照](confirmation/comparisons.csv) · [绝对耗时](confirmation/arms.csv) · [预算变化](confirmation/budget_contrast.csv) | [40,960 行作业时钟](confirmation/jobs.csv.gz) |
| CPU 竞争实测 | [24 个测量点](contention/summary.csv) · [72 轮](contention/trial.csv) · [288 个进程](contention/readers.csv) | [执行顺序](contention/measure/plan.json) · [原始计时](contention/measure/trials.jsonl) |
| 实测曲线回放 | [四组对照](calibration/summary.csv) · [触发条件和三条曲线](calibration/response.json) | [15,360 行作业时钟](calibration/jobs.csv.gz) |

另附[敏感性分析汇总](sensitivity/)，不计入上述 69 组对照。CPU 竞争测量来自本地机器，所有集群作业时钟来自模拟。消融复用主实验中 24 个完整策略窗口的 7,680 行作业时钟，去重后共 600 次策略窗口执行、192,000 行作业结果。

## 如何读表

每个场景内使用相同的 8 个窗口比较两种策略，每窗 320 个作业。先合并作业，再计算平均 JCT、P95 JCT 和平均累计排队时间。P95 为升序第 2,432 个值。累计排队含首次启动等待和恢复等待。表中 `_s` 表示秒，`_drop_pct` 为 100 × (对照耗时 − 待评估策略耗时) / 对照耗时，正值表示耗时缩短。

95% 区间使用整窗配对重抽 5,000 次的百分位数，随机种子为 3301。若重抽中存在对照耗时为零的情形，区间留空，次数保留在 `_zero_control_draws`。消融的各行有不同参照组，不能将降幅相加。

## 从作业时钟复算

在仓库根目录用 Python 3.10 或更新版本运行以下命令。复算只使用标准库，直接读取压缩文件，不需要 GPU。

```bash
python -m experiments.analysis.verify
```

[校验程序](../experiments/analysis/verify.py)核对作业配对、完成时钟、四项时间指标与区间、分模型贡献和预算对照。它还检查 CPU 计时文件的摘要，从进程时钟重算吞吐，核对误差及回放曲线。此步骤不重新执行调度。绘图说明见[图表索引](../figures/)。
