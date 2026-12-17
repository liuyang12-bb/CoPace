# 论文图表

| 图 | 位图 | 矢量图 | 数据 |
| --- | --- | --- | --- |
| 五种负载与三个代表性基线 | [PNG](main.png) | [PDF](main.pdf) | [全部六种基线](../results/main/summary.csv) |
| 七项调度决策的条件消融 | [PNG](ablation.png) | [PDF](ablation.pdf) · [SVG](ablation.svg) | [21 组对照](../results/ablation/summary.csv) |
| 独立窗口复验 | [PNG](confirmation.png) | [PDF](confirmation.pdf) | [两档预算](../results/confirmation/comparisons.csv) |
| CPU 数据读取竞争 | [PNG](contention.png) | [PDF](contention.pdf) | [实测吞吐与预测](../results/contention/summary.csv) |
| 实测 CPU 供给曲线回放 | [PNG](calibration.png) | [PDF](calibration.pdf) | [主实验和回放](../results/summary/effects.csv) |

![五种负载的平均 JCT、P95 JCT 和累计排队变化](main.png)

在仓库根目录运行以下命令。脚本使用 Matplotlib 和中文字体，支持微软雅黑、思源黑体、Noto Sans CJK SC 等。可通过环境变量 `COPACE_FONT` 指定本机已安装的字体族名称。

```bash
python -m experiments.analysis.plot
python -m experiments.analysis.plot --figure main --output build/figures
```

重绘只读取[已有结果](../results/)，不触发模拟。图中 CoPace 对应数据文件中保留的原始策略名 `Joint`。
