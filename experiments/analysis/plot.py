"""Rebuild the five paper figures from the recorded CoPace results."""

import argparse
import csv
import os
from math import ceil, floor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
NAVY, MUTED, FAINT = "#162F46", "#516780", "#DFE7EF"
TEAL, BLUE, RUST = "#06756E", "#306797", "#AC552D"
SCENES = {
    "W1": "四卡  ·  1/4",
    "W2": "四卡  ·  1/8",
    "W3": "混合卡数",
    "W4": "Philly 原时钟",
    "W5": "Philly 调整",
}
CONTROLS = {
    "S0": TEAL,
    "SRTF-Tune": BLUE,
    "Sia-MIP": NAVY,
    "Gavel-TP": NAVY,
    "AFS-L": NAVY,
    "AFS-Host": NAVY,
    "Fixed": RUST,
}
METRICS = ("mean_jct", "p95_jct", "mean_queue")
DECISIONS = {
    "C": "主动分配 CPU",
    "H": "主机供给参与 GPU 评分",
    "A": "并行计划选择",
    "Q": "同级短作业优先",
    "G+H": "GPU 决策与主机评分",
    "H+C+A": "主机评分、CPU 与并行计划",
    "G|H=0": "关闭主机评分时加入 G",
}


def configure():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    candidates = [
        os.getenv("COPACE_FONT"),
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "SimHei",
        "WenQuanYi Zen Hei",
    ]
    preferred = next((f for f in candidates if f in fonts), None)
    if not preferred:
        raise RuntimeError(
            "Install Noto Sans CJK SC or set COPACE_FONT to an installed Chinese font family."
        )
    plt.rcParams.update(
        {
            "font.family": [preferred, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "path",
            "svg.hashsalt": "copace",
        }
    )


def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def effects(panel):
    data = {}
    for row in read("summary/effects.csv"):
        if row["panel"] == panel:
            key = (row["workload"], row["contrast"] or row["control"])
            if key in data:
                raise ValueError(f"Duplicate comparison {panel}/{key}")
            data[key] = row
    return data


def text(fig, x, y, label, size=10, color=NAVY, bold=False, align="left"):
    fig.text(
        x,
        y,
        label,
        fontsize=size,
        color=color,
        ha=align,
        va="center",
        weight="bold" if bold else "normal",
    )


def clean(ax, axis):
    ax.spines[:].set_visible(False)
    ax.tick_params(labelsize=9.5, colors=MUTED, pad=6, length=0)
    ax.grid(axis=axis, color=FAINT, lw=0.75)
    ax.set_axisbelow(True)


def frame(section, title, note, info):
    fig = plt.figure(figsize=(13.1, 8), facecolor="white")
    text(fig, 0.043, 0.944, f"CoPace     /     {section}", 11, TEAL, True)
    text(fig, 0.957, 0.944, info, 10, MUTED, align="right")
    text(fig, 0.041, 0.864, title, 19, NAVY, True)
    text(fig, 0.043, 0.794, note, 10.5, MUTED)
    return fig


def footer(fig, top, bottom):
    text(fig, 0.043, 0.078, top, 9.8, MUTED)
    text(fig, 0.043, 0.036, bottom, 9.8, MUTED)


def estimate(ax, y, row, color=None):
    low, high, mean = (float(row[f"mean_jct_{key}"]) for key in ("lo", "hi", "drop_pct"))
    if color is None:
        color = TEAL if low > 0 else RUST if high < 0 else MUTED
    ax.plot([low, high], [y, y], color=color, lw=1.8, solid_capstyle="round")
    ax.scatter(mean, y, s=29, color=color, edgecolors="white", lw=0.55, zorder=4)
    return mean, color


def forest(fig, groups, heading="负载", method="对照策略"):
    """Pair a forest plot of the mean effect with the three time metrics."""
    n = sum(len(rows) for _, rows in groups) + 0.45 * (len(groups) - 1)
    data = [row for _, rows in groups for _, row, _ in rows]
    lo = min(0, min(float(r["mean_jct_lo"]) for r in data))
    hi = max(0, max(float(r["mean_jct_hi"]) for r in data))
    ax = fig.add_axes([0.312, 0.178, 0.328, 0.503])
    clean(ax, "x")
    ax.set(xlim=(floor((lo - 1) / 5) * 5, ceil((hi + 1) / 5) * 5), ylim=(0, n), yticks=[])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.axvline(0, color=MUTED, lw=0.9)
    for x, title, align in (
        (0.043, heading, "left"),
        (0.185, method, "left"),
        (0.474, "平均 JCT 降幅及 95% 区间", "center"),
        (0.743, "平均 JCT", "right"),
        (0.848, "P95 JCT", "right"),
        (0.955, "平均排队", "right"),
    ):
        text(fig, x, 0.72, title, 10, MUTED, True, align)

    def yy(v):
        return 0.178 + 0.503 * v / n

    y = n - 0.5
    for i, (scene, block) in enumerate(groups):
        if i:
            fig.add_artist(
                plt.Line2D(
                    [0.042, 0.957],
                    [yy(y + 0.725)] * 2,
                    transform=fig.transFigure,
                    color=FAINT,
                    lw=0.8,
                )
            )
        text(fig, 0.043, yy(y - (len(block) - 1) * 0.5), scene, 11, NAVY, True)
        for control, row, color in block:
            text(fig, 0.185, yy(y), control, 10, color, True)
            estimate(ax, y, row, color)
            for x, metric in zip((0.743, 0.848, 0.955), METRICS):
                value = float(row[metric + "_drop_pct"])
                text(
                    fig,
                    x,
                    yy(y),
                    f"{value:.2f}%",
                    10.2,
                    RUST if value < 0 else NAVY,
                    metric == "mean_jct",
                    "right",
                )
            y -= 1
        y -= 0.45


def compare(fig, panel, workloads, controls):
    data = effects(panel)
    groups = []
    for w in workloads:
        rows = [("Arena S0" if c == "S0" else c, data[w, c], CONTROLS[c]) for c in controls]
        groups.append((w + "  " + SCENES[w], rows))
    forest(fig, groups)
    return fig


def main():
    fig = frame(
        "主实验",
        "CoPace 在五种负载下的完成时间和排队时间降幅",
        "每种负载含 8 个配对窗口，每个窗口 320 个作业。正值表示 CoPace 耗时较短，负值表示耗时较长。",
        "128 张异构 GPU    ·    每策略每组 2,560 个作业",
    )
    compare(fig, "main", SCENES, ("S0", "SRTF-Tune", "Sia-MIP"))
    footer(
        fig,
        "SRTF-Tune 为 Synergy 的异构适配。W1、W2 使用相同四卡作业，改变加载预算。W4、W5 使用相同的 Philly 窗口，改变到达间隔。",
        "横线为配对整窗重抽 5,000 次的百分位区间。P95 从全部作业计算，排队时间包括恢复等待。六组对照的完整结果见主实验数据表。",
    )
    return fig


def confirmation():
    fig = frame(
        "独立窗口复验",
        "两种加载预算下的四卡作业复验",
        "每种预算各含 8 个新窗口。两种预算的作业逐一配对，正值表示 CoPace 耗时较短。",
        "新种子 62401–62408    ·    128 张异构 GPU",
    )
    compare(fig, "new_windows", ("W1", "W2"), CONTROLS)
    footer(
        fig,
        "Fixed 仅关闭根据主机供给调整并行计划的能力。SRTF-Tune 为 Synergy 的异构适配。其余基线与主实验配置相同。",
        "横线为配对整窗重抽 5,000 次的百分位区间。新窗口与主实验来自同一生成分布，用于检验该场景内的重复性。",
    )
    return fig


def calibration():
    fig = frame(
        "实测曲线回放",
        "替换 CPU 供给曲线后，CoPace 相对基线的时间降幅",
        "每行均在同一种供给曲线下比较两种策略。正值表示 CoPace 耗时较短。同一负载的两种曲线共用 8 个窗口。",
        "四卡作业    ·    2 种加载预算    ·    2 种供给曲线",
    )
    original, measured = effects("main"), effects("response")
    groups = []
    for w in ("W1", "W2"):
        for control, name in (("S0", "Arena S0"), ("SRTF-Tune", "SRTF-Tune")):
            groups.append(
                (
                    f"{w}  {name}",
                    [
                        ("线性供给", original[w, control], BLUE),
                        ("实测曲线", measured[w, control], TEAL),
                    ],
                )
            )
    forest(fig, groups, "负载与对照", "CPU 供给")
    footer(
        fig,
        "W1 和 W2 的加载预算分别为 1/4 和 1/8。线性供给按处理器份额缩放单核速率，实测曲线按本地竞争实验的吞吐中位数插值。",
        "横线为配对整窗重抽 5,000 次的百分位区间。两组 JCT 和排队时间均来自集群模拟，CPU 测量只用于构造供给曲线。",
    )
    return fig


def ablation():
    data = effects("ablation")
    fig = frame(
        "消融实验",
        "不同调度决策对平均 JCT 的影响",
        "点为启用该项后的平均 JCT 降幅，横线为配对 95% 区间。正值表示启用后耗时较短。",
        "3 种负载    ·    7 项条件对照    ·    每组 2,560 个作业",
    )
    for x, color, caption in (
        (0.72, TEAL, "下降"),
        (0.80, MUTED, "区间含零"),
        (0.90, RUST, "增加"),
    ):
        text(fig, x, 0.794, caption, 10, color, True)
    text(fig, 0.043, 0.71, "启用的调度决策", 11, NAVY, True)
    bottom, height = 0.18, 0.49
    for i, (key, caption) in enumerate(DECISIONS.items()):
        y = bottom + height * (6.5 - i) / 7
        text(fig, 0.043, y, "G" if key == "G|H=0" else key, 10, BLUE, True)
        text(fig, 0.115, y, caption, 10)
        if i:
            fig.add_artist(
                plt.Line2D(
                    [0.043, 0.957],
                    [y + height / 14] * 2,
                    transform=fig.transFigure,
                    color=FAINT,
                    lw=0.8,
                )
            )
    low = floor(min(float(r["mean_jct_lo"]) for r in data.values()) / 5) * 5
    high = ceil(max(float(r["mean_jct_hi"]) for r in data.values()) / 5) * 5
    for i, w in enumerate(("W1", "W2", "W3")):
        x = 0.295 + 0.229 * i
        text(
            fig,
            x + 0.099,
            0.71,
            f"{w}   {SCENES[w]}" + ("  ·  1/4" if i == 2 else ""),
            10.5,
            NAVY,
            True,
            "center",
        )
        ax = fig.add_axes([x, bottom, 0.136, height])
        clean(ax, "x")
        ax.set(xlim=(low, high), xticks=range(low, high + 1, 10), ylim=(0, 7), yticks=[])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.axvline(0, color=MUTED, lw=0.95)
        for j, key in enumerate(DECISIONS):
            pos = 6.5 - j
            mean, color = estimate(ax, pos, data[w, key])
            text(
                fig,
                x + 0.204,
                bottom + height * pos / 7,
                f"{mean:+.2f}%",
                10.4,
                color,
                True,
                "right",
            )
    footer(
        fig,
        "前六行比较完整策略 CoPace 与关闭相应决策的配置。末行比较 GQCA 与 QCA，固定关闭主机评分 H，单独考察 GPU 决策 G。",
        "每种负载各含 8 个窗口，按窗口配对重抽 5,000 次。各项决策的参照组不同，降幅不能相加。",
    )
    return fig


def contention():
    data = read("contention/summary.csv")
    fig = frame(
        "CPU 竞争实测",
        "多个读取进程竞争同一逻辑处理器时的单进程吞吐",
        "纵轴为实测吞吐除以预测吞吐。比值为 1 表示与线性预测相符。点为三轮中位数，竖线为三轮最小值至最大值。",
        "4 条数据管线    ·    6 档并发    ·    3 轮随机顺序",
    )
    fields = ("ratio_model", "ratio_local")
    lo = min(0.8, min(float(r[k + "_min"]) for r in data for k in fields))
    hi = max(1.2, max(float(r[k + "_max"]) for r in data for k in fields))
    pipes = (
        ("augmix", "图像增强   AugMix"),
        ("online", "在线分词   Online"),
        ("tokens", "预分词   Tokens"),
        ("standard", "常规图像   Standard"),
    )
    for i, (pipe, name) in enumerate(pipes):
        x = 0.087 + 0.469 * (i % 2)
        y = 0.487 - 0.303 * (i // 2)
        ax = fig.add_axes([x, y, 0.374, 0.20])
        clean(ax, "y")
        text(fig, x, y + 0.233, name, 11.2, NAVY, True)
        ax.axhline(1, color=MUTED, ls="--", lw=1)
        rows = sorted([r for r in data if r["pipe"] == pipe], key=lambda t: int(t["k"]))
        for dx, color, key, marker in zip((-0.062, 0.062), (BLUE, TEAL), fields, ("o", "s")):
            xs = [int(t["k"]) + dx for t in rows]
            ys = [float(t[key]) for t in rows]
            spread = [
                [abs(m - float(t[key + z])) for m, t in zip(ys, rows)] for z in ("_min", "_max")
            ]
            ax.errorbar(xs, ys, yerr=spread, color=color, marker=marker, ms=4.3, lw=1.3, capsize=3)
        ax.set(ylim=(max(0, lo - 0.06), hi + 0.06), xlim=(0.6, 8.4), xticks=[1, 2, 3, 4, 6, 8])
        if i >= 2:
            ax.set_xlabel("竞争进程数 k", fontsize=10, color=MUTED)
    text(fig, 0.088, 0.061, "圆点预测值   历史单核标定值 / k", 10, BLUE, True)
    text(fig, 0.36, 0.061, "方点预测值   同轮单进程速率 / k", 10, TEAL, True)
    text(
        fig,
        0.94,
        0.061,
        "常规图像仅作补充对照。全部测量均在本地 CPU 上完成。",
        9.6,
        MUTED,
        align="right",
    )
    return fig


if __name__ == "__main__":
    charts = {fn.__name__: fn for fn in (main, confirmation, ablation, contention, calibration)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("all", *charts), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    configure()
    args.output.mkdir(parents=True, exist_ok=True)
    for stem, draw in charts.items():
        if args.figure in ("all", stem):
            chart = draw()
            chart.savefig(args.output / f"{stem}.png", dpi=160)
            chart.savefig(args.output / f"{stem}.pdf", metadata={"CreationDate": None})
            if stem == "ablation":
                chart.savefig(args.output / f"{stem}.svg", metadata={"Date": None})
            plt.close(chart)
            print(f"Rendered {stem}")
