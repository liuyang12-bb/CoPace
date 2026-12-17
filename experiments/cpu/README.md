# 主机输入管线实测

在 CoPace 仓库根目录执行下列命令。复核归档数据只需 Python 3.10 及以上的标准库。采集新数据才需要 PyTorch 和外部数据集。

## 复核论文数据

```bash
python -m unittest experiments.cpu.test_cpu -v
python -m experiments.cpu.clock
python -m experiments.cpu.analyze --check
```

| 目的 | 输入记录 | 如何核查 |
|---|---|---|
| 为调度器提供 CPU 供给速率 | [75 组加载器记录](../../data/cpu/clock_samples.jsonl) | 重建实验顺序、采样 ID、进程绑核和读取次数。用无额外竞争的 DP 子集计算服务速率。 |
| 检查同一 CPU 上并发读取的影响 | [原始计时](../../results/contention/measure/) | 检查采样量、内容指纹、进程亲和性和起止时刻。从 288 条进程记录重建 [逐进程](../../results/contention/readers.csv)、[逐试验](../../results/contention/trial.csv) 和 [分组汇总](../../results/contention/summary.csv)，逐字节比对。 |
| 检查并行训练的读取机制 | [双进程记录](../../data/cpu/training/) | 从 24 条进程与训练步组合记录复核六种路径的样本、字段、广播、损失和误差汇总。重新计算梯度需运行下方训练命令。 |

归档保留采集时的脚本摘要和时钟，`selection.json` 固定了原始文件的校验值。新运行默认写入 `runs/cpu/`，不覆盖已有试验。不同设备的重测速率可能不同，调度器仍使用仓库内的标定样本。

## 三组实验分别测量什么

**供给标定**　`profile.py` 用 PyTorch DataLoader 读取真实输入。两个进程共享一个逻辑 CPU，或分别绑定到不同物理核上的一个逻辑 CPU。图像路径记录两进程合计的每秒样本数。文本路径记录按 CPU 分组的供给速率，取其中较小值。每个标定点取三次重复的中位数。额外的四进程试验与重复解码试验用于检查读取机制，未参与标定。

| 管线 | 工作单元 | 单个逻辑 CPU | 两个独立物理核 |
|---|---|---:|---:|
| standard | 随机裁剪、翻转、归一化的 224×224 图片 | 110.94 张/s | 233.66 张/s |
| augmix | 另加 AugMix 的图片 | 36.66 张/s | 76.14 张/s |
| online | 在线 GPT-2 分词，1024 个输入 token 的序列 | 744.85 条/s | 未标定该点 |
| tokens | 预分词映射，同长度序列 | 3288.96 条/s | 未标定该点 |

**CPU 竞争**　`measure.py` 将 1、2、3、4、6 或 8 个读取进程绑定到同一逻辑 CPU，控制进程放到其他物理核。四条管线分别固定工作量为 576、192、3072、12288 个样本，组内按进程数分片。三轮独立乱序，每轮 24 组，共 72 组。计时前预热，先完成的进程继续施加负载直至其余进程完成，额外样本不计入吞吐量。

对每个进程，速率等于完成样本数除以从共同起点到该进程完成的墙钟时间。分组速率使用最晚完成时刻。分析分别用历史标定速率除以进程数、当轮独占速率除以进程数、历史标定速率乘以实测 CPU 份额进行预测。每个配置汇报三轮中位数及范围。该试验检验单个逻辑 CPU 的共享行为，不能推断整机内存压力或真实 GPU 集群的 JCT。

**训练读取路径**　`training.py` 使用 Gloo 和两个 CPU 进程训练小型图像网络，固定全局 batch 32，执行两步 SGD，并与相同样本的单进程结果核对。DDP 按样本分片，PP 将两个子模块放在不同进程，TP 对线性层做列分片和行分片。PP 末端只取标签或接收广播、TP 由主进程广播时，共解码 64 张图。PP 或 TP 的两个进程各自构造完整输入时，共解码 128 张图。读取开销取决于加载器的组织方式，不能单凭并行度推断。此处验证读取语义，未测量大型训练模型的 GPU 吞吐。

## 准备外部输入

原始机器使用 Windows x64、Python 3.13.9。加载器与竞争试验使用 [PyTorch 2.9.1 CPU 环境](requirements.txt)，双进程训练使用 [PyTorch 2.7.1 CPU 环境](requirements-gloo.txt)。各建独立虚拟环境，避免变更模拟器的依赖。以下示例使用 PowerShell。

```powershell
py -3.13 -m venv .venv-loader
py -3.13 -m venv .venv-gloo
.venv-loader\Scripts\python.exe -m pip install -r experiments/cpu/requirements.txt pyarrow==21.0.0
.venv-gloo\Scripts\python.exe -m pip install -r experiments/cpu/requirements-gloo.txt
```

原始图像、语料和词表不随代码分发。根据 [Imagenette 清单](../../data/cpu/selection.json) 与 [WikiText 和 GPT-2 清单](../../data/cpu/text_manifest.json) 中的 URL 和 SHA-256 准备四个源文件。预处理程序只读取本地文件，校验通过后仅提取图像训练集、生成文本偏移表与词 ID，并写入分词缓存。已有相同目录结构的输入时可直接使用。

```powershell
$env:COPACE_CPU_DATA = "$PWD\runs\cpu\datasets"
.venv-loader\Scripts\python.exe -m experiments.cpu.prepare --images .\runs\sources\imagenette2.tgz
.venv-loader\Scripts\python.exe -m experiments.cpu.prepare --text .\runs\sources\test-00000-of-00001.parquet .\runs\sources\vocab.bpe .\runs\sources\encoder.json
```

未设置 `COPACE_CPU_DATA` 时使用仓库的 `runs/cpu/datasets`。该目录下的 `224x224/raw/source/imagenette2/train` 存放完整分辨率 JPEG，`gpt/` 下为 `.tiktoken/`、`offsets.json`、`text.utf8`、`tokens.i32`。训练验证只用图像。标定和竞争试验都需要这两种输入。图像竞争样本排除了标定图像。文本在同一测试语料上打乱并循环打包，不能视作新的独立语料。

## 运行实测

支持能通过 psutil 设置进程亲和性的 Windows x64 单处理器组或具备 CPU 拓扑信息的 Linux。标定至少需要三个可用物理核。竞争试验和训练至少需要两个。计时会受后台负载影响，建议依次运行。

```powershell
# 小规模连通性检查，不用于性能结论
.venv-loader\Scripts\python.exe -m experiments.cpu.profile --smoke
.venv-loader\Scripts\python.exe -m experiments.cpu.measure --smoke
.venv-loader\Scripts\python.exe -m experiments.cpu.analyze --smoke

# 采集完整加载器与竞争试验，用独立目录保留新结果
.venv-loader\Scripts\python.exe -m experiments.cpu.profile
.venv-loader\Scripts\python.exe -m experiments.cpu.clock --trials runs/cpu/profile/trials.jsonl
.venv-loader\Scripts\python.exe -m experiments.cpu.measure
.venv-loader\Scripts\python.exe -m experiments.cpu.analyze
.venv-loader\Scripts\python.exe -m experiments.cpu.analyze --root runs/cpu --check

# 运行真实双进程训练并重新计算单进程参考结果
.venv-gloo\Scripts\python.exe -m experiments.cpu.training
.venv-gloo\Scripts\python.exe -m experiments.cpu.training --check
.venv-gloo\Scripts\python.exe -m experiments.cpu.training --out data/cpu/training --check
```

`measure --cpu N` 可指定空闲逻辑 CPU。`training --cpus A B` 可指定两个进程各自使用的 CPU。原采集的逻辑 CPU 编号保存在各自的计划和汇总文件中。指定新输出目录时，计时程序使用 `--out <目录>/measure`，分析程序使用 `--root <目录>`。原始归档的 `--check` 不会写入结果。
