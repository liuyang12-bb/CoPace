# 核验性能数据来源

在仓库根目录、已安装依赖且初始化了 Arena 子模块的环境中运行以下命令。脚本只读，不启动集群模拟，也不需要 GPU。

```bash
python -m experiments.profiles --check
```

| 输入 | 核验内容 |
| --- | --- |
| [GPU 速率](../../data/profiles/gpu.json) | 用 Arena 原始查询器重算 37 个模型与批量组合的全部 771 个可行布局，逐项比对数值和直接命中标志 |
| [并行计划](../../data/profiles/plans.csv) | 核对官方估计日志和历史提取值的摘要，复算 1,534 条估计记录的迭代时间、吞吐及并行度，验证调度器选取的 137 条记录 |
| [主机响应](../../data/profiles/host.json) | 比较历史归一化模板、CPU 和缓存坐标、版本及来源标记的摘要 |

## GPU 速率

脚本先调用 [check_arena](../../copace/engine/arena.py) 校验 Arena 提交、工作树和主数据库 SHA-256。随后仅由官方 [DatabaseQuerier](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py) 反序列化 `database/prof_database.pkl`。模型和批量组合来自 Philly、Venus 和 PAI 三份官方轨迹。依次枚举 1、2、4、8、16 卡及符合节点容量的均匀布局，构造 `QueryConfigs(..., only_opt=True)` 并调用 `query_db(query, force_opt=True)`。按照原模拟器精度，先由返回吞吐反推迭代秒数并四舍五入至三位小数，再以批量除以该时间得到每秒样本数。

每个值为 `[速率, 直接命中]`。313 个布局直接来自同模型同布局的 `optimal` 条目，363 个布局由 Arena 根据更紧凑的放置估算，95 个布局从同系列更大参数量的记录估算。直接命中只描述查询路径，不代表该布局的每个并行计划都有实测结果。

## 并行计划

主数据库只有 `optimal`。分计划估计来自同一 Arena 提交的 `runtime/jaxpr/prof_log/estimate_all/prof_database_est.pkl`。核验仅计算该日志的 SHA-256，不反序列化它。数值依据为[原始估计提取表](https://github.com/liuyang12-bb/ArenaCpu/blob/af14874793a9646b63e42b8a0b3db0522bcea085/data/arena/arena_estimate_records.csv)。按 `model_key`、`device_key`、`list_index` 对齐后，现有表的前 19 列与原表对应行一致。脚本将这些列按行写成无额外空格的 JSON 字符串数组，核对其 SHA-256，并逐行检查计算和通信时间之和、批量除以迭代时间及 PP × DP × MP。

[候选集加载器](../../copace/models/loader.py)只使用 `task_model` 与 `complete_degree_set` 同时为真的记录。137 条候选覆盖 35 个模型与布局组合，其中 27 个组合有多个计划。这里验证的是已发布的估计数据与选择范围，不重新执行 GPU 剖析。

## 主机响应

[Synergy 原始模型表](https://github.com/msr-fiddle/synergy/tree/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/simulator/models)中的 ResNet50、ResNet18 和 ShuffleNet 曲线分别对应低敏感、CPU 敏感、CPU 与缓存敏感模板。将原速率除以各自峰值得到归一化响应。将这些曲线迁移到 Arena 作业属于模拟假设。离线校验比较已发布模板的内容摘要，不下载或执行 Synergy。独立的本地 CPU 数据读取计时可用 [统计核验程序](../analysis/verify.py) 复算。
