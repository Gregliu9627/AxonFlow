# 26　一次规范运行的决策顺序

前面二十五章讲的是"每一步在测量什么、为什么这样设计"。这一章换一个角度：面前是一块刚跑完的 MaxOne 芯片、一份还没确认的相位时间表和一台空着的 GPU，接下来该按什么顺序做决定。阶段注册表已经把**技术依赖**编码好了，你不可能在 `prepare` 之前跑 `sort-prepared`；但它编码不了**科学依赖**——它不会阻止你在没看 QC 结果的情况下就把三个分选器放出去跑十二个小时，也不会阻止你在事件表还写着上一次实验的时间点时按下 `--execute`。这一章要补的就是这部分。

> **这条管线唯一一个真正不可逆的操作，是花掉的时间。**
> 驱动脚本默认只把命令**打印**出来，加 `--execute` 才执行。这个设计经常被当成啰嗦，但它保护的不是磁盘，而是你的一整个下午：一次完整运行会写入数百 GB、占用 GPU 数小时，而最常见的三种事故——事件表指向另一次实验、`--output-root` 指向别人的目录、配置文件里的 ADC 轨还是 `null`——全都能在 dry-run 打印出来的那几十行命令里一眼看出来。先读一遍打印结果再加 `--execute`，永远是划算的。

## 26.1 开跑前的十个问题

下面十个问题必须在第一条命令之前有确定答案。它们不是形式主义：每一个都对应管线里某个会静默产出错误结果、或者会在半小时后才报错的位置。

| # | 问题 | 答案从哪来 | 答不上来会怎样 |
|---|---|---|---|
| 1 | 原始 H5 的绝对路径与 `DERIVATIVES` 根分别是什么？ | 你自己 | 产物写进别人的目录，或与另一次实验混在一起 |
| 2 | 磁盘还剩多少？`prepared_ap/recording.dat` 需要 `n_channels × n_frames × 2` 字节 | `audit_maxwell_recording.py` | 分选跑到一半磁盘写满，`sorting` 目录留下半成品 |
| 3 | `recording_id`、`subject_id`、`experimental_unit_id` 分别是什么？ | 实验记录 | 统计单位错误，`n` 被虚报（第 2、23 章） |
| 4 | 每个相位的起止秒数与浓度是否已确认？ | 协议 YAML → `make_protocol_tables.py` | 事件窗越界会被报成 NaN 或直接拒绝（第 6 章） |
| 5 | 硬件高通是 ~1 Hz 还是 300 Hz？ | H5 头部，`audit_maxwell_recording.py` | LFP 分支会拒绝运行，只写一份资格报告（第 21 章） |
| 6 | 这块硬件的 ADC 轨真实值是多少？ | 硬件手册；MaxOne 为 `0` / `1023` | `scan-artifacts` 在默认配置下直接报错（见 26.2） |
| 7 | 这是描述性单记录分析，还是有生物学重复的组间分析？ | 实验设计 | 单记录的 `n=1` 被写成 `n=237 units`（第 23 章） |
| 8 | W/A/P/E 里哪一个是**预先指定**的主视角？ | 你自己，且必须在看结果之前定 | 循环分析：按效应大小挑视角（第 14、19 章） |
| 9 | 需不需要人工逐个看波形？ | 你自己 | 自动分层的阈值就成了唯一的判据（第 12 章） |
| 10 | 用哪一份配置？`default.yaml` 还是 `maxwell_pharmacology.yaml`？ | 见 26.2 与附录 B | 过渡缓冲、ADC 轨、reader 全部不同 |

第 6 和第 10 个问题常被一并处理：`maxwell_pharmacology.yaml` 已把 `qc` 与 `artifact_scan` 的 `adc_min_count` / `adc_max_count` 设成 `0` / `1023`，并把过渡缓冲从默认的 1 s / 1 s 改成 10 s / 60 s。硬件不是 MaxOne 时不要照抄这两个数——ADC 轨与硬件和 dtype 相关，抄错等于把一个失效的饱和检测器伪装成正常工作。

## 26.2 先跑 QC 与伪迹，再决定要不要继续

第一次执行应当只包含两个阶段：

```bash
# 推荐：使用高层预检命令（自动完成 Excel 编译、QC、闭环伪迹扫描、漂移审计与中文 HTML 报告）
mea precheck ./my_study

# 或调用底层阶段驱动仅运行 qc 与 scan-artifacts
python -m maxone_mea.bundled_workflows.run_mea_pipeline \
  --recordings "$DERIVATIVES/metadata/recordings.csv" \
  --events "$DERIVATIVES/metadata/events.csv" \
  --config maxwell_pharmacology.yaml \
  --output-root "$DERIVATIVES" \
  --stages qc,scan-artifacts
```

确认打印出来的路径无误后，同一条命令加 `--execute`。

之所以要把这两个阶段单独跑一轮，是因为它们的代价与后面完全不在一个量级：QC 只读十几个分布式采样窗，伪迹扫描读全时程但只用一个空间分散的通道子集，两者通常是分钟级；而 `prepare` + `sort-prepared` 是小时级、数百 GB 级。用几分钟换一次"要不要继续"的判断，是这条管线里性价比最高的一次停顿。

跑完之后读三个数字，它们在 `qc/qc_summary.json` 与 `artifacts/artifact_scan_summary.json` 里：

| 字段 | 含义 | 该警觉的情形 |
|---|---|---|
| `n_good_channels` / `n_channels` | 通过采样 QC 的通道数 | 好通道比例异常低，说明路由、贴壁或接触有问题，分选出来的单元不会更好 |
| `bad_fraction` | 硬掩膜占扫描时长的比例 | 比例高时先看 `artifact_candidate_bins.parquet`，确认掩掉的是伪迹而不是网络爆发 |
| `saturation_detection_enabled` | 饱和检测器是否真的在工作 | `false` 意味着这一路检测全程没有触发过任何一次判定 |

第三个字段值得单独说。默认配置 `default.yaml` 里 `artifact_scan.hard_mask_candidate_reasons` 包含 `[saturation, flat_top_clipping]`，而 `adc_min_count` / `adc_max_count` 都是 `null`。这两件事放在一起意味着：`saturation` 硬掩膜理由永远不可能被触发，轨道饱和会悄无声息地漏网。管线对此的处理不是警告，而是**直接拒绝运行**——`scan_artifacts()` 在这种组合下抛出 `ValueError`，明确告诉你要么填入经过验证的原生计数轨（例如 `0` / `1023`），要么把 `saturation` 从掩膜理由里移除。这是第 4.6 节 fail-loud 原则最典型的一次落地：一个漏掉饱和段的掩膜表看起来和"这段记录很干净"一模一样，而两者的科学含义完全相反。

## 26.3 核心阶段的一次完整调用

首次运行核心链条时，使用同一组经过核对的输入参数。

```bash
# 方式一（推荐）：高层工作流（自动绑定 Canonical MEA Bundle）
mea upstream ./my_study
# 打开终端提示的 spike_waveform_review.html 完成审核并导出 CSV 后：
mea resume ./my_study --review-csv manual_waveform_review.csv

# 方式二：底层阶段驱动
RUN=(python -m maxone_mea.bundled_workflows.run_mea_pipeline
  --recordings "$DERIVATIVES/metadata/recordings.csv"
  --events "$DERIVATIVES/metadata/events.csv"
  --config maxwell_pharmacology.yaml
  --output-root "$DERIVATIVES")

# 使用默认阶段生成审核页。退出码 3 表示等待人工审核。
"${RUN[@]}" --execute

# 查看终端给出的 HTML，逐个看波形，下载完整 CSV 后导入。
axonflow apply-waveform-curation --derivatives "$DERIVATIVES" --config maxwell_pharmacology.yaml --browser-csv manual_waveform_review.csv

# 在同一份分选与人工决定上继续。
"${RUN[@]}" --stages cluster-waveforms-group,unit-features,network,array-waveform-map --execute
```

跨记录波形审核在所有记录的 `postprocess` 完成后进行。对照分选可在同一项目中单独执行。

```bash
"${RUN[@]}" --stages sort-comparisons,compare-sorters --execute
```

**LFP 分支。** 它挂在 QC 与伪迹之后，与分选无关。在 300 Hz 硬件高通的记录上，它会自己拒绝产出标准 LFP，只写一份资格报告（第 21 章）；这不是失败，不需要重跑，也不该被当成"LFP 分析做过了"。

## 26.4 人在环节点：什么时候该停下来看

管线里有两个位置，实验者的判断无法被任何默认值替代。

**第一处是人工波形审核，而且是必经的。** `export-waveform-review` 在默认阶段里：驱动跑完 `postprocess` 后渲染审核页并以退出码 3 停下，审核应用之前不会运行任何读取分选单元的阶段。它把所有记录的候选单元渲染成一张离线的 `spike_waveform_review.html`，按"最可疑优先"排序（重复候选 → 波形指标非法 → 质量层 → SNR 升序），点一张卡片就标记删除，再点一次取消。默认语义刻意 fail-open：**未标记的单元一律通过**，所以中断的审核不会静默丢数据。审核完成后导出 CSV，再手动调用：

```bash
python -m maxone_mea.cli apply-waveform-curation \
  --derivatives "$DERIVATIVES" \
  --browser-csv ~/Downloads/manual_waveform_review.csv
```

`apply-waveform-curation` **根本不在阶段表里**，驱动永远不会自动调用它——删除单元是必须由人签字的决定，所以它被刻意做成一次单独的显式命令。它也从不修改 `unit_quality_metrics.parquet`，而是在旁边写一份 `unit_quality_metrics_manual_curated.parquet`，`unit-features` 与 `array-waveform-map` 在**执行时**通过同一个哈希闸门（`resolve_quality_metrics`）决定用哪份表：curated 表新鲜就用它，过期就拒绝。这个选择不在驱动生成命令时做——否则同一次调用里 `postprocess` 重写了自动表，下游仍会拿到绑定旧 unit id 的 curated 表。应用完之后要从 `unit-features` 重跑，同一次调用里还要带上 `cluster-waveforms-group`——后者直接读 `putative_waveform_classes.parquet`，绕过了质量层过滤，只有驱动把 `--manual-decisions` 传给它，人工剔除才会体现在共享波形模型里；该命令同时要求每个波形表旁边都有一份新鲜的 curated 表，作为决策与当前 postprocess 结果的绑定。

**第二处是主视角的选择。** W、A、P、E 四个视角相互独立，`sua-cluster-downstream` 的 `--primary-view` 与 `--network-cluster-view` 默认都是 `none`，`auto` 被显式禁止。这不是功能缺失：`auto` 会让"主视角"被组间差异定义，估计量在你不知情的情况下被替换掉。视角必须在看到组间结果之前选定——**绝不能选效应最大的那一个**；未选中的视角作为次要结果一并保留，被撤回的单元在组成分析里以 `unassigned_withheld` 留在分母中。

除这两处之外，还有三个值得停下来的地方：伪迹候选表（要不要把某个理由升级进硬掩膜）、聚类接受摘要（k>1 是否真的通过了全部门控）、分选器一致性摘要（单元产出是否依赖某一个算法）。

## 26.5 可选阶段与它们的前置条件

四个 opt-in 阶段各自缺一个只有实验者能提供的输入，这就是它们不在默认列表里的全部原因。

| 阶段 | 缺的那个输入 | 前置产物 | 不满足时的行为 |
|---|---|---|---|
| `export-waveform-review` | 一个真的会看波形的人 | 各记录的 `sua/unit_quality_metrics.parquet`、`sua/unit_waveform_features.parquet`、`sua/sorting_analyzer` | 目录不像后处理过的记录根时报 `BadParameter` |
| `cluster-baseline-activity` | 确切的基线相位标签 | 各记录的 `features/sorted_unit_spikes.parquet` 与 `artifacts/bad_intervals.parquet` | 未给 `--baseline-label` 且 signature plan 里也没有时，驱动直接 `SystemExit` |
| `sua-cluster-downstream` | 预先指定的主视角 | `group/<sorter>/waveform_clustering/` 或 `group/<sorter>/baseline_activity_clustering/` 的固定标签、各记录的 `features/unit_condition_features.parquet` | 两个视角在本次都没选中且磁盘上也都不存在时报错并列出检查过的两个路径 |
| `phenotype-signatures` | 审阅过的 signature plan | 各记录的 features、`network/network_condition_summary.parquet`、`vendor_mua/vendor_mua_condition_rates.parquet` | 未给 `--signature-plan` 时驱动直接 `SystemExit` |

这里有一个新近修复的重入语义值得强调：`sua-cluster-downstream` **不再强制**要求在同一次调用里重跑聚类阶段。只要 `global_waveform_cluster_assignments.parquet` 或 `baseline_activity_cluster_assignments.parquet` 中至少有一个已在磁盘上，它就能单独运行。这正是"标签一经冻结就只被读取、从不重拟合"在工程上的体现——如果每次做下游都必须重跑聚类，标签就不可能真的被冻结。

---

# 27　输出、溯源、失败与排错

一条管线是否可信，不取决于它算得多复杂，而取决于三个月后你能否重建出"这个数字是怎么来的"。这一章讲产物怎么组织、溯源记录里有什么（以及**没有**什么）、改了一件事之后哪些产物必须作废，以及常见故障各自真正在说什么。

> **失败的报错不可怕，可怕的是成功的错误结果。**
> 这条管线里绝大多数故障会在几秒内以一条明确的异常终止，这类问题只花你时间。真正危险的是另一类：命令返回 0、表格写出来了、图也画好了，但分母错了、掩膜是空的、下游少拿了一个输入。27.4 那张表的价值不在于教你怎么修，而在于说明每条报错**替你拦下了什么**——它们各自都对应一种曾经能一路流进论文的静默失效。

## 27.1 三类输出

`DERIVATIVES` 下的产物按用途分成三类，保留策略完全不同。

**第一类是数据表**，parquet 为主，部分同时写 CSV，是全部结论的唯一事实来源：`qc/channel_qc.parquet`、`artifacts/bad_intervals.parquet`、`sua/unit_quality_metrics.parquet`、`features/unit_condition_features.parquet`、`features/sorted_unit_spikes.parquet`、`network/sttc_edges.parquet` 等等。图可以随时从它们重画，它们不能从图恢复。

**第二类是图与源数据**，格式为 PNG / SVG / PDF（`array_waveform_map.formats` 默认 `[png, svg, pdf]`，详细 SUA 工作流另有 TIFF），每张图旁边都有源数据表。图给读者看，源数据表给审稿人和三个月后的你看。

**第三类是溯源与摘要**：每个阶段一份 `run_manifest.json`，外加 `qc_summary.json`、`artifact_scan_summary.json`、`sorting_summary.json` 这类摘要。它们体积极小，却是唯一能回答"这批结果用的是哪一版配置、哪一版软件、哪些输入"的东西。

目录结构由 `maxone_mea/paths.py` 唯一决定：per-recording 产物在 `DERIVATIVES/recordings/RECORDING_ID/` 下按阶段分子目录，其中凡是依赖分选结果的阶段都位于 `spikes/<sorter>/` 之下（`sorting/`、`sua/`、`features/`、`network/`、`array_waveform_map/`、`sua_detailed/`、`summary_figures/`）；跨记录的全局产物在 `DERIVATIVES/group/<sorter>/` 下：`waveform_review/`、`waveform_clustering/`、`baseline_activity_clustering/`、`hierarchical_taxonomy/`、`cluster_downstream/`、`phenotype_signatures/`。分选器是目录层级而不是文件名后缀，所以更换主分选器或运行对照分选器都不会覆盖已有结果。这个划分本身就是一条纪律——落在 `group/` 下的都是多条记录共同拟合的结果，不能按记录拆开重新解释。旧的扁平布局会被驱动直接拒绝：换一个新的空输出目录重跑，两种布局的结果不混用。

## 27.2 每个阶段都要保留的溯源记录

`provenance.py` 的 `write_run_manifest()` 给每个阶段写一份 JSON，字段固定：

| 字段 | 内容 |
|---|---|
| `created_at` | UTC ISO 时间戳 |
| `command` | 阶段名，如 `qc`、`scan-artifacts`、`unit-features` |
| `pipeline_version` | 管线版本（`VERSION` / `maxone_mea.__version__`） |
| `inputs` | 每个输入的**解析后绝对路径** |
| `config_fingerprint` | 决定该阶段输出的各配置段的哈希，驱动用它判断配置是否变过 |
| `input_fingerprints` | 每个输入的内容指纹（≤64 MB 的文件为 SHA-256，更大的为快哈希，目录为逐文件汇总） |
| `config` | 该次运行使用的**完整**配置字典（不是路径，是内容） |
| `git_commit` | **管线自身检出**的 commit（`git -C <包目录>`），取不到时为 `null` |
| `python` / `platform` | 解释器版本与平台字符串 |
| `packages` | `mea-analysis-pipeline`、`numpy`、`pandas`、`scipy`、`scikit-learn`、`h5py`、`spikeinterface`、`neo`、`kilosort` 的已安装版本 |
| `extra` | 该阶段的摘要字典（通道数、掩膜比例、单元数……） |

把整份配置内容而不是配置路径写进 manifest 是刻意的：路径会被改写、被覆盖、被换成另一份同名文件，内容不会。随机性方面，`project.random_seed` 默认 `20260715`，`preprocessing.centering_seed`、`postprocessing.quality_metric_seed`、三个聚类块与 `phenotype_signatures` 的 `random_seed` 也都取同一个值，整条链上的随机过程因此统一可复现。

输入指纹不只是记录，驱动在执行前会用它做**上游新鲜度检查**：被选中的阶段所读取的每一个未选中阶段，其 manifest 里记录的输入指纹必须仍与磁盘一致，并沿依赖链向上递归。输入被改写（`changed`）、决定该阶段输出的配置段与当前配置不同（同样记为 `changed`，各阶段对应的配置段见 `provenance.STAGE_CONFIG_SECTIONS`）、manifest 缺失或没有输入/配置指纹（`unverifiable`）、`unit-features` 之后才应用的人工审核、夹在两个被选阶段之间却没被选中的阶段，都会让驱动停下并指出该补跑哪一步；dry-run 时以 `# STALE UPSTREAM` 行打印同样的结论。`--allow-stale-upstream` 可以显式越过，并会写进 `run_provenance.json`。被清理掉的可再生缓存（如 `prepared_ap/recording.dat`）不算"改变"。

`DERIVATIVES/run_provenance.json` 则是整次运行级别的记录：每次带 `--execute` 的驱动调用追加一条，含参数、阶段、分选器、记录列表、配置哈希、是否使用了越过开关以及成败。

有一个已知弱点必须如实写出来。它不影响结果正确性，但会影响溯源记录的可信度。

**`hash_mode: fast` 不是全文件校验。** `fast_file_hash()` 用 blake2b，输入为文件大小加上在文件全长上均匀跨步采样的 **16 块 × 1 MiB**（涵盖首尾与中段区间，小文件直接全量哈希），比纯首尾 2 块更能捕获中段截断或损坏，但对超大文件仍非逐字节全校验。该模式用于原始 H5 清单与 `prepare` 写进 `recording_metadata.json` 的 `fast_hash_blake2b`（`sort-prepared` 加载前会复验，不符即拒绝）。真正的 SHA-256 全文件哈希覆盖人工审核与 Canonical Bundle 链路：`export-waveform-review` 记录 HTML、索引与 `units.json` 的 `*_sha256`，`apply-waveform-curation` 记录决定文件与索引的 `*_sha256`，`bundle_lock.json` 对全部元数据表与冻结下游产物执行全量 SHA-256 校验。需要严格逐字节校验原始 H5 时把 `project.hash_mode` 设为 `full`。

## 27.3 重入规则：改了什么就要重算什么

"改了 X 之后哪些结果还能用"是这条管线上最容易出错的判断，因为**过期的产物看起来和新鲜的产物一模一样**。下表左列是改动，中列必须重算，右列可以保留。

| 改动的东西 | 必须重算 | 可以保留 |
|---|---|---|
| `events.csv`（相位边界、标签、过渡缓冲） | `unit-features`、`network`、`vendor-mua`、`lfp`、下游组成/签名、全部图 | `sorting`（前提是原始数据与预处理未变）、`qc`、`artifacts` 中的非过渡部分 |
| 掩膜策略（ADC 轨、`hard_mask_candidate_reasons`、手工审阅的伪迹区间） | `scan-artifacts` 起的全部下游：`prepare`、`sorting`、`sua`、`features`、`network`、图 | 原始 H5、`events.csv`、`qc` |
| 预处理（`freq_min_hz`/`freq_max_hz`、`common_reference`、native 预处理开关） | `prepare` 起的全部下游 | `qc`、`artifacts` |
| 分选器版本或 `sorter_params` | `sort-prepared` 起的全部下游 | `prepare`（预处理未变时）、`qc`、`artifacts` |
| curation 阈值（`curation.strict/lenient/enhanced_strict`） | `postprocess`（质量层在这里赋值）、`unit-features`、W 组模型、`network`、下游 | `sorting`、`prepared_ap` |
| 只改 `--quality-tiers`（选哪些层进分析） | `unit-features` 起的下游 | `postprocess` 的全部产物 |
| 人工审核决定（`apply-waveform-curation`） | `unit-features`、`cluster-waveforms-group`（须传 `--manual-decisions`）、`network`、下游 | `sorting`、`postprocess`（自动表从不被修改） |
| 波形特征集或模型网格（`waveform_clustering.*`） | W 视图赋值与依赖它的图、下游组成 | 分选结果、`postprocess`、`features` |
| 基线标签、A 特征块、A 模型网格 | A 赋值、固定标签下游结果、所有用到 A 派生端点的签名 | 分选、`postprocess`、`features` |
| 活动模式阈值 / rate floor（`activity_patterns.*`） | P 赋值与敏感性表、依赖 P 的下游 | 分选、`features` |
| 表型特征、healthy/disease 或 baseline/intervention 标签、推断单位策略 | 可逆特征筛选、疾病轴、全部候选评分 | 上游一切；已冻结的模型应当**原样套用**到外部队列，不重新拟合 |

还有一条不在表里、但优先级最高的规则：**绝不把用不同事件表、不同掩膜、不同分选器版本或不同 curation 政策产出的结果静默合并**。这类合并在文件系统上毫无痕迹——两份 parquet 拼起来照样能算出一个 p 值。唯一的防线是 manifest：合并前把两边的 `config` 与 `packages` 字段对一遍。

## 27.4 常见故障与它们的真实含义

| 症状 / 报错 | 真实含义 | 处理 |
|---|---|---|
| 导入 `maxone_mea.cli` 时 `TypeError: type 'Choice' is not subscriptable` | 宿主机的 typer/click 版本组合不兼容，与管线代码无关 | 用管线自带的 pinned 环境（`environment.yml` / `pyproject.toml`，SpikeInterface 0.103.0、Kilosort 4.1.1），该环境下无此问题 |
| `hard_mask_candidate_reasons includes 'saturation' but adc_min_count/adc_max_count are not configured` | 唯一的硬掩膜理由永远不会触发，硬掩膜会是空表 | 填入验证过的原生计数轨，或把 `saturation` 从理由里移除（26.2） |
| `channel_qc channel_ids share no ids with the H5 vendor spike channels` | 两侧是不同的 id 命名空间，若不拦下，每个速率都会静默变成 0 Hz | 检查 `--channel-qc` 是否来自同一条记录 |
| `dropped frames shift the vendor frame-number timeline ... ms away` | 丢帧使 vendor 时间轴与掩膜所用的存储样本时间轴错位，掩膜无法对齐 | 按提示不带 `--bad-intervals` 导出未掩膜的 MUA，并在报告里标明 |
| `Prepared binary size mismatch` / `content fingerprint does not match its metadata` | 前者是上一次 `prepare` 没写完（磁盘满或被中断），后者是 `.dat` 与其 metadata 不是同一次 `prepare` 的产物 | 删掉残件重跑 `prepare`；不要手工拼接缓存 |
| `Prepared binary was written with signal_preprocessing=... but sorter ... expects to run its own` | 数据已经外部带通+共同参考，再进原生预处理分选器会被二次滤波，带边被平方 | 用匹配的分选器；确有理由时才用 `--allow-filtered-input-for-native-sorter` |
| `The recording has no channel geometry; attach a Probe before spike sorting` | 通道几何缺失，模板宽度与空间足迹全部无意义 | 修复通道映射，不要关掉 `require_channel_geometry` |
| `... entity/event grid is incomplete ...; zero-firing rows must be explicit` | 有单元在某相位零发放却没有对应行，"只导出活跃行"会系统性抬高平均速率 | 补齐显式零行，不要把缺行当成缺失值 |
| `none of the configured burst_reference_phases are present` | 爆发阈值的参考相位名与事件表对不上 | 改配置里的相位名，不要改成空列表了事（那会改用全部事件校准） |
| `Event ... has N node pairs, exceeding network.max_pairs` | 固定节点全集下的配对数超限 | 提高 `max_pairs` 或收紧 `sttc_min_spikes`，两者都要写进方法学 |
| `No sorting units match quality tiers: ...` | 该层一个单元都没有 | 先看 `unit_quality_metrics.parquet` 的层分布，这本身就是一个结果 |
| `--signature-plan is required when phenotype-signatures is selected` | 研究特有的标签没有声明 | 复制并审阅 `signature_plan.example.yaml` |
| 下游打印 `# input ...: absent (stage '...' not selected and no artifact at ...); flag omitted` | 该输入确实不存在，对应视图不会被绘制 | 这是正常的显式降级；若你以为它存在，说明路径或上一轮阶段选择有问题 |

## 27.5 大缓存清理的安全边界

真正值得清理的只有一个文件：`prepared_ap/recording.dat`。它是未压缩的 `channels × frames × int16`，动辄数百 GB，而且可以从原始 H5、通道 QC、坏区间、预处理配置和准备代码完整重建。

`cleanup_prepared_cache.py` 把这条边界写进了代码：只匹配父目录名恰好为 `prepared_ap`、文件名恰好为 `recording.dat`、且大于 `--minimum-gib`（默认 1 GiB）的常规文件，跳过符号链接，删除前再校验一次路径形状，不满足就抛 `RuntimeError`。默认 dry-run 只打印 JSON 清单；真要删除必须同时给 `--apply` 和 `--confirm-root`，且后者解析后必须与被检查的根**完全相等**：

```bash
# 推荐高层入口（先验证 bundle_lock.json 完整性再预览/清理）
mea clean ./my_study
mea clean ./my_study --apply

# 或直接调用底层清理脚本（预览 / 审阅后删除）
python scripts/cleanup_prepared_cache.py "$DERIVATIVES"
python scripts/cleanup_prepared_cache.py "$DERIVATIVES" \
  --apply --confirm-root /absolute/resolved/path/to/derivatives
```

必须保留、任何情况下都不该"因为它很大"而删除的东西：原始 H5、`recordings.csv` 与 `events.csv`、QC 与伪迹结果、`sorting/`、波形工作所需的 `sorting_analyzer`、SUA/MUA/network 表、表型矩阵与冻结的签名模型、源数据与图，以及**全部 manifest**。脚本本身也不会碰它们——它不删目录，也不删任何其它文件名。

最后一条是报告纪律。清单里每个文件都带 `inode` 与 `hardlink_count`，只有 `hardlink_count == 1` 的文件才计入 `reclaimable_bytes_estimate`：硬链接数大于 1 时，删掉这个名字并不释放数据块。清理后重新跑一次 `du`，按实际差值报告，**不得**在硬链接数超过 1 时声称回收了全部文件大小。

---

# 28　结果解释模板与投稿前检查

管线的产物本身不是结论，把它写成可辩护的文字才是。这一章给三样东西：一段可以直接改写的 Methods 模板、一份图注限定语对照表，以及投稿前的自查清单和最可能被问到的六个问题。

> **每一个限定语都对应一个具体的失效场景。**
> "putative waveform class"、"descriptive, n=1 slice"、"amplitudes in ADC counts"、"exploratory compound score"——这些措辞读起来像是学术上的谦虚，其实不是。它们各自准确描述了证据链在哪里断掉：波形形态没有分子验证、一张切片没有生物学重复、增益未经验证、活力与毒性没有测过。删掉限定语不会让证据变强，只会让声明超出证据。

## 28.1 Methods 段模板

下面的模板按管线的实际行为组织，方括号里的内容需要从你自己的 manifest 与摘要文件里填。凡是你没有真正做过的步骤，请整段删掉，而不是照抄。

```text
Recordings. Extracellular activity was acquired on a MaxWell MaxOne HD-MEA
([N] routed channels, [FS] kHz, hardware high-pass [HPF] Hz). Each recording
covered a [baseline / drug / washout] protocol with half-open phase intervals
defined in seconds from recording onset ([表格来源：events.csv]).

Quality control and artifact handling. Channel quality was assessed on
[n_sampled_chunks] distributed [chunk_duration_s]-s windows using robust
log-RMS z-scores; [n_excluded_channels] of [n_channels] channels were excluded
as dead, noisy, or flat. A full-duration common-mode artifact scan on a spatially
distributed [channel_count]-channel subset produced diagnostic candidate bins;
only [列出实际使用的 hard_mask_candidate_reasons] and reviewed condition
transition buffers (-[transition_exclude_before_s] s to
+[transition_exclude_after_s] s) entered the hard mask. Masked time was
excluded from every rate denominator. Synchronous non-saturating events were
retained as candidates rather than blanked, because they may be biological
network bursts.

MUA. Vendor threshold detections were exported as electrode-level multi-unit
activity with good-time denominators. They are not single units.

Spike sorting. One whole-recording AP stream was prepared from QC-passing
channels and sorted across all phases with Kilosort [4.1.1] via SpikeInterface
[0.103.0], so unit identity is preserved across conditions; conditions were not
sorted separately. [如做了对比：Agreement with MountainSort5 / SpykingCircus2 is
reported as sensitivity evidence, not ground truth.]

SUA curation. Units were labelled SUA_strict (≥[500] spikes, SNR ≥[5], ISI
violation ratio ≤[0.1], amplitude cutoff ≤[0.15]) or SUA_lenient (≥[100]
spikes, SNR ≥[3], ISI violation ratio ≤[0.5]); all other units remained
multi_unit_or_noise. An orthogonal high-confidence sensitivity tier using
presence ratio, drift, isolation distance, L-ratio and nearest-neighbour
metrics is reported separately. [如做了人工审核：Every candidate waveform was
reviewed manually; unmarked units passed and [K] units were deleted. Automatic
tiers are preserved as automated_quality_tier.]

Phenotype views. [W/A/P/E 中实际使用的] labels were fitted group-blind. A
multi-cluster solution was accepted only after beating an explicit k=1 null fit
across covariance families and passing cluster-size, assignment-confidence,
silhouette, subsample-ARI, leave-one-group-out and independent-method agreement
gates; otherwise a single continuum is reported. The primary view was
prespecified as [view]; the remaining views are reported as secondary.

Network. Spike-time tiling coefficients (dt = [0.01] s) were computed on a
fixed recording-level node universe so the density denominator does not change
between conditions; pairs below [sttc_min_spikes] spikes are reported as NaN.
Network bursts required [burst_threshold_mad] MAD above the recording-level
threshold, ≥[burst_min_duration_s] s and ≥[burst_min_participants]
participating nodes.

Statistics. All endpoints were aggregated to the inference unit
([subject_id / experimental_unit_id]) before any test; units, electrodes and
time windows were not treated as independent replicates (n = [N] per group).
[如做签名：FDR was controlled at q = [0.10]; the disease axis was trained on
baseline rows only with subject-grouped nested cross-validation and is reported
with permutation testing.]

Reproducibility. All random processes used seed [20260715]. Every stage wrote a
run manifest recording the full configuration, resolved input paths and
package versions; these are provided with the source data.
```

## 28.2 图注里必须出现的限定语

| 图的类型 | 图注里必须出现 | 理由 |
|---|---|---|
| 波形类别（W） | "putative waveform class"，不写细胞类型名 | 胞外形态没有分子/转录验证（第 16 章） |
| 接受了 k>1 的聚类 | 接受的 k、用的特征集，以及它击败了 k=1 零模型 | 否则读者无法判断这是结构还是切开的连续谱 |
| 报告 k=1 的聚类 | "one continuum"是结论而非失败 | 稳定的 k=1 是有效结果（第 15 章） |
| 任何幅值坐标轴 | 无验证 LSB 时写 `adc_counts`，不写 µV | 单位诚实（第 4.3、22 章） |
| 空间波形图 | 字形已 **形状归一化**，幅值只由颜色承载；真值在 `array_waveform_map_sites.parquet` | 等高绘制是为了让弱电极可见，不是幅值相等（第 22 章） |
| 归一化 PSTH | 归一化统计量的名字与基线窗口 | raw / scaled / baseline-normalized 是三个不同的估计量 |
| 任何速率 | 分母是扣除掩膜后的有效时长 | mask-aware（第 4.2 章） |
| STTC / 网络图 | dt 值与固定录制级节点全集 | 密度分母不随条件变化才可比（第 20 章） |
| 单张切片的结果 | "descriptive; n = 1 slice" | 单元数不创造生物学重复（第 2、23 章） |
| LFP | `output_class`（`standard_lfp` 还是 `300hz_hpf_residual`）与硬件 HPF | 300 Hz 记录上的低频不是 LFP（第 21 章） |
| 化合物评分 | "exploratory; viability/toxicity not assessed" | 管线只测网络层面的逆转程度（第 24 章） |
| 组成分析 | 被撤回的单元以 `unassigned_withheld` 留在分母中 | 否则组成的分母随条件变化（第 19 章） |

## 28.3 投稿前自查清单

按四组顺序核对，每一项都能在产物里找到对应文件。

**输入与协议**：原始 H5 绝对路径与协议端点一致；相位区间半开、无重叠、覆盖全时长；`subject_id` / `experimental_unit_id` 的含义在正文里说明；LFP 资格状态被明确陈述（哪怕结论是"不做 LFP"）。

**信号质量**：QC 摘要与好通道数已报告；硬掩膜区间经过审阅；`saturation_detection_enabled` 为 `true`（或明确说明为什么不需要）；被掩膜的时间比例按相位报告。

**测量与表型**：分选摘要与单元数；strict/lenient 组成与高置信敏感性层；重复单元候选已检查；波形聚类的特征清单、PCA 方差表、完整模型网格与接受/零模型摘要都在源数据里；A 视图确实只用了声明的基线区间，平稳性审计单独报告；P 视图的阈值/rate-floor 敏感性表存在；固定标签下游的视角目录与显式 unassigned 组成存在；做了对比分选时给出一致性摘要。

**统计与呈现**：所有检验前已聚合到推断单位；交叉验证按 subject 分组，疾病轴只用基线行训练，冻结模型注明需要外部验证；候选化合物的 rescue 与 off-axis 分数没有被说成最终命中；栅格行序表与 PSTH 源数据已保存；代表波形是真实模板并附来源单元 ID；所有图格式都能打开且非零字节；目视 QA 无裁切或空白面板；全部 manifest 随源数据提交。

## 28.4 审稿人最可能问的六个问题

**一、你的 n 是多少？** 唯一可接受的回答形式是"每组 N 只动物/供体（共 M 张切片、K 个单元）"。如果 N 是 1，就写描述性研究。管线在 `group.py` 里做的事情正是这条：检测到同一 subject 贡献多张切片时自动升级聚合到 `subject_id`，`minimum_n_for_test` 默认 6。

**二、你怎么知道这些是单个神经元？** 回答不是"用了 Kilosort"，而是给出质量层的**定义与组成**：多少单元进了 strict、多少进了 lenient、高置信敏感性层的结果如何、重复单元候选有多少、是否做过人工审核。阈值是政策起点不是普适真理，把它们写出来比声称它们正确更有说服力。

**三、波形类别是细胞类型吗？** 不是。要说清楚 k 是怎么定的：它击败了跨协方差族的 k=1 零模型，通过了簇大小、置信度、silhouette、80% 子采样 ARI、留一组 ARI 与独立方法同 k 一致性的全部门控；多记录拟合还额外要求留一记录/受试者可重复与类别覆盖。如果没通过，报告一个连续谱同样是结果。

**四、掩膜有没有进分母？** 有，而且要给出各相位被掩膜的比例。顺带说明同步的非饱和事件被保留为候选而不是直接抹掉——因为那可能正是你在研究的网络爆发。

**五、洗脱期的"恢复"是真的恢复吗？** 这是本类实验最真实的混杂。慢速 rundown、灌流操作、过渡窗污染都能长得像恢复。可用的回答包括：过渡掩膜在图上可见；恢复判据是基线参照且带容差（`recovery_tolerance_abs_log2fc` 默认 0.5）；给出 rate floor 与阈值的敏感性表；以及——如果设计里有——一条只做载体的对照臂。

**六、主视角是不是事后选的？疾病轴有没有外部验证？** 前半个问题的答案必须是"预先指定"，并且四个视角的结果都要一并提供；管线拒绝 `auto` 视角选择正是为了让这句话可以被核实。后半个问题的诚实答案通常是"内部嵌套交叉验证已完成，外部验证尚未进行"——冻结的 `disease_signature_model.json` 就是为了让别人能在独立队列上用 `score-phenotype-signature` 原样套用它，不重新拟合。

---

# 附录 A　阶段与 CLI 命令速查

驱动模块 `maxone_mea.bundled_workflows.run_mea_pipeline`（兼容入口 `workflows/run_mea_pipeline.py`）的 `STAGE_ORDER` 定义了二十三个阶段。"作用域"一列区分 per-recording（对每条记录各发一次命令）、global（在 per-recording 阶段之后统一发一次）与 late（per-recording，但要读跨记录模型，所以排在 global 之后）。产物路径中 `R` 代表 `recordings/RECORDING_ID`，`S` 代表主分选器名；完整冻结后产物锁存于 `derivatives/bundle_lock.json`，标准药理学范式输出到 `derivatives/recipes/<recipe>/`。

| # | 阶段 | 作用域 | 默认 | 底层命令 | 主要产物（相对 `DERIVATIVES`） |
|---|---|---|---|---|---|
| 1 | `qc` | per-recording | ✓ | `qc` | `R/qc/` |
| 2 | `scan-artifacts` | per-recording | ✓ | `scan-artifacts` | `R/artifacts/` |
| 3 | `vendor-mua` | per-recording | ✓ | `vendor-mua` | `R/vendor_mua/` |
| 3a | `drift-audit` | per-recording | ✓ | `drift-audit` | `R/drift_audit/` |
| 4 | `lfp` | per-recording | ✓ | `lfp` | `R/lfp/` |
| 4a | `lfp-pac` | per-recording | opt-in | `lfp-pac` | `R/lfp_pac/`（仅通过 LFP 资格门的记录） |
| 5 | `prepare` | per-recording | ✓ | `prepare` | `R/prepared_ap/` |
| 6 | `sort-prepared` | per-recording | ✓ | `sort-prepared` | `R/spikes/S/sorting/` |
| 7 | `sort-comparisons` | per-recording | 可选 | `sort-prepared --sorter <name>` | `R/spikes/<name>/sorting/` |
| 8 | `compare-sorters` | per-recording | 可选 | `compare-sorters` | `R/sorter_comparison/` |
| 9 | `postprocess` | per-recording | ✓ | `postprocess` | `R/spikes/S/sua/` |
| 10 | `export-waveform-review` | global | ✓（人工审核，必经） | `export-waveform-review` | `group/S/waveform_review/` |
| 11 | `cluster-waveforms-group` | global | ✓ | `cluster-waveforms-group` | `group/S/waveform_clustering/` |
| 12 | `unit-features` | per-recording | ✓ | `unit-features` | `R/spikes/S/features/` |
| 13 | `cluster-baseline-activity` | global | opt-in | `cluster-baseline-activity` | `group/S/baseline_activity_clustering/` |
| 14 | `cluster-hierarchical-taxonomy` | global | opt-in | `cluster-hierarchical-taxonomy` | `group/S/hierarchical_taxonomy/` |
| 15 | `network` | per-recording | ✓ | `network` | `R/spikes/S/network/` |
| 15a | `spike-field` | per-recording | opt-in | `spike-field` | `R/spikes/S/spike_field/`（仅通过 LFP 资格门的记录） |
| 16 | `array-waveform-map` | per-recording | ✓ | `array-waveform-map` | `R/spikes/S/array_waveform_map/` |
| 17 | `sua-cluster-downstream` | global | opt-in | `sua-cluster-downstream` | `group/S/cluster_downstream/` |
| 18 | `phenotype-signatures` | global | opt-in | `phenotype-signatures` | `group/S/phenotype_signatures/` |
| 19 | `sua-detailed` | late | opt-in | `analyze_sua_detailed.py` + `plot_sua_detailed.py` | `R/spikes/S/sua_detailed/` |
| 20 | `summary-figures` | late | opt-in | `plot_summary.py` | `R/spikes/S/summary_figures/` |

每个阶段目录里都有一份同名的 `run_manifest.json`。

驱动自身的参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--recordings` / `--events` | 必填 | 校验过的元数据表 |
| `--config` | `configs/default.yaml` | 生产运行应显式指向审阅过的配置 |
| `--output-root` | `derivatives` | 全部产物的根 |
| `--stages` | `DEFAULT_STAGES` | 逗号分隔；未知阶段名直接报错并列出全表 |
| `--quality-tiers` | `SUA_strict,SUA_lenient` | 传给 `unit-features` 与 `array-waveform-map` |
| `--baseline-label` | 无 | 缺省时可由 signature plan 的 `baseline_label` 提供 |
| `--label-column` | `phase` | 事件表里的标签列名 |
| `--primary-cluster-view` / `--network-cluster-view` | `none` | 下游视角，必须显式指定 |
| `--signature-plan` | 无 | 选中 `phenotype-signatures` 时必填 |
| `--python` | 当前解释器 | 生成命令时使用的解释器 |
| `--pulses` | 无 | 可选刺激脉冲表（透传至 `scan-artifacts` / `vendor-mua` / `drift-audit` / `prepare` / `postprocess` 等阶段） |
| `--sorter` | 配置值 | 覆盖主分选器名称（如 `mountainsort5`） |
| `--skip-completed` | 关 | 跳过已完成且输入与配置均新鲜的单记录阶段 |
| `--clean-prepared-on-the-fly` | 关 | 单记录 `postprocess` 完成后立即回收其 `prepared_ap/recording.dat` 缓存 |
| `--ignore-manual-curation` | 关 | 显式跳过必经的人工审核，使用自动质量层；写入各阶段 manifest |
| `--discard-manual-review` | 关 | 允许在已有完成审核时重跑 `sort-prepared` / `postprocess`（审核需重做） |
| `--allow-stale-upstream` | 关 | 越过上游新鲜度检查；写入 `run_provenance.json` |
| `--version` | — | 打印管线版本 |
| `--execute` | 关 | 不加则只打印命令 |

CLI（`axonflow <command>` / `mea <command>` / `python -m maxone_mea.cli <command>`）提供 **9 条高层项目命令**（`init`、`doctor`、`precheck`、`upstream`、`resume`、`analyze`、`status`、`report`、`clean`）以及 **24 条底层阶段/工具命令**（合计 33 个子命令）。除阶段注册表中的命令以外，以下底层命令用于显式手动调用：

| 命令 | 用途 | 关键参数 |
|---|---|---|
| `validate` | 校验记录/事件契约与生物学重复标识 | `--recordings` `--events` `--output-dir` |
| `inventory` | 审计 H5 结构并生成文件名派生的灌流区间 | `--input-glob` `--output-dir` `--hash-mode` |
| `sort` | 直接从 H5 分选（含 `--duration-s` / `--max-channels` 两个仅供冒烟测试的开关） | `--recording` `--channel-qc` `--bad-intervals` `--sorter` |
| `group-summary` | 按声明的实验单位聚合端点 | `--features` `--mua-rates` `--network-summary` `--analysis-plan` |
| `apply-waveform-curation` | 应用人工审核；**驱动永不调用** | `--derivatives` `--browser-csv` 或 `--numbers-file`（后者需 `--review-fingerprint`）；可选 `--recording-id` `--sorter` `--review-dir` |
| `score-phenotype-signature` | 把冻结的疾病轴套用到独立验证队列 | `--phenotype-matrix` `--model` `--signature-plan` |

几乎所有命令都接受 `--config` / `-c`，缺省指向包内打包的 `bundled_configs/default.yaml`（仓库根目录对应 `configs/default.yaml`）。

---

# 附录 B　重要默认值

以下数值取自 `configs/default.yaml`（与包内 `src/maxone_mea/bundled_configs/default.yaml` 逐字节一致）。`maxwell_pharmacology.yaml` 通过 `extends: default.yaml` 继承并覆盖其中少数几项，覆盖值在最后一张表里单列。**这些是政策起点，不是普适生物学真理**；改动任何一项都要写进方法学。

| 配置块 | 键 | 默认值 |
|---|---|---|
| `project` | `random_seed` / `hash_mode` | `20260715` / `fast` |
| `input` | `reader` / `reader_kwargs` | `auto` / `{}` |
| `events` | `transition_exclude_before_s` / `after_s` | `1.0` / `1.0` |
| `qc` | `chunk_duration_s` / `n_uniform_chunks` | `0.5` / `12` |
| `qc` | `adc_min_count` / `adc_max_count` | `null` / `null` |
| `qc` | `noisy` / `dead_log_rms_robust_z`、`flat_fraction_max`、`saturation_fraction_max` | `6.0` / `-6.0`、`0.98`、`0.0001` |
| `artifact_scan` | `scan_chunk_duration_s` / `metric_bin_s` / `channel_count` | `5.0` / `0.01` / `96` |
| `artifact_scan` | `voltage_threshold_sigma` / `channel_occupancy_threshold` | `10.0` / `0.25` |
| `artifact_scan` | `common_median_threshold_sigma` / `saturation_occupancy_threshold` | `12.0` / `0.10` |
| `artifact_scan` | `hard_mask_candidate_reasons`；`merge_gap_s` / `pad_before_s` / `pad_after_s` | `[saturation, flat_top_clipping]`；`0.05` / `0.01` / `0.02` |
| `preprocessing` | `freq_min_hz` / `freq_max_hz`；`common_reference` / `_scope` | `300.0` / `6000.0`；`median` / `global` |
| `preprocessing` | `silence_artifacts` / `silence_mode`；`kilosort_native_preprocessing` / `center_before_native_sorter` | `true` / `zeros`；`true` / `true` |
| `sorting` | `primary_sorter` / `comparison_sorters` | `kilosort4` / `[mountainsort5, spykingcircus2]` |
| `sorting` | `n_jobs` / `chunk_duration`（底层数学线程由环境变量 `MEA_NATIVE_THREADS` 控制） | `8` / `5s` |
| `sorting.kilosort4` | `nblocks` / `do_correction` / `do_CAR` / `highpass_cutoff` / `nearest_chans` / `whitening_range` / `max_channel_distance` | `1` / `false` / `true` / `300` / `16` / `64` / `70` |
| `postprocessing` | `sparsity_radius_um` / `sparsity_spikes_per_unit` / `random_spikes_per_unit` | `70.0` / `100` / `500` |
| `postprocessing` | `waveform_ms_before` / `_after`；`principal_components_n_components` / `mode` | `1.0` / `2.0`；`3` / `by_channel_local` |
| `postprocessing.duplicate_detection` | `template_similarity_min` / `coincidence_fraction_min` / `coincidence_tolerance_ms` | `0.95` / `0.50` / `0.2` |

curation 三层（`_rule_failures` 只对配置里出现的规则做判定，缺失的增强指标绝不静默通过）：

| 规则 | `lenient` | `strict` | `enhanced_strict` |
|---|---|---|---|
| `num_spikes_min` | 100 | 500 | 500 |
| `snr_min` | 3.0 | 5.0 | 5.0 |
| `isi_violations_ratio_max` | 0.5 | 0.1 | 0.1 |
| `amplitude_cutoff_max` | — | 0.15 | 0.15 |
| `amplitude_cv_range_max` | — | — | 0.50 |
| `presence_ratio_min` | — | — | 0.80 |
| `drift_ptp_max` | — | — | 50.0 |
| `isolation_distance_min` | — | — | 20.0 |
| `l_ratio_max` | — | — | 0.20 |
| `nn_hit_rate_min` / `nn_miss_rate_max` | — | — | 0.90 / 0.10 |

对应的层标签依次是 `SUA_strict`、`SUA_lenient`、`multi_unit_or_noise`，增强层单独写在 `quality_tier_enhanced` 列，取值 `SUA_high_confidence_sensitivity` 或 `not_high_confidence`。

| 配置块 | 键 | 默认值 |
|---|---|---|
| `features` | `burst_isi_s` / `min_spikes_for_isi` | `0.1` / `5` |
| `array_waveform_map` | `min_spikes_per_channel` / `max_spikes_per_channel` | `100` / `24` |
| `array_waveform_map` | `glyph_width_um` / `glyph_height_um` / `colormap` / `dpi` | `125.0` / `86.0` / `viridis` / `300` |
| `waveform_clustering` | `waveform_upsample_factor` / `primary_feature_set` | `10` / `shape_plus_waveform_pca` |
| `waveform_clustering` | `max_clusters` / `min_units_per_candidate_cluster` / `min_cluster_fraction` | `6` / `10` / `0.05` |
| `waveform_clustering` | `minimum_assignment_probability` / `minimum_silhouette` / `minimum_bic_improvement_vs_k1` | `0.80` / `0.25` / `10.0` |
| `waveform_clustering` | `minimum_subsample_ari` / `leave_one_group_out_ari` / `method_agreement_ari` | `0.80` / `0.75` / `0.75` |
| `waveform_clustering` | `minimum_groups_per_cluster` / `maximum_single_group_fraction` / `minimum_assigned_fraction` | `2` / `0.80` / `0.80` |
| `waveform_clustering` | `scaler` / `bootstrap_repeats` / `run_hdbscan` / `hdbscan_min_samples` | `robust` / `100` / `true` / `5` |
| `baseline_activity_clustering` | `min_baseline_spikes` / `min_gap_safe_isi_pairs` / `min_burst_spikes` | `100` / `50` / `3` |
| `baseline_activity_clustering` | `baseline_stationarity_windows` / `max_clusters`；其余门控阈值 | `4` / `5`；与 `waveform_clustering` 同名键一致 |
| `activity_patterns` | `rate_floor_hz` / `response_threshold_abs_log2fc` / `recovery_tolerance_abs_log2fc` | `0.001` / `0.5` / `0.5` |
| `activity_patterns` | `baseline_silent_spike_max` / `minimum_total_phase_spikes` / `credible_interval_level` | `4` / `15` / `0.95` |
| `cluster_downstream` | `permutations` / `minimum_trajectory_bin_coverage` / `network_view` | `2000` / `0.80` / `none` |
| `group` | `inference_unit` / `minimum_n_for_test` | `auto` / `6` |
| `phenotype_signatures` | `feature_missing_fraction_max` / `fdr_alpha` | `0.20` / `0.10` |
| `phenotype_signatures` | `minimum_inference_units_per_group` / `training_units_per_group` | `4` / `6` |
| `phenotype_signatures` | `maximum_healthy_effect_fraction` / `minimum_reversal_fraction` | `0.50` / `0.50` |
| `phenotype_signatures` | `outer_cv_folds` / `inner_cv_folds` / `off_axis_weight` | `5` / `4` / `0.25` |
| `network` | `bin_s` / `burst_threshold_scope` / `burst_threshold_mad` | `0.05` / `recording` / `6.0` |
| `network` | `burst_min_duration_s` / `burst_merge_gap_s` / `burst_min_participants` | `0.1` / `0.1` / `3` |
| `network` | `sttc_node_scope` / `sttc_dt_s` / `sttc_min_spikes` | `recording` / `0.01` / `20` |
| `network` | `max_pairs` / `descriptive_edge_threshold` | `500000` / `0.05` |
| `lfp` | `enforce_eligibility` / `max_hardware_hpf_hz` | `true` / `5.0` |
| `lfp` | `freq_min_hz` / `freq_max_hz` / `target_fs_hz` | `0.5` / `300.0` / `1000.0` |
| `lfp` | `filter_margin_ms` / `psd_chunk_s` / `welch_segment_s` / `welch_overlap` | `2000.0` / `60.0` / `4.0` / `0.5` |
| `lfp.coherence` | `enabled` / `min_segments`；`waveform_review.primary_tiers` / `max_spikes_per_unit` | `false` / `5`；`[SUA_strict, SUA_lenient]` / `500` |

`maxwell_pharmacology.yaml` 相对默认值的覆盖：

| 键 | 覆盖值 | 为什么 |
|---|---|---|
| `input.reader` | `maxwell` | 不再依赖自动探测 |
| `qc.adc_min_count` / `adc_max_count` | `0` / `1023` | MaxOne 的经验证原生计数轨；缺了它 `scan-artifacts` 会拒绝运行 |
| `artifact_scan.adc_min_count` / `adc_max_count` | `0` / `1023` | 同上 |
| `events.transition_exclude_before_s` / `after_s` | `10.0` / `60.0` | 灌流切换的实际影响远长于 1 s |
| `events.duration_tolerance_s` | `90.0` | 相位表与 H5 时长的允许偏差 |
| `sorting.kilosort4.do_correction` | `false` | 固定的离体组织不需要探针运动校正 |

---

# 附录 C　核心术语与公式

| 术语 | 定义 | 详见 |
|---|---|---|
| **MUA** | 多单元活动。这里特指 MaxLab 在线阈值穿越检测，按电极统计，分母是扣除掩膜后的有效时长。它测的是"这个电极附近有多少放电"，永远不能改称 SUA。 | 第 9 章 |
| **SUA** | 单单元活动。经全时程分选、波形后处理与质量分层之后被标记为 `SUA_strict` 或 `SUA_lenient` 的单元。层标签是政策判定，不是真值。 | 第 10–11 章 |
| **quality tier 三层** | `SUA_strict`（全部严格规则通过）、`SUA_lenient`（严格不过但宽松通过）、`multi_unit_or_noise`（宽松也不过）。另有一条正交的高置信敏感性层 `SUA_high_confidence_sensitivity` 单独存在 `quality_tier_enhanced` 列，用于确认结论不依赖分层阈值，而**不是**用来替换主分层——否则药理性沉默会被静默筛掉。 | 第 11 章 |
| **hard mask 与 candidate** | 伪迹扫描产出两类东西：候选 bin（`artifact_candidate_bins.parquet`，全部诊断信息）与硬掩膜（`bad_intervals.parquet`，真正被扣掉的时间）。只有配置在 `hard_mask_candidate_reasons` 里的理由，加上审阅过的条件过渡缓冲，才会进硬掩膜。同步的非饱和事件默认留在候选里，因为它们可能就是网络爆发。 | 第 8 章 |
| **good time（有效时长）** | 一个事件窗口减去与之相交的硬掩膜之后剩下的总时长，在表里通常是 `valid_duration_s`。它是**每一个**速率的分母：MUA 速率、条件放电率、PSTH 的每个 bin、STTC 的 T、网络爆发时长。 | 第 4.2、13 章 |
| **STTC** | Spike Time Tiling Coefficient。定义 T_A 为 A 的所有 spike 各自 ±dt 窗口取并集后占有效时长的比例，P_A 为 A 的 spike 中落在 B 某个 spike ±dt 内的比例，则 `STTC = 0.5·[(P_A−T_B)/(1−P_A·T_B) + (P_B−T_A)/(1−P_B·T_A)]`。管线按掩膜切出的每段区间独立累加分子、用总有效时长做分母。 | 第 20 章 |
| **burst（单元内爆发）** | 由 ISI 定义的单元级指标：`burst_isi_fraction` 是该单元 ISI 中不超过 `features.burst_isi_s`（默认 0.1 s）的比例。它是一个连续特征，不是事件检测。 | 第 13、17 章 |
| **network burst（网络爆发）** | 群体层面的事件：spike 按 `bin_s`（0.05 s）分箱得到群体计数，阈值取 `median + burst_threshold_mad × max(1.4826·MAD, 1)`，超过阈值且时长至少 `burst_min_duration_s`、参与节点至少 `burst_min_participants` 的连续段即为一次网络爆发。阈值作用域固定在录制级，条件之间才可比。 | 第 20 章 |
| **W / A / P / E 四视图** | 描述同一个单元的四个独立视角：W = 波形形态（`waveform_cluster`，相位无关）、A = 基线活动动力学（`baseline_activity_cluster`，只用声明的基线）、P = 药效学反应模式（`activity_pattern`，基线/给药/恢复轨迹）、E = 诱发反应（`evoked_response_cluster`，需要声明的刺激窗）。P 被标记为 `post_treatment_response_descriptor`，禁止进入疾病轴训练。 | 第 14、19 章 |
| **inference unit（推断单位）** | 真正进入统计检验的行。`group.inference_unit: auto` 表示：若检测到同一 `subject_id` 贡献多个实验单位，就自动聚合到 `subject_id`，否则保留 `experimental_unit_id`。表里由 `inference_unit_id` 与 `inference_unit_type` 两列明确记录。单元、电极、时间窗都不是推断单位。 | 第 2、23 章 |
| **disease axis（疾病轴）** | 只用健康/疾病的**基线行**训练的 elastic-net 逻辑回归方向。采用按 `subject_id` 分组的嵌套分层交叉验证、折内中位数填补与稳健缩放、bootstrap AUC 区间、标签置换检验与外折系数稳定性。模型冻结成 `disease_signature_model.json`，干预行只做投影，不重新拟合。 | 第 24 章 |
| **rescue score（表型挽救分）** | 冻结模型给出疾病概率 S 后，`rescue = (疾病基线 S 中位数 − 干预 S) / (疾病基线 S 中位数 − 健康基线 S 中位数)`。接近 0 表示无挽救，接近 1 表示移动到健康基线位置。 | 第 24 章 |
| **off-axis（离轴距离）** | 样本相对健康质心的位移中，垂直于疾病轴方向的分量的均方根。它回答"这个干预是把表型拉回健康，还是推到了另一个同样不正常的地方"。探索性排名用 `rescue − off_axis_weight × off_axis_excess`（权重默认 0.25），但这仍不是命中判定。 | 第 24 章 |
| **output_class** | LFP 分支给每一行产物打的标签：通过资格门时是 `standard_lfp`，在 300 Hz 硬件高通记录上关闭 `enforce_eligibility` 强行计算时是 `300hz_hpf_residual`。残差不得被改叫 delta/theta。 | 第 21 章 |
| **review fingerprint（审核页指纹）** | 一次波形审核导出内容的 SHA-256 前 12 位。分选一变，单元 id 的含义就变了，所以浏览器存储命名空间、导出的 CSV 与 `apply-waveform-curation` 的校验都以它为键，防止把一张页面的决定误用到另一次分选的单元上。用 `--numbers-file` 时必须显式提供它。 | 第 12 章 |

---

# 附录 D　决策速查表

| 如果你遇到 | 先看哪里，做什么 |
|---|---|
| 不确定这次记录能不能做 LFP | 第 21 章。先跑 `audit_maxwell_recording.py` 读硬件 HPF；≈1 Hz 才做标准 LFP，300 Hz 记录跑 `lfp` 只会得到一份资格报告，这就是正确结果 |
| `scan-artifacts` 一上来就报 ADC 轨未配置 | 第 26.2 节。填入经过验证的原生计数轨（MaxOne 为 `0`/`1023`），或把 `saturation` 从 `hard_mask_candidate_reasons` 中移除——两者必居其一，不要绕过 |
| 导入 CLI 就报 `Choice is not subscriptable` | 第 27.4 节。这是宿主机 typer/click 版本问题，改用管线自带的 pinned 环境即可 |
| 好通道数远低于预期 | 第 7 章。先看 `channel_qc.parquet` 的排除理由分布（dead / noisy / flat），再决定是重新路由还是接受；不要靠放宽阈值把通道"救"回来 |
| 掩膜比例很高 | 第 8 章。查 `artifact_candidate_bins.parquet` 的理由列：如果主要是同步非饱和事件，那多半是网络爆发，不该进硬掩膜 |
| 磁盘要满了 | 第 27.5 节。只清 `prepared_ap/recording.dat`，先 dry-run 看清单，删除需 `--apply` 加 `--confirm-root`，硬链接数 > 1 时不得声称回收了全部空间 |
| 分选跑完但 `postprocess` 失败 | 第 27.3 节。保留 `sorting/`，只重跑 `postprocess`；不要重跑上游 QC |
| `prepared_ap/recording.dat` 被删了但还要做波形 | 第 27.3 节。用 `prepare` 重建即可，输入与配置未变时下游一律不用重跑 |
| 改了 `events.csv` | 第 27.3 节。作废事件对齐的特征、network 汇总、下游与全部图；`sorting` 在原始数据与预处理未变时可以保留 |
| 改了 curation 阈值 | 第 27.3 节。质量层在 `postprocess` 里赋值，所以必须从 `postprocess` 重跑；如果只是换 `--quality-tiers`，从 `unit-features` 重跑即可 |
| 人工删了一批单元，但组级波形模型没变 | 第 12、26.4 节。`cluster-waveforms-group` 直读 `putative_waveform_classes.parquet`，必须由驱动把 `--manual-decisions` 传给它；把它和 `unit-features` 放进同一次调用 |
| 波形聚类报了 k=1 | 第 15、16 章。这是有效结论，按"一个连续谱"报告；不要靠换特征集或放宽门控去换一个 k>1 |
| 第二轮只想跑下游，但担心它拿不到上游产物 | 第 3.4、26.5 节。下游输入按磁盘工件解析，dry-run 打印的 `# input ...` 行会写明 freshly produced / picked up existing / absent，照着读即可 |
| 想按组间差异挑主视角 | 第 14、19、28.4 节。不要这样做。视角必须预先指定，其余视角作为次要结果一并报告；`auto` 被代码显式拒绝 |
| 网络密度在给药后"下降"了 | 第 20 章。先确认 `sttc_node_scope` 是 `recording`：节点全集固定，密度的分母才不随条件变化 |
| 洗脱期看起来恢复了 | 第 18、28.4 节。检查过渡掩膜是否可见、恢复容差取了多少、敏感性表怎么说；慢速 rundown 与真实恢复在单臂设计里无法区分 |
| 审稿人问 n 是多少 | 第 2、23、28.4 节。回答动物/供体数，切片与单元数放在括号里；单记录研究写"descriptive" |
| 要在独立队列上验证疾病轴 | 第 24 章。用 `score-phenotype-signature` 加载冻结的 `disease_signature_model.json`，**不重新拟合**，并预先声明成功标准 |
| 准备报告完成 | 第 27.1、28.3 节。逐项核对完成检查清单，确认所有 manifest、源数据表与图都在，并明确陈述 LFP 资格状态 |
| 要把两批结果合并 | 第 27.3 节。合并前对比两边 manifest 的 `config` 与 `packages`；事件表、掩膜、分选器版本或 curation 政策不同的结果一律不得静默合并 |
