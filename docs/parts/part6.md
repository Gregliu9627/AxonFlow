# 20　STTC、网络爆发与固定节点全集

到这一步为止，你手上已经有了带质量分层的单元、带 `time_is_good` 标记的 spike 表和审阅过的事件窗。网络分析要回答的问题变了：不再是"这个单元放了多少"，而是"这些单元之间的时间关系有没有变"。这个问题比听上去更容易被自己骗——因为几乎所有同步性指标都同时受放电率、记录时长、参与统计的单元数量三件事影响，而药物恰好会同时改变这三件事。本章讲的就是管线用哪些结构性约束把这三条污染路径堵住。

> **为什么"网络密度下降了"这句话可能什么都没测到？**  
> 图论密度的分母是 n(n−1)/2。如果参与统计的节点集合随条件变化——药物让一半单元低于 spike 门槛而被踢出图——分母跟着变，密度的变化就同时包含了"连接变了"和"谁在图里变了"两件事，而这两件事在同一个数字里无法分离。管线用 `sttc_node_scope: recording` 把节点全集钉死在录制级：每个条件都用同一批节点，spike 太少的对留成显式 NaN 而不是 0，也不是删行。

## 20.1 为什么用 STTC 而不是相关系数

Spike Time Tiling Coefficient 测量的是：两个 spike 序列在 ±dt 内的相互重合，超出各自放电率单独造成的偶然重合之后还剩多少。看起来更省事的替代方案是把 spike 分箱成计数序列再算 Pearson 相关，但那条路上有四个坑，而且它们都朝同一个方向偏。

第一，bin 宽度是隐式的同步定义，却从不出现在结果里。第二，分箱在稀疏序列上会让绝大多数 bin 是 0，相关系数被"共同的沉默"主导——两个几乎不放电的单元可以有很高的相关系数。第三，bin 边界会把相隔 1 ms 的两个 spike 判成完全不同步，只因为它们落在了边的两侧。第四，binned correlation 对放电率有强依赖：药物压低放电率本身就会改变相关系数的分布，即使耦合结构没动。

STTC 的做法是给出一个解析的期望基线。对每个序列定义 T_A：所有 spike 各自 ±dt 的时间窗**取并集**后占总有效时长的比例，也就是"随便扔一个 spike 进来，有多大概率落在 A 的某个 spike 附近"。再定义 P_A：A 的 spike 里有多大比例落在 B 的某个 spike 的 ±dt 内。管线按 Cutts & Eglen 2014 的定义实现对称平均：

```
STTC = 0.5 * [ (P_A − T_B) / (1 − P_A·T_B) + (P_B − T_A) / (1 − P_B·T_A) ]
```

分子把偶然重合减掉，分母把取值归一到 [−1, 1]。这个实现已经用一个独立的暴力实现在 500 组随机数据上逐例对照过，数值完全一致，可以在方法学里写"经对照验证"。

必须由你决定的是 `sttc_dt_s`（默认 0.01 s）。dt 就是你对"同步"这个词的操作性定义：10 ms 大致对应单突触延迟与共同输入的时间尺度；如果你关心的是 network burst 内部的共同参与，25–50 ms 更合适。无论选哪个，它必须在所有条件、所有记录之间保持一致，并且写进正文——`sttc_edges.parquet` 里的 `dt_s` 列就是为此存在的。

## 20.2 掩膜感知的 STTC 怎么算

T 的计算有两个容易被忽略的边界问题，而两个都会让 STTC 偏高。

第一个是录制边界。一个 spike 出现在有效区间开头 2 ms 处、dt 是 10 ms，它的窗口有 8 ms 落在区间之外。若不裁剪，T 的分子被高估，或者更糟——直接用 `2·dt·N` 当分子，那样重叠的窗口还会被重复计数。`_merged_window_length` 把每个窗口 clip 到 `[start, stop)`，再把重叠窗口合并成并集后求总长。

第二个是掩膜。有效区间来自 `subtract_bad_intervals`，一次饱和或灌流伪迹会把一个条件切成若干互不相连的段。管线在每段内部独立地统计 spike、独立地算窗口并集，然后把分子在各段累加，分母用 `total_interval_duration`——掩膜时间在分母里已经被扣掉。P 的累加是按每段的 spike 数加权求和后再除以总 spike 数，等价于在拼接后的有效时间上算比例。

关键在于**不跨掩膜缝合**：一个 spike 在掩膜前 1 ms、另一个在掩膜后 1 ms，它们不在同一段里，永远不会被算成同步。两条常见的错误做法各自会产生一种可预测的假象：删掉掩膜段的 spike 但仍用原始时长做分母，T 被系统性低估，所有 STTC 一起抬高；把掩膜两侧的时间物理拼接，跨缝的假同步会同时出现在所有电极对上，在图上看起来就像"药物增强了全局同步"。

每条边的行里带着足够的信息让你事后审计这一切：

| 列名 | 含义 | 审计用途 |
| --- | --- | --- |
| `dt_s` | 本次估计用的 tiling 半宽 | 确认条件间一致 |
| `valid_duration_s` | 扣掉掩膜后的总有效时长 | 条件间时长差异是否过大 |
| `source_n_spikes` / `target_n_spikes` | 该事件窗内两端的 spike 数 | 低 spike 的边是否主导了结论 |
| `estimable` | 是否既满足 spike 门槛又得到有限值 | 与 `value` 的 NaN 交叉核对 |
| `node_universe_scope` / `n_nodes_universe` | 节点全集的口径与大小 | 证明分母没随条件变 |

## 20.3 固定节点全集与密度分母

`sttc_node_scope: recording` 让节点全集在录制级一次性确定：取 `time_is_good` 的 spike，限制在该录制的任一事件窗内，按 `unit_id`（或 MUA 模式下的 `channel_id`）计数，达到 `sttc_min_spikes_total`（默认 20）的进入全集。之后每个事件都用**同一批**节点建图。

某个节点在某个条件下 spike 数低于 `sttc_min_spikes_per_event`（默认 20）时，涉及它的边仍然出现在表里，只是 `value` 是 NaN、`estimable` 是 False。这是刻意的：0 的意思是"测了，没有耦合"，NaN 的意思是"没测"。把它们混为一谈，均值就会被一批人为的零拖低。`summarize_network` 的 `mean_sttc` / `median_sttc` / `sttc_q95` / `sttc_q99` 只在有限值上计算，同时输出 `n_all_pairs`、`n_estimable_pairs` 和 `estimable_pair_fraction`——审稿人问"缺的那些去哪了"时，答案在这三列里。

两种口径的后果对比：

| | `sttc_node_scope: event` | `sttc_node_scope: recording`（默认） |
| --- | --- | --- |
| 节点集合 | 每个条件各自筛 | 全录制共用一套 |
| 密度分母 | 随条件变化 | 固定 |
| 药物压低活动时 | 弱单元被踢出图，剩下的都是强连接 | 弱单元留在图里，其边变成 NaN |
| 典型假象 | 均值上升 → "药物增强同步"；密度不变 → "网络未受影响" | 无（变化只能来自边本身） |
| 可比性 | 条件间不可比 | 条件间可比 |

密度尤其危险，因为 `density_at_descriptive_threshold` 的分母正是全集节点数决定的 n(n−1)/2。固定全集之后，"密度下降"只能来自超过阈值的边变少，这才是一句可以辩护的话。

两个附带的工程约束值得知道。`max_pairs`（默认 500000）在配对数超限时**直接报错**而不是静默抽样——1000 个节点就是 499500 对，已经贴着上限；这个报错是在提醒你先做 curation，而不是让管线偷偷替你降采样。另一个是空边表：当没有任何事件产生两个合格节点时，`compute_sttc_edges` 返回一张带完整列的空表；`summarize_network` 会把 schema 归一化，让 groupby 直接产出零个组，再由事件级回退分支为每个事件补一行 NaN 指标（`n_nodes` 为 0、`density_at_descriptive_threshold` 为 NaN），而 `n_network_bursts` 仍是真实计数。修复前这里会 KeyError 崩溃，一整批 run 因为一个全被掩膜的记录而失败；现在它给出的是"这个条件不可估"这条明确信息。

## 20.4 网络爆发阈值与参考相位

网络爆发检测把所有节点的 spike 汇到 `bin_s`（默认 0.05 s）的时间箱里，取超过阈值的连续箱。阈值是稳健统计量：

```
threshold = median(counts) + burst_threshold_mad × max(1.4826 × MAD(counts), 1.0)
```

`burst_threshold_mad` 默认 6.0。那个 `max(..., 1.0)` 的下限不是装饰：安静基线上大多数箱的计数是 0，MAD 也就是 0，阈值会退化成中位数本身，于是任何一个 spike 都构成"网络爆发"。下限把阈值至少钉在中位数加 6 个计数。

真正的科学契约在 `burst_threshold_scope: recording` 加 `burst_reference_phases`。设想反面：阈值在每个事件内部自适应标定。氯胺酮把整体活动压低一半，阈值也跟着压低一半，于是"爆发率不变"——你测的其实是相对于自身波动的相对起伏，而不是绝对的群体事件。这是彻底的循环论证。

但只把 scope 设成 recording 还不够。如果不指定参考相位，阈值会用整条记录的所有事件标定，其中包含药物相位；不同记录的药物暴露时长不同，标定基础就不同，跨记录对比再次失去可比性。所以正确的用法是把 `burst_reference_phases` 设成审阅过的基线相位标签，让阈值只在那些相位上标定。

管线在这件事上不提供静默回退，三种情况都直接报错：

| 情况 | 行为 |
| --- | --- |
| 配置了参考相位但事件表没有 `phase` 列 | ValueError |
| 配置的相位在该记录中一个都不存在 | ValueError，并列出该记录实际有哪些相位 |
| 参考区间全被掩膜，或短于一个 bin | ValueError，说明没有可用的箱 |

理由写在代码注释里：静默回退会让某一条记录的阈值标定在与同伴不同的参考上，而这种偏差在汇总表里完全看不出来。输出的 `threshold_scope` 与 `threshold_reference` 两列记录了实际用的口径（`phases:baseline_VEHICLE`、`all_recording_events` 或 `event:<id>`），这是你在方法学段落里要照抄的东西。

必须由你决定的还有两件。一是哪些相位算基线——必须是人工审阅过、无饱和无灌流伪迹的相位，因为整条记录的阈值都建立在它上面。二是 `burst_min_participants`（默认 3）：这是一个极低的门，在 SUA 很少时能防止单个单元自身的 bursting 被当成网络事件，但当活跃节点有上百个时，3 个参与者构成的"网络爆发"没有意义，应该按活跃节点数的一定比例上调。另外记一笔细节：`_time_bin_edges` 会把有效段的末尾补成一个可能短于 `bin_s` 的箱，那个箱的期望计数偏低，只会让段末的爆发更难被检出，不会制造假阳性。

## 20.5 边阈值是描述性的

`descriptive_edge_threshold`（默认 0.05）只用来画图和产出描述性图论量。管线把这件事写进了列名本身：`n_edges_at_descriptive_threshold`、`density_at_descriptive_threshold`、`transitivity_at_descriptive_threshold`、节点表的 `degree_at_descriptive_threshold`。凡是带这个后缀的列，都是"在这个约定的切割下看起来是什么样"，不是"显著连接"。

它不是显著性检验，因为管线没有做 spike-jitter surrogate、没有做置换零分布、没有做任何多重比较校正。0.05 是一个便于阅读的约定值，和 p 值毫无关系。把它当成显著性阈值来写作，是这一章最容易被审稿人抓住的地方。

因此主结论应该建立在不依赖阈值的量上：

| 不依赖阈值（可作主结论） | 依赖阈值（只作伴随描述） |
| --- | --- |
| `mean_sttc` / `median_sttc` | `n_edges_at_descriptive_threshold` |
| `sttc_q95` / `sttc_q99` | `density_at_descriptive_threshold` |
| 节点表的 `mean_incident_sttc` | `transitivity_at_descriptive_threshold` |
| 节点表的 `positive_strength` / `max_incident_sttc` | `degree_at_descriptive_threshold` |
| `estimable_pair_fraction`（覆盖度） | `n_connected_components` / `largest_component_nodes` |

如果你确实要报告阈值相关的量，最低要求是稳健性检查：改几个 `descriptive_edge_threshold` 重跑，确认结论的方向不随阈值翻转，并把这件事写进补充材料。

最后是统计层级。边级别的成对比较在几百个节点上就是 10⁴–10⁵ 量级，任何不做校正的逐边检验都会满屏显著。正确顺序是先把每个条件的网络指标聚合到实验单元（通常是脑片），再在实验单元层面做推断——和 spike 端点完全一样的规矩。

---

# 21　LFP 资格门：为什么 300 Hz 记录不能做 LFP

这一章的内容在整条管线里是最容易被当成"多此一举"的：数据里明明有低频功率，为什么不让我算 delta？答案是那些低频功率不是 LFP，而且没有任何数字处理能把它变回 LFP。管线为此设了一道会让整个 stage 直接停下来的门，并且在允许你绕过它的那条路径上，把"这不是标准 LFP"这句话写进了每一行输出。

> **为什么数字滤波救不回 300 Hz 高通下的 LFP？**  
> 硬件高通发生在 ADC 之前，它对截止频率以下的成分同时做了两件不可逆的事：按 |H(f)| 做频率依赖的幅值衰减，按 ∠H(f) 做相位扭曲。数字低通只是再乘上一个传递函数，无法把已经被压到噪声底以下的成分乘回来——真要做逆滤波，你既没有该器件实际的解析传递函数（RC 容差、温漂都不在手册里），而且放大信号的同时会把同频段的噪声一起放大。看到 1–100 Hz 有非零功率不是资格证明：有限滚降、滤波瞬态、同步 AP 波形的低频包络、共模的机械与灌流运动、饱和恢复、数值泄漏，每一个都会在那里留下能量。

## 21.1 采集时的高通是不可逆的

值得把这件事和另一件事分清楚：数字滤波之所以可逆或不可逆，取决于信息是在什么阶段丢失的。如果你存的是宽带原始数据，之后随便做多少次数字带通，原始数据都还在，换个频带重跑即可。但硬件高通是在信号进入 ADC 之前就把能量拿走了，存进硬盘的那份数据里根本没有那部分信息。这是采样阶段的信息丢失，不是处理阶段的选择。

`references/lfp-eligibility.md` 把 300 Hz 硬件高通之后的状态说得很直接：截止以下的幅值被频率依赖地衰减、相位被扭曲、原始波形无法从存储信号中辨识、数字低通无法恢复被移除的信息、没有确切模拟传递函数的逆滤波只会放大噪声。MaxLab Live 手册本身也说明 Filter 设置控制的是硬件层面的高通，推荐 300 Hz 用于动作电位、1 Hz 用于记录 LFP 之类的低频成分——也就是说，这是采集时就要做的实验决策，不是分析时的参数。

最常见的误判长这样：文件里有一路布线好的连续流、采样率 20 kHz、`spike_only=false`、`hpf=300 Hz`、没有第二路低 HPF 流。做一次短时谱审计，300 Hz 以下确实有非零值。于是有人得出"数据是宽带的"。`spike_only=false` 只证明连续电压被存下来了，完全不证明它是用低硬件高通采的。

## 21.2 资格门检查什么

`assess_lfp_eligibility` 接收三个事实——硬件 HPF、是否 spike-only、有没有连续流——返回一个状态字典，从不抛异常；把否决转成硬停止是 `require_lfp_eligibility` 和 CLI 的 `enforce_eligibility` 的事。四种状态：

| status | 触发条件 | eligible | permitted_outputs |
| --- | --- | --- | --- |
| `not_available` | `require_continuous_stream` 为真，且 spike-only 或无连续流 | False | 空 |
| `unknown` | 硬件 HPF 是 None 或非有限值 | False | 空 |
| `candidate_wideband_for_lfp` | HPF ≤ `max_hardware_hpf_hz`（默认 5.0） | True | 低频波形、Welch PSD、频带功率、频带时程、spectrogram、验证后的相干性 |
| `not_valid_for_standard_lfp` | HPF > `max_hardware_hpf_hz` | False | 300 Hz-HPF 残差审计、spike-band 功率、高频包络 |

检查顺序是有意为之：先查连续流，再查 HPF。因为"有连续流"这件事最容易被误读成资格证明，先把它排掉可以避免后面的 HPF 判断被当成次要条件。

第四种状态 `unknown` 值得单独说。头文件里没有 HPF 字段、或者字段是 NaN 时，门不会假设"MaxOne 默认大概是 1 Hz 吧"，而是拒绝并要求你回去确认采集设置。默认拒绝在这里是对的：猜错的代价是整篇文章的一个主图不成立，而确认的代价是打开一次采集记录。

`max_hardware_hpf_hz` 默认 5.0 Hz，比 MaxOne 的 ~1 Hz LFP 档留了余量，同时把 300 Hz AP 档挡在门外。`enforce_eligibility: true`（默认）时，CLI 在不合格的记录上只写 `lfp_eligibility.json` 和一份 `computed: false` 的 run manifest，然后打印拒绝原因并退出，不产出任何频带表：

```bash
PYTHONPATH=SKILL_DIR/scripts/pipeline/src \
python -m maxone_mea.cli lfp \
  --recording RECORDING.h5 \
  --recording-id RECORDING_ID \
  --events DERIVATIVES/metadata/events.csv \
  --channel-qc DERIVATIVES/recordings/RECORDING_ID/qc/channel_qc.parquet \
  --bad-intervals DERIVATIVES/recordings/RECORDING_ID/artifacts/bad_intervals.parquet \
  --output-dir DERIVATIVES/recordings/RECORDING_ID/lfp \
  --config SKILL_DIR/scripts/pipeline/configs/maxwell_pharmacology.yaml
```

## 21.3 掩膜感知的 PSD 与频带功率

合格记录上，LFP 分支产出每个条件每个通道在声明频带上的绝对功率与相对功率（相对量的分母是 `freq_min_hz`–`freq_max_hz` 的总功率）、通道中位数 PSD、频带功率时程和 spectrogram。几个参数不是随手填的：

| 参数 | 默认 | 为什么是这个值 |
| --- | --- | --- |
| `filter_margin_ms` | 2000.0 | 0.5 Hz 高通的建立时间是秒级；SpikeInterface 的 5 ms 默认余量会让每个独立滤波的窗口以边缘瞬态开头，抬高 delta 功率并在分块 spectrogram 上留下周期性缝 |
| `target_fs_hz` | 1000.0 | 谱运算前先抽取；`freq_max_hz` 必须低于重采样后的 Nyquist，否则 `build_lfp_recording` 直接报错 |
| `welch_segment_s` | 4.0 | 频率分辨率 0.25 Hz，让 1–4 Hz 的 delta 带里有足够多的频点 |
| `min_window_s` | 4.0 | 短于一个 Welch 段的窗口不足以给出稳定估计，直接丢弃 |
| `psd_chunk_s` | 60.0 | 限制单次读入的时长，长记录不至于耗尽内存 |
| `timecourse_bin_s` | 10.0 | 频带时程的时间箱 |

掩膜是通过**窗口选择**排除的。`valid_analysis_windows` 先从条件里减掉坏区间，再把每段干净时间切成不超过 `psd_chunk_s` 的窗口，短于 `min_window_s` 的丢掉；每个窗口独立做 Welch，最后按帧数加权求和。整个过程中没有任何补零。

为什么不能补零：把掩膜段填成 0 会在掩膜边界制造一个阶跃，而阶跃的功率谱按 1/f² 分布，正好把你要读的低频段整体抬高；更糟的是那些零还会进入 Welch 的常数去趋势，把每段的均值也拉偏。补零看起来省事，代价是往结论所在的频段里注入人为能量。

频带积分用梯形法，频带是半开区间 `[low, high)`。当某个频带内不足两个频点时，`band_power_from_psd` 返回 NaN 而不是用单点凑一个数——这在短窗或高抽取率下真的会发生。频带时程的处理同理：每个时间箱只用其中**最长的一段**干净区间，若那段短于一个 Welch 段，该箱的所有频带功率给 NaN，同时 `valid_duration_s` 列告诉你为什么。画时程图时必须把这一列一起看，否则一串 NaN 会被误读成"活动消失"。

spectrogram 稍有不同，值得注意：它在通道中位数信号上连续计算，之后把分析窗（±半个 `nperseg`）与任何坏区间重叠的整列置成 NaN，并在 `time_is_masked` 里标记。也就是说 PSD 是"先选窗再算"，spectrogram 是"先算再遮"，而遮的判据是窗口重叠，所以边界列不是"部分污染后保留"，而是整列丢弃。

必须由你决定的是参考方案。默认 `reference: median`、`reference_scope: global` 会移除共模的运动与灌流信号，但它同时也会移除真正的全局同步 LFP 成分——这是一个取舍，不是一个正确答案，需要按你的生物学问题来定并写进方法学。频带边界同样必须显式声明，并且一路跟着结果走。

## 21.4 残差审计与它的标记

`enforce_eligibility: false` 是唯一让不合格记录产出谱结果的开关，它存在的唯一正当用途是探索性审计："我想看看这条 300 Hz 记录的低频残差长什么样"。这时 CLI 把 `output_class` 设成 `300hz_hpf_residual`（合格时是 `standard_lfp`），并把它**逐行**写进每一张输出表：`lfp_channel_band_power`、`lfp_condition_psd`、`lfp_band_power_timecourse`、`lfp_coherence`，以及 `lfp_spectrogram.npz` 里的一个同名数组。

为什么必须逐行而不是只写一份 sidecar JSON？想一个具体的失效路径：某人做了一次残差审计，把 `lfp_channel_band_power.parquet` 复制到汇总目录里；`lfp_eligibility.json` 留在原目录没跟过去。半年后另一个人用 pandas 读这张表，看到 `delta_relative` 列，把它当成标准 delta 相对功率喂进疾病轴的特征矩阵。整条链路上没有任何一步会报错，最终图里那个"疾病组 delta 升高"的效应，实际上是 300 Hz 高通残差的差异。行内标记跟着数据走，sidecar 不会。

下游还有一道硬门：`signatures._aggregate_lfp` 一旦在表里发现任何非 `standard_lfp` 的 `output_class` 值，抛 ValueError 并说明"300 Hz-HPF 残差审计输出不得进入表型特征"。这是异常，不是警告——警告会被日志淹没。

命名规范同样是契约的一部分。这类输出应当叫 `300-Hz-HPF residual`、`spike-band envelope` 或 `common-mode residual`，不能叫 delta / theta / alpha / beta / low-gamma。图注、坐标轴标签、表格列的解释全都适用这条规则。

## 21.5 相干性为什么默认关闭

第一个理由是纯数学的：由单段 Welch 估计出的 magnitude-squared coherence 对任意两个信号恒等于 1.0，因为 |P_xy|²/(P_xx·P_yy) 在单段时分子分母代数上相等。于是"把一个事件切成段长的窗口、逐窗算相干、再平均幅值"这条看起来自然的路径，会得到处处完美耦合的结果——而且它对掩膜多、有效段短的记录最严重，也就是最差的数据看起来耦合最强。

`compute_lfp_coherence` 的做法是把一个事件所有有效窗口的自谱与互谱按各窗贡献的段数加权累加，最后**一次性**从池化后的谱形成相干。池化段数低于 `min_segments`（默认 5）的事件，整行 `mean_coherence` 给 NaN、`estimable` 为 False，但 `n_welch_segments` 保留原值——这样你能分辨"段太少所以没估"和"确实耦合弱"。

第二个理由是方法学的：相干性对参考方案异常敏感。全局中位数参考会把共模成分抽走，使真实的全局同步被低估；完全不做参考，共模伪迹又会让几乎所有通道对的相干接近 1。所以默认 `enabled: false`，要求你先针对自己的生物学问题验证参考与伪迹策略，再打开它。

还有一个实现细节需要如实知道：通道子集是在 `recording.channel_ids` 这个列表上按 `np.linspace` 等间距取的（`channel_count` 默认 32），而通道 ID 的顺序不保证等于几何顺序。如果你需要的是空间上分散的子集，必须自己按 `x_um`/`y_um` 挑通道并核对，不能假定默认子集是空间均匀的。`max_pairs` 默认 2000，超限报错而非降采样。

若你决定报告相干性，最低要求是同时报告 `n_welch_segments`、参考方案，以及每个频带各自的估计——把所有频带混成一个数字会掩盖最有信息量的部分。

---

## 21.6 相位分辨的耦合：PAC 与 spike-field 锁相

两个 opt-in 阶段 `lfp-pac` 和 `spike-field` 都排在同一道资格门之后：300 Hz 高通的记录只会得到一份 `lfp_eligibility.json`，什么都不算，因为它们需要的慢波相位在放大器处就被去掉了。

**`lfp-pac`** 计算 Tort 调制指数（MI）。做法是把快频带的包络幅值按慢频带相位分成 18 个箱，得到"幅值–相位剖面"，MI 就是这个剖面偏离均匀分布的 KL 散度。管线同时输出剖面本身和幅值加权的偏好相位——只看 MI 会漏掉"耦合强度不变、但快活动从波峰挪到了波谷"这类变化。剖面在一个事件的所有无掩膜窗口上累加后只算一次 MI，从不跨越掩膜间隙，每个滤波窗口两端各裁掉 `edge_trim_s`。零分布是在每个窗口内对幅值包络做循环移位：两路信号各自的频谱不变，只破坏它们的对齐。

**`spike-field`** 计算每个人工审核过的单元对各频带相位的锁定：PPC（Vinck 2010，对放电数无偏）、平均合成向量长度、偏好相位、Rayleigh 筛查、相位直方图，以及把场相位相对放电序列循环移位得到的零分布。有两条规则写死在实现里：

- **场相位不取单元自己的电极。** 尖峰会漏进记录它的那个电极的低频信号，在每个频带都"制造"出锁相。每个单元配对的是距其主电极 `min_field_distance_um` 到 `max_field_distance_um` 之间最近的合格通道；范围内没有通道的单元如实报告为不可估计。
- **跨条件比较用 `ppc_equal_n`。** 给药会改变放电率；PPC 的方差和合成向量长度的偏差都随放电数变化，所以每个单元按它在各事件中的最小放电数重采样后再比较。

解读时还要记住：相位约定是 0° = 带通后参考过的 LFP 的波峰、180° = 波谷，参考方式和极性决定了什么叫"波峰"；非正弦的慢波自带谐波，会被算成 PAC，下结论前先看相位剖面和 PSD；Rayleigh 检验把放电当作相互独立，爆发放电违反这一点，所以它只是筛查，替代数据的 p 才是检验；通道和单元都不是生物学重复，按通道/按单元的表是描述性的。

# 22　空间波形图与阵列几何的边界

HD-MEA 最诱人的地方是它有坐标。26400 个电极、17.5 µm 间距，看上去像一张显微图。这一章讲两件事：怎么把"每个位置上记到了什么"如实画出来，以及为什么这张图上的坐标不能被当成解剖坐标。

> **为什么"图上左边比右边活跃"不能写成"L5 比 L2/3 活跃"？**  
> 脑片贴到 MEA 上会受滤网压迫、局部拉伸、旋转、平移、非线性变形和组织边缘折叠。这些形变里只有旋转和平移是刚性的，剩下的都不是——也就是说，即使你拍了脑片图像，压迫造成的非刚性形变带来的解剖误差也可能超过疾病效应本身。电极坐标是芯片坐标，不是皮层坐标；两者之间的映射在每一张脑片上都不一样，而且不可复现。

## 22.1 每个电极记录到了什么

`array-waveform-map` 这张图回答的问题不是"哪里放电多"（那是 rate map），而是"这个位置上的电极记到的波形长什么样"。它把一个代表性波形 glyph 画在每个有贡献的电极位置上，形成两块独立的面板。

进入这张图的数据要过四道门：spike 必须 `time_is_good` 且 `channel_is_good` 为真、必须落在 `--window-label` 指定的已审阅事件窗内、必须在扣掉 `bad_intervals` 之后的干净时间里；电极必须在 `channel_qc` 里 `is_good` 为真且有非空的 `x_um`/`y_um`。窗口如果被完全掩膜，函数直接报错而不是画一张空图。

两个采样参数决定了每个 glyph 代表多少数据。`min_spikes_per_channel`（默认 100）以下的电极不参与平均——十几次阈值穿越定义不出一个形状。`max_spikes_per_channel`（默认 24）是每个电极实际取用的 snippet 数，而且是用 `np.linspace` 在整个窗口上均匀取，不是取前 24 个：一个药理相位内活动并不平稳，取头部会让整张图偏向相位开始的那几分钟。

源数据先于图写出：`array_waveform_map_sites`（每个 glyph 一行，含真实的 `peak_to_peak`、坐标、参与平均的 snippet 数）和 `array_waveform_map_waveforms`（长表，每个 glyph 每个采样点一行，带 `amplitude_unit`）。这意味着图可以在别处重画、换配色、裁区域，不必重读原始 H5。顺带一个诚实的说明：`random_seed` 会记进 provenance，但上面的子采样是确定性的 linspace，改 seed 不会改变结果。

## 22.2 形状归一化：幅值只走颜色

每个 glyph 都画成同样的高度（`glyph_height_um` 默认 86），幅值完全交给颜色。这个选择的理由很具体：如果按真实幅值缩放，一个幅值只有全场十分之一的电极在图上就是一条直线，你无法判断它是"弱但形状正常"还是"弱且只是噪声"——而这两件事在解读 HD-MEA 的边缘区域时区别很大。

颜色用 viridis，归一化的 `vmin`/`vmax` 取该视图 `peak_to_peak` 的第 5 与第 95 百分位，且 `clip=True`。这意味着颜色在两端是饱和的：最强的那 5% 电极颜色相同，你不能从颜色反读精确幅值。精确值一直在 sites 表的 `peak_to_peak` 列里，需要定量比较时读表，不要量图。

单位规则同样严格。只有从原始文件头里拿到经过核验的 LSB 时，幅值才乘上比例转成 µV，colorbar 才写 "µV"；否则一切留在原生 ADC counts，colorbar 写 "ADC counts"，`amplitude_unit` 与 `lsb_uv` 都记在 metadata 里。CLI 读不到 LSB 时会打印一行提示并继续用 counts。不要把 counts 当 µV 报：不同增益设置之间 counts 根本不可比，而这类比较一旦进了跨批次的汇总表，事后极难追查。

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `glyph_width_um` | 125.0 | glyph 的横向跨度，直接决定拥挤程度 |
| `glyph_height_um` | 86.0 | 所有 glyph 的统一绘制高度 |
| `colormap` | viridis | 幅值到颜色的映射 |
| `min_spikes_per_channel` | 100 | MUA 视图的最低检测数 |
| `max_spikes_per_channel` | 24 | 每电极取用的 snippet 数 |

## 22.3 MUA 视图与 SUA 视图的区别

这两块面板的数据来源、位置含义和可以声称的内容都不同，绝不能混着解读。

| | MUA 视图 | SUA 视图 |
| --- | --- | --- |
| 数据来源 | vendor 阈值穿越触发的 snippet | postprocessing 的真实单元模板 |
| 位置含义 | 电极自身的坐标 | 该单元 main channel 的坐标 |
| 对齐 | 每个 snippet 按自身谷点重对齐后取中位数 | 不对齐（模板已由排序器对齐） |
| 幅值来源 | snippet 中位数的 peak-to-peak | 模板归一化形状乘回实测 `peak_to_peak_amplitude` |
| 可以声称 | 该电极记到的混合活动 | 经 curation 的单元波形形状 |
| 不能声称 | 单个神经元 | 该单元的真实空间位置 |

MUA 那一侧有两个容易被忽略的处理。第一，每个 snippet 是带 `filter_margin_ms`（10 ms）余量读入的，过一遍 `preprocessing` 声明的同一条 AP 链，再把余量裁掉——所以滤波的边缘瞬态不会出现在显示窗里。第二，每个 snippet 在 ±`align_search_ms`（0.5 ms）范围内按**自身**的谷点重新对齐，然后取中位数。这一步是必须的：vendor 的阈值穿越标的是穿越那一瞬间，不是波谷，抖动一两个采样很常见；把未对齐的 snippet 平均起来会把峰谷抹平，恰好毁掉这张图存在的意义。取中位数而非均值，则是为了抗少数畸形 snippet。

SUA 那一侧的原则是"什么都不重新拟合"。模板从 `unit_template_waveforms.parquet` 读取，那张表存的是 peak-to-peak 归一化后的形状，这里乘回 waveform features 表里的 `peak_to_peak_amplitude` 还原实测幅值；该 parquet 不可用时才回退到 sorting analyzer 的模板。质量门是 `--quality-tiers`（默认 `SUA_strict,SUA_lenient`，`quality_tier` 或 `quality_tier_enhanced` 任一命中即通过），`waveform_metric_valid` 为假的单元剔除。所有单元插值到一个共享时间网格上——网格取各模板时间范围的交集，保证每个 glyph 横跨同一段时间。

位置用的是 main channel 坐标，而不是估计出的单元质心；`unit_x_um`/`unit_y_um` 同时写进 sites 表供对照。两者不一致本身就是信息：显著偏离说明该单元的空间足迹跨了多个电极，或者质心估计不稳。

## 22.4 拥挤度审计

`glyph_crowding` 把构图的可读性变成一个可报告的数字，写进 `array_waveform_map_summary.json` 的 `crowding` 字段：`n_sites`、`median_nearest_um`、`min_nearest_um`、`overlap_fraction`（最近邻距离小于一个 glyph 宽度的站点比例）、`glyph_width_um`。

代入默认值就知道这个审计为什么重要：MaxOne 的电极间距是 17.5 µm，默认 `glyph_width_um` 是 125 µm。在一块连续布线的 patch 上，最近邻距离就是 17.5 µm，`overlap_fraction` 会是 1.0——也就是说默认参数下整张图的 glyph 是互相压着画的。这样的图可以看整体的空间分布，但绝不能用来读单个电极的形状差异。补救办法是缩小 `glyph_width_um`、裁到一个感兴趣区域，或者只画抽稀后的站点。这是必须由你决定的构图问题，管线报告事实但不替你选。

丢弃同样是显式的、被计数的。有检测但平均后 peak-to-peak 非有限或不大于 0 的电极进入 `electrodes_dropped_flat_average` 列表并计入 `n_electrodes_dropped_flat_average`；snippet 全部越出记录边界的电极计入 `n_electrodes_dropped_no_usable_snippet`；模板平坦的单元进入 `units_dropped_flat_template`。留一行画不出来的数据在源表里比丢掉更糟，但**悄悄**丢掉最糟——所以 `n_electrodes_above_spike_threshold` 与 `n_active_electrodes` 之差，就是你需要解释的量。

图上还画了 QC 未通过的站点（橙色 ×）与 QC 通过的站点底图（灰色小方块），因此"这块空白是没布线，还是被 QC 剔掉了"可以直接从图上看出来，不必回查表。

## 22.5 为什么不做皮层层级归属

`MEA_SNI_ketamine_drug_screening_model.md` 第 7 节把这条边界写得很清楚：脑片放到 MEA 上后可能受到滤网压迫、局部拉伸、旋转、平移、非线性变形和组织边缘折叠，因此很难稳定地把某一个电极跨脑片对应到 L2/3、L5 或 L6。以下几类分析不宜作为核心结果：精确的 layer-to-layer propagation、固定的层间信息流方向、跨脑片比较某个电极对应的皮层层级、以及任何依赖精确解剖层坐标的分类模型。即便拿到了脑片图像，压迫造成的非刚性形变也可能让解剖误差超过疾病效应。

可以保留的是那些对整体旋转与平移不敏感的空间指标，同一节列了三类：

| 类别 | 指标 | 为什么可比 |
| --- | --- | --- |
| 脑片内部相对传播 | initiation-zone stability、recruited area、propagation speed / consistency、wavefront complexity、local-to-global recruitment、burst spatial spread | 比较的是相对关系，不是"从哪一层传到哪一层" |
| 距离依赖连接 Connectivity(d) | short/medium/long-range connectivity、connectivity decay、local/global connectivity ratio | 只用电极间距离，对整体旋转和平移不敏感 |
| 空间组织 | active area、active electrode density、spatial entropy、spatial autocorrelation、hub dispersion、module number、spatial fragmentation、network burst recruitment fraction | 描述活动是局部化、碎片化、全局同步还是被少数区域主导 |

管线里唯一的空间划分是 `spatial_split.py`，它的定位正好说明了什么是可辩护的空间操作。`ElectrodeBoundary` 用你指定的一个首行电极和一个末行电极定义一条直线边界（默认阵列 220 列 × 120 行、间距 17.5 µm），用途是把同一块芯片上并排的两张脑片分开——这是**人为声明的实验事实**，不是从数据里推断的解剖结构。`annotate_channel_sides` 给出 `array_row`/`array_column`、`boundary_x_um`、`signed_x_distance_um` 和 `slice_side`；`annotate_unit_sides` 再独立地按单元自身坐标判一次边，并与其 main channel 的判边结果比对，写出 `side_assignment_agrees` 列。边界附近两种判法不一致的单元应当排除，或者单独报告——这一列存在的意义就是让"边界附近怎么办"变成一个可审计的决定，而不是一个隐藏假设。注意 `annotate_unit_sides` 在任何单元的 main channel 不在通道映射里时会直接报错，防止静默产生缺失的边归属。

如果你后续确实需要层级验证，第 7.3 节给的是组合策略：用 MEA 定义整体网络表型，用 whole-cell patch clamp 验证特定层的细胞，记录后固定染色（NeuN、CUX1、CTIP2、TBR1 等）辅助定位，记录前后拍摄脑片图像并尝试非刚性配准。即使全部做完，那份结果更适合叫 anatomically informed regional analysis，而不是 precise layer-resolved analysis。这个措辞差别不是谦虚，它准确描述了证据能支撑到哪一步。
