# 9　Vendor MUA：电极级活动

## 9.1 阈值穿越回答什么问题

MaxLab 在采集时就做了一件事：对每个路由电极的实时信号设一个阈值，每次负向穿越写一行记录到 H5 的 `/data_store/data0000/spikes`。这条数据流里有帧号、通道号和一个幅值。它回答的问题非常具体——**在哪一个电极上、在哪一帧、发生了一次超过阈值的偏转**。它不回答"这次偏转来自哪个神经元"，因为在线检测器从来没有做过模板匹配、没有做过不应期检查、也没有做过任何空间聚类。

`vendor-mua` 阶段（`vendor_spikes.py` 的 `export_vendor_spikes`）把这条流转成四份产物：

```
DERIVATIVES/recordings/<RECORDING_ID>/vendor_mua/
├── vendor_mua_spikes.parquet            # 每次穿越一行，含 condition/event_id/掩膜标记
├── vendor_mua_condition_rates.parquet   # 电极 × 事件窗的计数与速率
├── vendor_population_rate_1s.parquet    # 1 秒分箱的群体速率
├── vendor_mua_summary.json
└── run_manifest.json
```

之所以值得单独跑这一步，是因为它的成本与分选完全不在一个量级：不需要 GPU、不需要写几百 GB 的中间二进制、不依赖任何分选器版本。在还没有决定分选参数之前，MUA 就能告诉你"这片切片在给药阶段整体是不是安静下来了"。它也是一条独立于分选的旁证：如果 SUA 的速率变化和 MUA 的速率变化方向相反，那多半是分选或者 curation 的问题，而不是生物学。

这里有一个容易被忽略的时间轴陷阱，代码用单调映射加硬门控挡住了。Vendor spike 的时间来自采集端的**墙钟帧号**，而 `bad_intervals`、分选、LFP 全部活在**存储样本**的时间轴上。`export_vendor_spikes` 先用 `np.searchsorted(frame_nos, frames)` 将帧号单调映射回存储样本索引（并排除已知刺激脉冲消隐窗），同时用 `check_frame_drop_alignment` 量化掉帧偏移。一旦采集过程中掉过帧且掉帧超过允许阈值、又同时传入了 `--bad-intervals`（且未显式允许未掩膜掉帧），`export_vendor_spikes` 直接抛错而不是继续算。理由很直白：错位之后，被掩膜标为"坏"的那段其实是干净数据，而真正饱和的那段被算进了好时间——分母和分子同时错，而且错得看不出来。此时的正确做法是不带 `--bad-intervals` 导出未掩膜的 MUA，并在报告里说明，而不是盲目绕过。

## 9.2 好时间分母与零计数通道

速率 = 计数 / 时间，争议永远在分母上。这一步的分母有三层削减，全部写进了表里：

| 列名 | 含义 | 削减了什么 |
| --- | --- | --- |
| `declared_duration_s` | events.csv 里声明的窗长 | 无 |
| `in_recording_duration_s` | 裁剪到 `[0, duration_s]` 之后的窗长 | 超出记录实际长度的部分 |
| `valid_duration_s` | 再扣掉该记录的 `bad_intervals` | 掩膜掉的坏区间 |

`firing_rate_hz` 用的是 `valid_duration_s`，并且当 `valid_duration_s <= 0` 时给 NaN 而不是 0.0。分子那一侧同样收紧：只有 `channel_is_good & time_is_good & event_id != "UNASSIGNED"` 的穿越才计数。1 秒分箱的群体速率也逐箱重算 `valid_duration_s`，所以一个跨越了掩膜边界的箱不会被当成完整的 1 秒。

真正需要理解的是**零计数通道为什么必须留在分母里**。代码没有直接对观测到的穿越做 `groupby`，而是先用 `MultiIndex.from_product(event_id × analysis_channels)` 造出完整的电极 × 事件网格，再把观测计数 merge 进去，缺失的填 0。如果省掉这一步，直接 `groupby` 会发生什么？给药阶段被完全压制的那些电极根本不会出现在结果里，于是"给药期平均 MUA 速率"实际上变成了"**在给药期仍然活跃的**电极的平均速率"——你在用结果来筛样本。压制越强，被悄悄剔除的电极越多，剩下的平均值越接近基线，最后得到的结论是"药物没有效果"。这是典型的以活跃为条件的向上偏倚，而且它只影响被压制的那个相位，看起来完全像生物学。

`analysis_channels` 的来源也要看清楚：给了 `--channel-qc` 就取 `is_good` 为真的通道，没给就取 mapping 里的全部电极。这意味着**是否做通道 QC 由实验者决定，但一旦决定就会改变分母的电极集合**，跨记录比较时必须保持一致。

代码还挡住了一个静默归零的坑：`channel_qc` 的 `channel_id` 有可能是用电极编号建的键，和 H5 spike 流里的通道编号根本不是同一个命名空间。朴素的 `.map(...).fillna(False)` 会把每一次穿越都标成坏通道，所有条件速率安静地变成 0 Hz。现在如果两个 id 集合交集为空，直接报错并把两边的样例 id 打出来；部分匹配时把 `qc_channel_match_fraction` 写进 summary 供审阅。

## 9.3 为什么不能把 vendor 检测叫作单元

HD-MEA 的电极间距只有十几微米。一个电极的记录范围里通常坐着好几个神经元，而一个神经元的胞外场又会同时出现在相邻好几个电极上。因此"电极"和"神经元"之间既不是一对一，也不是任何稳定的映射。阈值穿越只是"某个电极附近有东西放电了"的证据，把它当成单元会同时犯两个方向的错：一个电极上的计数混合了多个神经元（多单元活动），而同一个神经元的放电又被重复计入多个电极。

`vendor_mua_summary.json` 里固定写着一条 `entity_warning`：

> Vendor detections are electrode-level MUA, not sorted single units

这条契约在下游是有强制形式的。`network` 阶段用 `--node-column` 区分节点宇宙：SUA 传 `unit_id`，MUA 传 `channel_id`。`phenotype_signatures` 配置里 `unit_feature_columns` 和 `mua_feature_columns` 是两个独立的列表，MUA 只贡献 `firing_rate_hz`，不贡献 `isi_cv`、`cv2`、`burst_isi_fraction`——因为电极级 ISI 是多个神经元交织后的产物，它的变异系数不表示任何一个神经元的规律性。

最危险的失效场景是统计上的：如果把 300 个有检测的电极当成 300 个"单元"，再当成 300 个独立观测去做检验，n 会被虚报两个数量级。一个切片仍然只是 n=1，无论上面有多少电极、多少单元。SKILL.md 的分析契约第 4 条和第 6 条说的就是这件事，而且它们是分开的两条：一条禁止把电极当动物，一条禁止把 vendor 检测改标成 SUA。

## 9.4 幅值为什么标为未验证

`vendor_mua_spikes.parquet` 里有 `amplitude_vendor` 列，紧挨着它的是一列常量 `amplitude_unit = "vendor_native_unverified"`，summary 里还有一条 `amplitude_warning`。这不是谨慎的措辞，而是一个明确的状态声明：**这个数值的物理单位没有被本管线验证过**。

H5 的 settings 里确实有 `gain` 和 `lsb`（`io.py` 的 `RecordingInfo` 把它们读了出来），把 ADC 计数乘以 `lsb_volts` 得到伏特在原理上是对的。问题在于 vendor 检测器写出的 `amplitude` 未必就是原始 ADC 计数——它可能已经过在线滤波、可能是某种内部标度、也可能随固件版本改变含义。管线的立场是：在没有拿原始波形对照验证之前，不做这个乘法，也不允许下游把它当成 µV。

同样的政策贯穿到图上。`array_waveform_map` 的说明里写得很清楚：除非原始 header 提供了经过验证的 LSB，否则幅值一律留在原生 ADC 计数，色标上会注明用的是哪一种，**不要把 counts 改标成 µV**。

如果你确实需要绝对幅值，这是一个必须由实验者完成的验证动作：取若干次 vendor 检测的时刻，从连续数据里截出对应的原始片段，比较片段的峰谷值与 `amplitude_vendor` 的关系，确认标度和符号，然后在报告里写明验证方法。在那之前，`amplitude_vendor` 只能用作**同一次记录内部**的相对比较——比如"哪些电极的检测幅值更大"，不能用作跨记录、跨设备的绝对量。

> **为什么不能把 vendor 检测当作单元？**  
> 因为在线阈值检测器从未做过任何单元隔离：它不看波形模板、不查不应期、不做空间去重。一个电极上的计数是若干神经元的叠加，同一个神经元又会被相邻电极重复计数。把电极数当成单元数会同时污染效应量（多单元混合稀释了单个神经元的变化）和自由度（n 被虚报）。MUA 是一个合法且有用的电极级指标，它的价值恰恰来自不假装自己是 SUA。

---

# 10　AP 准备与 Kilosort4：一次全时程分选

## 10.1 为什么必须一次分选整段记录

药理学时程实验的核心问题是"**同一个神经元**在基线、给药、洗脱三个阶段各自怎么变"。这个问题只有在单元身份跨相位保持一致时才有意义，而单元身份是由分选器建立的：模板、白化矩阵、聚类边界都是在一次分选运行内部定义的对象。

设想一个看起来更省事的替代方案：把记录按相位切成三段，分别跑 Kilosort，然后按编号对齐。它会以三种方式失败。

第一，编号本身没有跨运行的含义。基线段的 unit 7 和给药段的 unit 7 是两次独立聚类各自的第 7 号输出，它们指向同一个神经元的概率接近随机。

第二，模板是从数据里估计的。给药段如果放电稀疏，某个神经元可能只有几十个 spike，模板噪声大、甚至根本达不到检测门槛而整个消失。这时你看到的不是"该单元被压制到 0 Hz"，而是"该单元不存在"——一个本该进入分析的强效应，变成了一行缺失数据。

第三，预处理统计量是分段估计的。Kilosort 的白化矩阵和 CAR 都依赖于该段数据的噪声协方差。给药期如果整体安静，噪声估计随之改变，检测灵敏度跟着变。于是"单元数减少"里混进了一部分纯粹的算法灵敏度变化，无法与生物学分离。

所以管线的做法是：把整段记录预处理成一条连续的 AP 流，一次分选到底，事件窗只在**特征阶段**才被用来切分。`unit-features` 拿到的是同一个 sorting 对象，对每个 `unit_id` × `event_id` 组合各出一行，`sorted_unit_spikes.parquet` 则保留全时程的 spike 表并带上 `time_is_good` 标记。单元身份是唯一的、贯穿全程的。

推论是：**任何改变了原始数据、掩膜策略或预处理参数的操作都会作废分选**，而仅仅改 events.csv 不会。第 27.3 节的重入规则把这条写成了可操作的判据——事件表变了就作废事件对齐的特征、网络汇总和图，但分选可以保留；伪影策略变了则从 `prepare` 开始全部重做。

## 10.2 原生刺激消隐、无符号居中与余弦渐变掩膜

`build_ap_recording` 的顺序是刻意的，每一步换位置都会出问题：

```
load_recording
  → 校验通道几何（require_channel_geometry）
  → duration_s / max_channels 子集（仅冒烟测试）
  → channel_qc 选通道（优先消费闭环降级后的 channel_qc_effective）
  → wrap_stimulus_blanking_recording（存在电/光脉冲时，在原始 ADC 计数域完成平滑桥接与削顶恢复外扫）
  → unsigned_to_signed（仅当 dtype 是无符号整型）
  → center(mode="median")   ← 仅 sorter-native 路径
  → apply_ap_signal_processing  ← 仅外部滤波路径（如 MountainSort5）
  → TaperedBlankingRecording（对坏区间施加默认 3 ms 余弦渐变置零，抑制零相位滤波边界振铃）
```

几何校验放在最前面：没有 Probe 坐标就没有 `max_channel_distance`、没有空间模板，Kilosort 的近邻通道逻辑失去意义，所以宁可在读数据之前就报错。

`unsigned_to_signed` 只在 dtype 确实是无符号整型时才触发，它做的事是减去 32768。而 MaxOne 的 10 位数据本身在几百个 ADC 计数的量级上摆动。两件事叠在一起就产生了一个具体的失效场景：如果不居中直接去静默伪影段，被置零的那段和它两侧的数据之间会出现一个约 32000 计数的人工阶跃。Kilosort 自己的高通滤波器遇到这种阶跃会把它变成一个跨全部通道的同步瞬变——也就是说，你为了去掉伪影而制造了一个更像网络爆发的伪影。所以 `center_before_native_sorter` 默认为真，在静默之前先用中位数把直流偏置去掉，`centering_seed` 让子采样估计可复现。

`silence_period_frames` 有一个容易被忽略但很致命的守卫：它先按 `recording_id` 过滤 `bad_intervals`，如果传进来的表非空却在这个 `recording_id` 上一行都没有，直接报错并列出表里有哪些 recording。原因是拼接过的多记录掩膜表如果不过滤，会用**另一次记录**的伪影时刻去静默这次记录里健康的数据——静默是静默了，只是位置全错。

`silence_mode` 默认 `zeros`：被置零的段落不会产生 spike，但它仍然进入噪声统计。这就是伪影掩膜必须保守的原因——`hard_mask_candidate_reasons` 默认为 `[saturation, flat_top_clipping]`，同步的非饱和跨通道事件默认仅作候选记录而不直接硬掩膜。

## 10.3 Kilosort4 原生预处理路径

当 `sorting.primary_sorter` 以 `kilosort` 开头且 `preprocessing.kilosort_native_preprocessing` 为真时，`apply_signal_processing` 被设为 False：外部不做带通、不做 common reference，交给 Kilosort 自己的高通/CAR/白化链。写进 metadata 的 `signal_preprocessing` 是 `centered_masked_then_sorter_native`。

默认参数配置及其理由：

| `sorter_params.kilosort4` | 默认值 | 为什么 |
| --- | --- | --- |
| `nblocks` | `1` | 单块，不做分块漂移估计 |
| `do_correction` | `false` | 固定的离体组织不存在探针运动，漂移校正只会引入伪运动 |
| `highpass_cutoff` | `300` | 与外部 AP 链的 `freq_min_hz` 一致，但只滤这一次 |
| `do_CAR` | `true` | 由分选器执行共同平均参考 |
| `nearest_chans` | `16` | 参与模板的近邻通道数 |
| `whitening_range` | `64` | 白化的空间范围 |
| `max_channel_distance` | `70` | 与 `postprocessing.sparsity_radius_um` 的 70 µm 呼应 |
| `torch_device` | `auto` | 有 GPU 用 GPU |

`maxwell_pharmacology.yaml` 只覆盖了 `do_correction: false` 并注明理由。这份 profile 是起点而不是真理：换成急性脑片、培养网络或不同的电极密度，`max_channel_distance` 与 `nearest_chans` 都应重新审视——这是必须由实验者决定的部分。

关键纪律只有一句：默认 Kilosort profile 使用它自己的原生高通、CAR 和白化路径，**不要再叠加第二条未声明的滤波链**。

## 10.4 对照 sorter 与二次滤波陷阱

先把定位说清楚：`primary_sorter: kilosort4` 是**唯一的生产分选器**，下游每一个阶段消费的 SUA 都来自它。`comparison_sorters`（`mountainsort5`、`spykingcircus2`）只在 `sort-comparisons` 阶段运行，输出到 `spikes/<sorter>/sorting/`，与主分选器的 `spikes/kilosort4/sorting/` 是同形的并列目录，互不覆盖。`compare-sorters` 计算单元级匹配并写 `sorter_unit_matches.parquet` 与 `sorter_comparison_summary.parquet`，后者带一列固定的 `interpretation`：

> Sorter agreement is sensitivity evidence, not ground-truth accuracy.

多个独立算法都找到同一个单元，说明这个单元不是某一个分选器的产物——这是**敏感性证据**。它不是 ground truth，因为三个分选器可能一起错。对照结果**从不合并进主分选**，也从不用来增删主分选的单元。

现在说二次滤波。SpikeInterface 0.103 里，MountainSort5 的 wrapper 默认参数是 `{'filter': True, 'freq_min': 300, 'freq_max': 6000, ...}`，SpykingCircus2 默认 `apply_preprocessing=True`。而当对照 sorter 拿到的是已经过外部 AP 链（300–6000 Hz 带通 + common median）处理的数据时，wrapper 会**再滤一遍**。两次同样的带通串联，带边滚降直接平方：300 Hz 附近本来 −6 dB 的地方变成 −12 dB。后果不是"信号稍微干净一点"，而是 spike 波形被系统性地改形——峰谷时间变宽、幅值变小、SNR 下降。如果你随后拿这些波形去做形态学聚类，很可能凭空得到一个"窄波形类"和"宽波形类"的差别，而它的来源只是滤波次数不同。

修复方式是自动关闭 wrapper 内置滤波：

| sorter | 自动覆盖 | 触发条件 |
| --- | --- | --- |
| `mountainsort5` | `filter: false` | 输入已被外部滤波 |
| `spykingcircus2` | `apply_preprocessing: false` | 输入已被外部滤波 |

白化**故意不动**：白化是各分选器检测模型的一部分，不是外部 AP 链的重复。

用户在 `sorter_params` 里显式写的值永远胜出，但如果这个值会在已滤波的输入上重新打开 wrapper 滤波，`resolve_sorter_filter_overrides` 会发出一条含 `DOUBLE FILTERING` 字样的 `UserWarning`，把 sorter 名、键名、当前值和后果都说清楚。真正生效的自动覆盖记进 `sorting_summary.json` 的 `sorter_param_filter_overrides`——所以事后审阅时，"这次运行到底滤了几次"是一个可以从产物里查证的事实，而不是要去翻日志的猜测。`default.yaml` 里也显式写了 `mountainsort5.filter: false` 和 `spykingcircus2.apply_preprocessing: false`，让配置本身自解释。

## 10.5 两段式 prepare / sort-prepared 的由来

`sort` 是一步到位的命令，`prepare` + `sort-prepared` 是两步。生产流程用两步，理由有三个，都不是美学问题。

第一是进程隔离。惰性的 SpikeInterface 预处理链在多进程作业里会把 HDF5 的句柄状态继承进 worker，而 GPU 分选器又会 fork 出自己的进程。HDF5 状态 + CUDA 上下文 + fork 是一个经典的死锁三角。把预处理结果先落成一个普通二进制文件，再在**全新进程**里读它，这条链就断了。

第二是可恢复性。`prepare` 写出的 `recording.dat` 是 `n_channels × n_frames × 2 字节` 的未压缩数据，通常几十到几百 GB；分选失败或换 sorter 重试都不必重做预处理。`recording_metadata.json` 记了 `expected_bytes` 和 `fast_hash_blake2b`，`load_prepared_binary` 每次校验大小与指纹，不匹配就拒绝加载。

第三，也是新修复的部分：**反向守卫**。metadata 里的 `signal_preprocessing` 有两种可能的值，对应两条互斥的路径：

| `signal_preprocessing` | 含义 | 可以喂给 kilosort 吗 |
| --- | --- | --- |
| `centered_masked_then_sorter_native` | 已居中、已掩膜，未滤波 | 可以，这是正确输入 |
| `external_ap_filtered_referenced_masked` | 已带通 + 已共同参考 | **不可以**，会叠加两条滤波链 |

`check_native_sorter_input_compatibility` 在 `run_sorting_from_prepared_binary` 的最开头就读 metadata 并判断，**在打开或哈希那个多小时的大文件之前**报错。错误信息直接给出修复路径：用一个 `primary_sorter` 为 kilosort 变体、`kilosort_native_preprocessing` 为真的配置重新跑 `prepare`。确实需要强行运行时，逃生开关是 `--allow-filtered-input-for-native-sorter`——但默认的报错才是正确行为，逃生开关只用于明确知道自己在做什么的诊断场景。

配套的另一处修复在 `load_prepared_binary`：`BinaryRecordingExtractor` 的 `is_filtered` 参数现在由 `is_externally_filtered(metadata["signal_preprocessing"])` 决定，而不是硬编码 False。这个标志会被下游的 sorter wrapper 和 analyzer 读取，硬编码 False 意味着一个已经滤过波的二进制会被当成宽带原始数据处理——正是二次滤波的另一条入口。

对照 sorter 走的是第三条路：当 sorter 不是 kilosort 而二进制是 `centered_masked_then_sorter_native` 时，`apply_ap_signal_processing` 会在进程内即时施加外部 AP 链，然后把 `input_is_filtered` 设为真去关掉 wrapper 滤波，并把 `comparison_external_ap_preprocessing_applied: true` 写进该次运行的 summary。同一份准备好的数据，因此可以同时服务原生路径和外部路径，且每条路径都只滤一次。

> **为什么不能按相位分别分选？**  
> 因为单元身份是一次分选运行内部的构造物。分段分选之后，"基线的 unit 7"和"给药的 unit 7"没有任何理由指向同一个神经元；被药物压制到低发放的单元还可能因为模板证据不足而整段消失，把一个强效应记录成缺失数据；而分段估计的白化与 CAR 让检测灵敏度本身随相位变化。一次全时程分选是让"同一个单元的前后对比"这句话有定义的**唯一**方式。

---

# 11　波形后处理、质量分层与重复单元

## 11.1 稀疏波形与质量指标

`postprocess` 的入口是 `analyze_sorting`，它先解决一个容易被忽视的问题：**质量指标应该在哪个信号域里计算**。Kilosort 内部工作在自己的高通/CAR/白化域，那个域里的 SNR 没有跨分选器的可比性。所以当准备二进制标记为 `centered_masked_then_sorter_native`（或 `unspecified`/缺失）时，`analyze_sorting` 会主动施加一次外部 AP 链，让波形和指标落在一个受控的、声明过的 300–6000 Hz + common median 域里。分选用分选器的域，评估用统一的域，这是两个不同的目的。

SortingAnalyzer 以稀疏方式创建：`method="radius"`、`sparsity_radius_um: 70.0`、用 `sparsity_spikes_per_unit: 100` 个 spike 估计稀疏集合。稀疏化不是省磁盘的小技巧——HD-MEA 上一个单元的真实足迹只覆盖几十微米，把全部通道都存下来意味着绝大多数是噪声，既拖慢计算又稀释后续的模板相似度。

计算的扩展与关键参数：

| 扩展 | 配置键 | 默认 |
| --- | --- | --- |
| `random_spikes` | `random_spikes_per_unit` | 500 |
| `waveforms` | `waveform_ms_before` / `waveform_ms_after` | 1.0 / 2.0 ms |
| `templates`、`noise_levels`、`spike_amplitudes`、`unit_locations` | — | 总是计算 |
| `spike_locations` | `spike_location_method` | `center_of_mass` |
| `principal_components` | `principal_components_n_components` / `_mode` / `_whiten` | 3 / `by_channel_local` / true |
| `template_similarity` | `duplicate_template_max_lag_ms` | cosine，`max_lag_ms=0.2`，`support="union"` |

有两处刻意的取舍。其一，`compute_if_missing` 只补算缺失的扩展——如果导出环节失败，几个小时的波形提取不必重来。其二，**相关图（correlogram）不在 curation 之前预先计算**：约两千个候选单元的 N×N 相关图张量是数 GB，其中绝大部分是会被淘汰的配对，成对结构留给网络阶段在 curated 单元上算。

指标表还带两列元数据：`spikeinterface_version` 和 `snr_threshold_policy`。后者是一句固定的政策声明——SNR 阈值是**版本绑定**的，SpikeInterface 换了 SNR 实现就必须重新校准 curation 阈值。分选器自带的标签（`KSLabel`、`ContamPct`、`Amplitude`）被保留为 `sorter_label`、`sorter_contamination_pct`、`sorter_amplitude`，作为正交证据并列报告，**不替代**可复现的 SpikeInterface 规则。

## 11.2 lenient / strict / high-confidence 三层的分工

`assign_quality_tiers` 用三组规则产生两列独立的标签：

| 规则集 | `num_spikes_min` | `snr_min` | `isi_violations_ratio_max` | `amplitude_cutoff_max` | 额外 |
| --- | --- | --- | --- | --- | --- |
| `lenient` | 100 | 3.0 | 0.5 | — | — |
| `strict` | 500 | 5.0 | 0.1 | 0.15 | — |
| `enhanced_strict` | 500 | 5.0 | 0.1 | 0.15 | `amplitude_cv_range_max: 0.50`、`presence_ratio_min: 0.80`、`drift_ptp_max: 50.0`、`isolation_distance_min: 20.0`、`l_ratio_max: 0.20`、`nn_hit_rate_min: 0.90`、`nn_miss_rate_max: 0.10` |

主列 `quality_tier` 取值 `SUA_strict` / `SUA_lenient` / `multi_unit_or_noise`，逻辑是：strict 全过就是 strict；否则 lenient 全过就是 lenient，`quality_tier_reason` 记下它在 strict 上败在哪；两者都不过就是 `multi_unit_or_noise`。同时给出布尔列 `passes_sua_strict` / `passes_sua_lenient`。

增强层写在**另一列** `quality_tier_enhanced`，取值 `SUA_high_confidence_sensitivity` / `not_high_confidence`，未配置时为 `not_configured`。它引入的是稳定性与隔离度指标：存在比、幅值漂移、PCA 空间的隔离距离与最近邻命中率。

`unit-features` 的 `--quality-tiers` 默认 `SUA_strict,SUA_lenient`，筛选时对两列取**并集**（`quality_tier` 命中或 `quality_tier_enhanced` 命中都保留）。这些阈值是起点而不是普适真理，配置文件里就写着这句话；正确的做法是拿人工审阅过的波形、第二个分选器或合成数据基准去校准它们。

## 11.3 为什么高置信层不能取代主层

一个很自然的想法是：既然 `enhanced_strict` 更严格，为什么不直接用它当主标准？答案是这会**在结果上做选择**。

看它多出来的两条：`presence_ratio_min: 0.80` 要求单元在记录时长的至少 80% 里有发放；`drift_ptp_max: 50.0` 限制幅值漂移。现在设想一个被药物完全压制的神经元：基线阶段稳定放电，给药阶段几乎沉默，洗脱阶段部分恢复。它的 presence ratio 会因为中间那一大段沉默而掉到 0.8 以下，于是被判 `not_high_confidence`。如果这一层是主标准，这个单元就被移出主队列了——而**它恰恰是效应最强的那个单元**。你把最强的证据当成质量问题删掉了，剩下的队列里全是对药物不敏感的单元，测出来的效应量系统性偏小。

这就是配置注释里那句"so pharmacology-induced silencing is not silently selected away"的完整含义。因此增强层被存成一列独立的敏感性标签：你可以报告"限定在高置信单元上结论依然成立"，也可以报告"高置信队列里效应变弱，因为强响应单元本身就更容易被存在比规则筛掉"——两种说法都诚实，而把它设为主筛就没有机会说第二句话了。

必须由实验者决定的是：主分析用哪一层、敏感性分析用哪一层，并且在方法里写明。管线的态度是把三层都算出来、都存下来，不替你选。

## 11.4 重复单元：模板相似度加时间重合

分选器会把同一个神经元拆成两个单元——这在 HD-MEA 上很常见，尤其当漂移或幅值变化让模板分裂时。`identify_duplicate_unit_candidates` 用两个必须**同时**满足的条件来标记：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `template_similarity_min` | 0.95 | 模板余弦相似度门槛（先筛出候选配对） |
| `coincidence_fraction_min` | 0.50 | 时间重合分数门槛 |
| `coincidence_tolerance_ms` | 0.2 | 判定"同时"的容差，换算成帧 |

只有模板像还不够——两个真正不同但形态相近的神经元也可以模板很像。加上时间重合才有区分力：同一个神经元被拆成两半时，两个 spike train 会在 ±0.2 ms 内大量重合。`_coincidence_fractions` 用双指针做一对一贪心匹配，避免构造稠密的时间矩阵。

这里是新修复的关键点。判定基准原先用 `min(fraction_a, fraction_b)`，现在改成**较小 spike train 的重合分数**（数学上等于两个方向分数的 `max`）。为什么这不是同一件事？设想一个 350 spike 的单元，它的 spike **全部**落在一个 1000 spike 单元的事件里。此时 `fraction_a = 350/350 = 1.00`，`fraction_b = 350/1000 = 0.35`。旧的 `min` 给出 0.35，低于 0.50 门槛，这个明显的**包含型重复**被漏掉。新的基准给出 1.00，正确标记。包含型重复恰恰是分选器最典型的失败模式之一——一个"影子单元"只捡走了主单元的一部分 spike。

配对表 `duplicate_unit_candidates.parquet` 保留全部证据以便审计：`coincidence_fraction_a`、`coincidence_fraction_b`、旧口径的 新增的 `coincidence_fraction_smaller_train`、`n_coincident_spikes`、`duplicate_candidate`，以及推荐的 `recommended_keep_unit_id` / `recommended_exclude_unit_id`。推荐保留哪一个按 `(层级分数, snr, num_spikes)` 排序，`SUA_strict`=2 > `SUA_lenient`=1 > `multi_unit_or_noise`=0。

指标表上则合并两列摘要：`duplicate_candidate_exclude` 和 `duplicate_candidate_partner_count`。

必须强调：**这是标记，不是自动合并**。代码注释写得明白——这是一个可审计的敏感性标志，不是不可逆的自动合并。在默认配置中 `waveform_clustering.exclude_duplicate_candidates: true`，以避免同一神经元的分裂副本把单峰分布拉成假双峰（如需保留重复候选作敏感性对照，可显式改为 `false`）。合并两个单元是一个不可逆的科学判断，应该由看过波形和相关图的人来做。

## 11.5 指标缺失时 fail-closed

`_rule_failures` 的核心只有几行，但语义很重要：

```python
if column not in row.index or pd.isna(row[column]):
    failures.append(f"missing:{column}")
elif not predicate(float(row[column]), float(threshold)):
    failures.append(f"fail:{column}")
```

指标**缺失**和指标**不达标**都算失败，但被记成两个不同的字符串。这个区分在 `quality_tier_reason` / `quality_tier_enhanced_reason` 里可见，因此审阅时能直接分辨"这个单元 SNR 太低"和"这个单元的 SNR 根本没算出来"。

设想相反的设计——缺失即通过。如果 `postprocessing.compute_principal_components` 被设为 false，`skip_pc_metrics` 就会被打开，`isolation_distance`、`l_ratio`、`nn_hit_rate`、`nn_miss_rate` 全部不存在。在"缺失即通过"下，`enhanced_strict` 的七条规则里有四条自动通过，于是所有单元一夜之间都变成"高置信"——一个纯粹由配置改动造成的、看不出来的质量提升。fail-closed 之下，这些单元会全部标为 `not_high_confidence`，理由字符串里排着 `missing:isolation_distance;missing:l_ratio;...`，改动的后果是**可见的**。

同一函数还有一道守卫：规则名不在 `mapping` 里就直接抛 `ValueError: Unknown curation rule`。一个拼错的键（比如把 `snr_min` 写成 `snr_minimum`）不会被当成"未配置"而静默跳过，也就无法悄悄放宽标准。

> **质量指标算不出来时该怎么办？**  
> 记成 `missing:<列名>` 并判定不通过，绝不静默放行。自动分层是一台不会看波形的机器，它唯一能提供的保障就是"我检查过的每一条都通过了"。一个没能计算出来的指标意味着这条保障不存在，此时把单元标成 SUA_strict 是在宣称一件没有证据的事。相反的方向——由人来放行——则在下一章处理，那里的默认必须是 fail-open。

---

# 12　人工波形审核：fail-open 与页面指纹

## 12.1 自动阈值是政策不是真理

第 11 章的三层阈值都是数字，而数字判不出"这条平均波形看起来像轴突尖峰还是像 60 Hz 拾取"。`curation` 段的注释直白地写着：这些是起始 profile，不是普适生物学真理，需要拿人工审阅过的波形和第二个分选器或合成基准去校准。`export-waveform-review` 就是把人放进环路的那一步。

它是**必经**步骤：`export-waveform-review` 在默认阶段里，驱动跑到 `postprocess` 之后渲染审核页并停下（退出码 3，`run_provenance.json` 记为 `awaiting_manual_review`），在每条记录都有一份绑定当前 postprocess 结果的已应用审核之前，任何读取分选单元的阶段都不会运行。自动质量层只是指标筛选，不等于审核过的单元。

```bash
# 推荐高层入口：运行至生成人工审核页后自动停机
mea upstream ./my_study

# 或调用底层驱动指定阶段
python -m maxone_mea.bundled_workflows.run_mea_pipeline ... \
  --stages postprocess,export-waveform-review
```

产物是一个完全离线、不需要服务器也不需要网络的页面：

```
DERIVATIVES/group/<sorter>/waveform_review/
├── spike_waveform_review.html      # 自包含，波形以紧凑 JSON 内嵌，浏览器端画 SVG
├── waveform_review_index.csv       # 冻结的编号 ↔ unit_key 映射，带 review_fingerprint
├── units.json                      # payload 旁车文件
└── run_manifest.json   # 三份文件各自的 sha256
```

波形以数值走 JSON、在浏览器里画成内联 SVG，而不是每个单元渲染一张图片——几百个单元因此是约一兆字节而不是几十兆。

排序是"最可疑优先"（`triage_sort`）：重复候选 → 自动波形指标无效 → lenient 先于 strict → SNR 升序。这样即使审阅中途停下，看过的也是最需要看的那些。每张卡片给出平均波形加 10–90% 分位包络、`SNR / 速率 / presence / ISI / spike 数`、层级与 duplicate/metric-invalid 标记，以及两个视图：全尺度视图，和用 `baseline_scale` 放大后专看基线与尾部噪声的视图。后者是判断"这是不是一个真正回到基线的胞外波形"的关键。

## 12.2 未标记即通过

审核语义是刻意的 fail-open，模块文档字符串里就是这么写的：**未标记的单元通过**。点击一张卡片意味着"删掉这个"，再点一次取消。

于是中断的审核只可能保留数据，不可能静默丢数据。设想相反的约定——必须逐个确认才保留：审阅者看到第 400 个单元时被打断，第二天从产物里导出决定，后面 1600 个从未被看过的单元全部被判为删除。而且这个损失在下游是不可见的，你只会看到单元数少了，不会看到原因。

这与第 11 章的 fail-closed 不矛盾，两者的不对称是有道理的：

| 环节 | 默认 | 理由 |
| --- | --- | --- |
| 自动分层 | fail-closed（缺失即不通过） | 机器声称"我检查过"，无证据就不能声称 |
| 人工审核 | fail-open（未标记即通过） | 人没看过不等于人判定为坏；沉默不构成删除的依据 |

页面顶部的中文说明把这条规则直接写给审阅者看，`run_manifest.json` 里也记着 `default_semantics: "unmarked units pass; marked units are deleted"`，并且明确写下 `review_numbers_are_stable: false`。

## 12.3 页面指纹解决了什么

unit id 是分选器的任意整数编号。`recording_id|unit_id` 这个 `unit_key` 在**一次分选内部**是稳定的，跨分选则完全不稳定——重新分选之后，unit 5 是另一个神经元。

具体的失效场景是这样的：你导出审核页，花两小时标了 30 个要剔除的单元，导出 CSV。之后因为伪影策略调整（或者 Kilosort 升级），重跑了 `prepare` 和 `sort-prepared`，重新 `postprocess`，重新导出审核页。这时你手上那份两小时的 CSV 还在，很自然地拿去 apply。所有 `unit_key` 在新索引里都存在（编号范围重叠），校验全部通过，30 个单元被删掉——**但删的是 30 个完全不相干的神经元**。产物里没有任何一处会显示这件事发生了。审阅者的两小时不但白费，还主动污染了数据。

修复是给每次导出算一个内容指纹：`payload_fingerprint` 对规范化的 payload JSON 取 sha256 并截前 12 位。这个指纹随后被用在四个地方：

| 位置 | 作用 |
| --- | --- |
| 浏览器 `localStorage` 键 `maxone_mea_waveform_review_<fingerprint>` | 按指纹分命名空间，重新导出的页面不会预加载别的单元集上做的标记 |
| 页面上显示的 `<code id="fp">` | 让审阅者能读到并抄写 |
| 导出 CSV 的 `review_fingerprint` 列 | 决定随数据一起走 |
| `waveform_review_index.csv` 的 `review_fingerprint` 列 | apply 侧的期望值 |

`parse_browser_csv` 在索引带指纹时要求 CSV 必须有 `review_fingerprint` 列且值唯一并与索引一致，不符就拒绝，错误信息直接说"这些决定来自另一次导出（例如更早的一次分选），不能应用在这里"。

编号路径更脆弱，因为 `triage_sort` 的排序依赖 SNR 和标记状态，重新导出会把所有编号重排。所以 `parse_numbers_file` 要求**显式传** `--review-fingerprint`，缺失就报错，不匹配就报错。此外它还校验编号不重复、不出现索引里没有的编号。

## 12.4 curation 如何向下游传播

`apply-waveform-curation` 的第一条原则是不修改任何既有产物：

```bash
python -m maxone_mea.cli apply-waveform-curation \
  --derivatives DERIVATIVES \
  --browser-csv ~/Downloads/manual_waveform_review.csv
  # 审核目录、分选器与记录都由统一布局解析；--recording-id 可重复，用于只处理部分记录
```

`unit_quality_metrics.parquet` **永不被修改**。写出的是同级新文件 `unit_quality_metrics_manual_curated.parquet`，其中：

- 自动分层被冻结进 `automated_quality_tier` 和 `automated_quality_tier_enhanced`，插在原列右边；
- 被删除单元的**两列** tier 都改写为 `manual_excluded_waveform`，对应的 `_reason` 列追加 `; manual spike waveform review: delete`；
- 新增 `manual_review_no`、`manual_waveform_decision`（未在索引中的单元为 `not_reviewed`）、`manual_waveform_reviewed`、`manual_waveform_exclude`；
- 新增 `include_in_primary_sua_manual`——自动层级命中主队列**且**未被人工剔除。

这样"自动怎么判的"和"人怎么判的"两件事都可查，人工步骤可以从头重算。审核目录里另外落下 `manual_waveform_decisions.csv`、`manual_waveform_drop_units.csv` 和带输入 sha256 的 `manual_curation_manifest.json`。

传播靠两条路。其一，`unit-features` 与 `array-waveform-map` 在**执行时**调用共享闸门 `resolve_quality_metrics()`：curated 文件存在且其 `source_metrics_sha256` 与当前自动表一致就用它，过期则直接报错，所以从 `unit-features` 重跑就会带上剔除结果。驱动器在生成命令时只传自动表的路径，不替下游做选择——否则同一次调用里 `postprocess` 重写了自动表，下游仍会拿到绑定旧 unit id 的 curated 表。其二，`cluster-waveforms-group` 直接读波形表而不经过质量表，因此驱动器额外把决定传给它——否则群体波形聚类会看不到这些剔除。

```bash
# 推荐高层入口：应用审核 CSV 并锁定 Canonical MEA Bundle
mea resume ./my_study --review-csv ~/Downloads/manual_waveform_review.csv

# 或调用底层驱动继续运行下游阶段
python -m maxone_mea.bundled_workflows.run_mea_pipeline ... \
  --stages cluster-waveforms-group,unit-features,network
```

`apply-waveform-curation` **从不**由驱动器调用——剔除单元是必须由人签字的决定。驱动停下时会打印待审核的记录、应用命令，以及审核后应继续运行的阶段列表（例如 `--stages cluster-waveforms-group,unit-features,network,array-waveform-map`）。审核完成后不要再重跑 `sort-prepared` / `postprocess`：那会重写审核所绑定的质量表，驱动在已有完成审核时会拒绝，除非显式加 `--discard-manual-review`（意味着要重新审核）。`--ignore-manual-curation` 可以显式跳过审核，并会写进各阶段 manifest。

> **为什么"未标记"必须等于"保留"？**  
> 因为沉默有两种可能的含义——"我看过了，它没问题"和"我根本没走到这里"，而系统分不清。把沉默解释成删除，等于让每一次中断都无声地销毁数据；把沉默解释成保留，最坏的结果是一些本该剔除的单元留了下来，而它们仍然带着自动层级标签、仍然会被下游的 `quality_tier` 过滤看见。**可恢复的错误优于不可见的错误**——这也是页面指纹存在的同一个理由。

---

# 13　条件放电率、ISI 与掩膜分母

## 13.1 三种口径不能混用

同一批 spike 可以产生三种曲线，它们是**三个不同的估计量**，回答三个不同的问题：

| 口径 | 定义 | 回答什么 | 不能回答什么 |
| --- | --- | --- | --- |
| raw | 每个箱内 spike 数 / 该箱有效时长（Hz） | 绝对发放水平、跨单元的量级差异 | 时间形状的比较（高发放单元会主导任何平均） |
| within-unit scaled | 单元内部的变换，通常是极差或 z 型标度 | 时间**形状**——什么时候起、什么时候到底、什么时候回来 | 任何绝对速率；标度后的 0.5 不是 0.5 Hz |
| baseline-normalized | 相对各单元自身基线的比值或 log2 倍数变化 | 效应的**方向与幅度**，可跨单元聚合 | 基线接近零的单元（比值发散） |

`sua-and-figures.md` 的规定是：估计量必须显式声明，**每一个归一化表示旁边都要保留 raw 速率**。图 3 是 raw PSTH，图 4 才是 scaled/normalized PSTH，两者并列而不是二选一。

混用会怎么失效？如果把 scaled 曲线的纵轴写成 "Hz"，读者会以为给药期的 0.2 是 0.2 Hz，而它可能对应 8 Hz——标度是每个单元各自算的。反过来，如果只画 baseline-normalized 而不给 raw，一个基线 0.002 Hz、给药期 0.02 Hz 的单元会贡献一个 10 倍增长，在群体平均里压倒二十个真实的 1.5 倍变化；`activity_patterns` 里的 `rate_floor_hz: 0.001`、`baseline_silent_spike_max: 4`、`minimum_total_phase_spikes: 15` 就是为这类情况准备的门槛，而基线沉默的单元应当被显式标注或单列，不能混进比值分布里。

## 13.2 掩膜时间必须从分母里扣掉

`unit_condition_features.parquet` 把分母拆成可核对的几列：

| 列名 | 含义 |
| --- | --- |
| `declared_duration_s` | events.csv 声明的窗长 |
| `in_recording_duration_s` | 裁剪到记录时长之后 |
| `valid_duration_s` | 再扣掉 `bad_intervals` 之后的干净时长 |
| `excluded_duration_s` | `in_recording_duration_s − valid_duration_s` |
| `n_valid_intervals` | 该窗被掩膜切成了几段 |

`firing_rate_hz = n_spikes / valid_duration_s`，`valid_duration_s` 为 0 时给 NaN。分子那侧用 `mask_times_to_intervals` 只保留落在干净区间里的 spike，分子分母始终对应同一段时间。

用声明窗长当分母的失效场景很具体：某个相位里有 40% 的时间被饱和伪影掩膜掉了。spike 只在剩下 60% 的时间里被计数，分母却按 100% 算，得到的速率是真值的 0.6 倍。要命的是伪影分布**不是随相位均匀的**——灌流切换、加药、换液都集中在相位交界处，`maxwell_pharmacology.yaml` 的 `transition_exclude_before_s: 10.0` / `transition_exclude_after_s: 60.0` 正是为此。于是这个 0.6 倍的偏倚是相位特异的，长得和药物效应一模一样。

同一条纪律贯穿 MUA 侧：`vendor_mua_condition_rates.parquet` 的分母同样是好时间，1 秒群体速率的**每一个箱**都单独重算 `valid_duration_s`，所以跨掩膜边界的箱不会被当作完整 1 秒。

## 13.3 gap-safe ISI：跨掩膜的 ISI 是假的

`_isi_features` 接收的不是一个 spike 时间数组，而是 `times_by_interval`——按干净区间切好的列表。ISI 只在每一段内部用 `np.diff` 计算，各段结果再拼起来。

为什么必须这样？设想一段 12 秒的饱和伪影被掩膜掉，它前后各有一个 spike。如果直接对拼接后的时间序列求差，你会得到一个 12 秒的"ISI"。它不是任何神经元的真实间隔，只是一段被删掉的时间。这一个假值会推高 `isi_median_s`、推高 `isi_cv`、压低 `burst_isi_fraction`（因为分母里多了一个绝不可能 ≤ 0.1 s 的值）。

CV2 更糟，因为它比较**相邻**的两个 ISI。跨掩膜配对会把"伪影前最后一个 ISI"和"伪影后第一个 ISI"拼成一对，而这两者之间隔着被删除的十几秒。代码注释指出了后果的方向性：这会在**伪影最多的那些记录里**系统性地抬高 CV2。也就是说，"发放不规律"这个指标会与伪影负荷相关——如果疾病组的切片恰好更容易饱和，你会得到一个完全由数据质量驱动的"疾病组发放更不规律"的结论。所以 `cv2_parts` 只在每一段内部、且该段至少有两个 ISI 时才构造。

相关门槛：

| 配置键 | 默认 | 作用 |
| --- | --- | --- |
| `features.burst_isi_s` | 0.1 | ISI ≤ 该值计入 `burst_isi_fraction` |
| `features.min_spikes_for_isi` | 5 | 该窗总 spike 数不足时，四个 ISI 特征全给 NaN |
| `baseline_activity_clustering.min_gap_safe_isi_pairs` | 50 | 基线活动聚类要求的 gap-safe ISI 对数下限 |

给 NaN 而不是给 0，是同一个 fail-closed 思路：五个 spike 算出来的 CV 不是一个可用的估计量，让它以 NaN 的形式缺席，好过让它以一个看似合法的数字参与平均。

## 13.4 事件窗裁剪到录制时长

events.csv 里的窗是**声明的**端点，来自实验记录本或文件名解析，它们不保证落在 H5 的实际时长之内。`features.py` 与 `vendor_spikes.py` 现在都在窗长进入任何分母之前把它裁到 `[0, duration_s]`，并保留声明值以便对账：

| 列名 | 含义 |
| --- | --- |
| `declared_start_s` / `declared_stop_s` | 原始声明端点 |
| `start_s` / `stop_s` | 裁剪后的实际分析窗 |
| `in_recording_duration_s` | 裁剪后的窗长 |
| `event_outside_recording` | 该窗与记录完全无交集时为真 |

两个具体的失效场景：

其一，洗脱窗声明为 `[1200, 1800]`，而记录在 1500 s 就结束了。不裁剪的分母是 600 s，实际只有 300 s 的数据，速率被**低估两倍**。而洗脱窗恰恰是最后一个窗、也是最容易超界的窗，于是"洗脱期速率偏低"这个纯粹的记账错误会被读成"效应不可逆"。

其二，某个窗整个落在记录结束之后。不裁剪的话，spike 数是 0、分母是声明窗长，得到 `0.0 Hz`——一个看起来像"完全抑制"的强结论，实际上那段时间根本没有被记录。裁剪之后 `valid_duration_s = 0`，除法守卫给出 NaN，`event_outside_recording = True` 把原因写明。**NaN 会在下游被处理，假的 0.0 不会。**

`vendor_mua_summary.json` 汇总了裁剪的整体影响：`event_windows_clipped_to_recording`、`n_events_outside_recording`、`event_truncated_total_s`（所有窗被截掉的秒数之和）。如果最后一项不是接近 0，说明 events.csv 和实际记录时长对不上，应该回去修 protocol 而不是接受截断。

这里有一处必须由实验者负责的依赖：`unit-features` 的录制时长来自 `sorting/sorting_summary.json` 的 `duration_s`。如果这个文件缺失（例如只保留了 sorting 目录而清理掉了 summary），`sorting_duration_s` 为 None，代码会退回到信任 `events["stop_s"].max()`——此时**任何截断都检测不出来**，因为声明端点自己成了"记录时长"。所以清理中间产物时，`sorting_summary.json` 属于必须保留的元数据，它同时还携带 `sorter_name`、`sorter_params`、`sorter_param_filter_overrides` 和 `signal_preprocessing`。

> **三种口径能不能画在同一张图里？**  
> 可以并列，不能叠加，而且纵轴标签必须各写各的。raw、within-unit scaled 和 baseline-normalized 是三个不同的估计量：把 scaled 曲线读成绝对速率会把 0.2 当成 0.2 Hz；把 normalized 曲线单独呈现会让一个基线 0.002 Hz 的单元用 10 倍增长压倒二十个真实的 1.5 倍变化。管线的要求是每一个归一化表示旁边都保留 raw 面板，并把归一化统计量的名字写在图注里——审稿人第一个会问的就是分母是什么。
