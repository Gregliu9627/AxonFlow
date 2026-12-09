# 5　MaxOne H5：路由、采样与硬件高通

## 5.1 文件里到底有什么

一个 MaxOne 录制文件在磁盘上是一个 HDF5 容器，`io.py` 中的 `inspect_maxwell_h5` 会动态发现 `/data_store/data*`（MaxOne 默认 `/data_store/data0000`，MaxTwo 可按 `well`/`rec` 指定）并在做任何事之前检查六条核心路径是否同时存在——`groups/routed/raw`、`groups/routed/frame_nos`、`groups/routed/channels`、`settings/mapping`、`settings/sampling`、`settings/hpf`。缺任何一条就抛出 `Not a supported routed MaxOne recording; missing: [...]` 并停下，而不是退化成"尽力而为"的读取。这是刻意的：对一个结构不符合预期的 HDF5 文件，任何猜测式解析都会产出一份看起来正常、实际上把某个字段读错了的表。

紧接着是一个三重通道计数契约：`raw` 的第一维、`settings/mapping` 的长度、`groups/routed/channels` 的长度必须完全相等，否则报 `Channel contract failed`。为什么值得单独校验？因为 HD-MEA 是**路由**的：芯片上有远多于记录通道数的电极，每次实验只有一个子集被接到放大器上，而 `mapping` 是把 `channel`、`electrode`、`x`、`y` 绑在一起的唯一凭据。三个数字对不上，通道与几何坐标之间就发生了错位，而错位不会自己暴露——它会一路传到伪迹扫描的空间铺开、分选器的通道邻接、以及最后那张阵列波形图上，每一步都"成功"，每一步都错。

同样重要的是，这个文件里有**两条时间轴**。`frame_nos` 是采集端的墙钟帧号，`raw` 的列数是实际写进磁盘的样本数。`inspect_maxwell_h5` 把前者的端点记为 `raw_frame_start` 与 `raw_frame_stop_exclusive`（后者是 `frame_nos[-1] + 1`，半开），而 `duration_s` 用的是后者：`n_frames / sampling_rate_hz`。两者之差 `frame_span_extra` 就是采集时丢掉的帧数，允许范围是 `max(1, ceil(n_frames * 1e-4))`，负值或超出即报错。

| 字段 | H5 来源 | 下游用途 |
| --- | --- | --- |
| `sampling_rate_hz` | `settings/sampling` | 所有秒↔帧换算 |
| `hardware_hpf_hz` | `settings/hpf` | LFP 资格门（第 21 章） |
| `gain` / `lsb_volts` | `settings/gain` / `settings/lsb` | 仅 `lsb_volts` 被消费，见 5.3 |
| `spike_only` | `/assay/inputs/spike_only` | 是否存了连续电压 |
| `n_frames` / `duration_s` | `raw.shape[1]` | 存储样本时间轴的长度 |
| `raw_frame_start` / `raw_frame_stop_exclusive` | `frame_nos` 首末 | vendor spike 的帧号窗口 |
| `x_min_um` … `y_max_um` | `settings/mapping` | 路由区域范围 |

有一处实现细节值得知道：那六条必检路径之外，`/version`、`/mxw_version`、`/assay/inputs/spike_only`、`spikes`、`events` 等辅助字段会做防御性读取（缺失时自动标注未知/空集合而非盲猜）；多段 `;` 拼接的 H5 文件还会交叉校验各段采样率、`gain` 与 `lsb_volts` 一致性。

## 5.2 spike_only 不等于"只有 spike"

`spike_only` 在 H5 里是一个字符串，代码用 `str(value).strip().lower() == "true"` 判定。`spike_only=false` 的含义是：连续电压被存下来了。它**不**意味着这段连续电压是宽带的，也不意味着它适合做任何低频分析。这是整个流程里最容易被误读的一个字段，因为它的名字听起来像在描述频带，实际上只描述"存了什么"。频带由 `settings/hpf` 决定，两者互不蕴含。

不管 `spike_only` 取什么值，文件里通常都还有一个 `spikes` 数据集：MaxLab 在采集时做的在线阈值检测。这些检测是**电极级的多单位活动**，不是分选出来的单个神经元。`export_vendor_spikes` 导出时把幅值单位硬编码为 `vendor_native_unverified`，summary 里还带两条固定告诫：`amplitude_warning` 和 `entity_warning`（vendor 检测是电极级 MUA，不是分选单元）。把它们叫作"单元"是审稿人第一个会抓的地方。

这些检测还有一个技术上的陷阱：它们用 `frameno`（墙钟帧号）计时，而掩膜、分选、LFP 全部活在存储样本时间轴上。导出时代码通过 `np.searchsorted(frame_nos, frames)` 将每个有效帧号单调映射回实际存储样本索引，并丢弃落在 `[raw_frame_start, raw_frame_stop_exclusive)` 之外的检测（同时在存在刺激脉冲时排除脉冲消隐区间）。即便如此，一旦采集过程中掉过帧且掉帧落在非掩膜区，两条时间轴仍可能出现偏移；`check_frame_drop_alignment` 会量化 `frame_drop_offset_s`，并在默认未启用 `vendor_mua.allow_unmasked_frame_drops: true` 时拒绝套用可能错位的掩膜。

为什么不干脆"差不多对齐就用"？因为错位的掩膜是**双向**错的：本该删掉的饱和时段被当成好时间计入分子和分母，同样长度的一段真正干净的时间却被无辜扣掉。两个方向不会互相抵消，它们只是让你既保留了伪迹又损失了数据，而 `bad_fraction` 看上去完全正常。

## 5.3 gain、LSB 与"什么时候才能说 µV"

`inspect_maxwell_h5` 会把 `settings/gain` 和 `settings/lsb` 原样读进 `RecordingInfo`，写进 `inventory.parquet`。但请注意一件事：整条 QC 与伪迹扫描链路**从不使用它们**。`qc.py` 和 `artifacts.py` 里每一次 `get_traces` 都写着 `return_in_uV=False`，所有统计量的列名都以 `_count` 结尾——`median_count`、`mad_sigma_count`、`rms_count`、`p01_count`、`p99_count`。审计脚本的谱功率列叫 `median_band_power_adc2`，不是 `uV2`。

在这条管线里，唯一会把计数换成物理单位的地方是 `array-waveform-map`：如果能从原始 H5 头里读到非零的 `lsb_volts`，就取 `lsb_uv = lsb_volts * 1e6` 作换算系数，产物里 `amplitude_unit` 写 `uV`、`lsb_uv` 记下具体数值、色标标注 µV；读不到（非 MaxWell 输入或读取抛异常）就打印一句提示并保持 `adc_counts`。换算系数和单位标签一起进产物，任何人拿到那张图都能反推它是怎么来的。

| 单位标签 | 出现位置 | 含义 |
| --- | --- | --- |
| `*_count` 列 | `channel_qc.parquet`、`sampled_chunks_qc.parquet` | 原生 ADC 计数，未换算 |
| `vendor_native_unverified` | `vendor_spikes` 的 `amplitude_unit` | 厂商幅值，单位未经核实 |
| `median_band_power_adc2` | `spectral_band_power.csv` | 计数平方，不是 µV² |
| `adc_counts` / `uV` | `array_waveform_map_*` 的 `amplitude_unit` | 取决于是否拿到验证过的 LSB |

看起来更省事的替代方案当然是"读入时一律转成 µV，之后都不用想单位"。这条路的收益和代价严重不对称，本章末尾的引用块会展开。

**这件事必须由实验者决定**：H5 头里的 LSB 是否可以当作"已验证"。可接受的验证方式是拿一个已知幅度的注入信号或厂商标定记录去核对。在那之前，产物里写 ADC counts 是诚实的，把它改写成 µV 是编造。

## 5.4 硬件高通滤波是一次不可逆的选择

`settings/hpf` 记录的是**模拟**高通截止频率，它作用在 ADC 之前。MaxOne 的 AP 配置通常是 300 Hz，LFP 配置是约 1 Hz。300 Hz 的硬件高通意味着：低于 300 Hz 的信号在被数字化**之前**就已经被衰减，并且相位被扭转了。数字滤波只能改变已经存下来的东西，它无法恢复一个在采样前就丢失了幅度、在通带边缘附近被非线性移相的成分。

`audit_maxwell_recording.py` 的 `lfp_decision` 把这条规则固化成三个互斥的结论：没有连续流或 `spike_only=true` → `not_available`；`hpf_hz <= 5` → `candidate_wideband_for_lfp`（并提醒仍需核实传递函数和伪迹）；否则 → `not_valid_for_standard_lfp`，理由直接写进 JSON："Hardware HPF is 300 Hz. Sub-cutoff amplitude and phase are distorted at acquisition."

报告里还有一条固定的 `interpretation_guardrail`：高硬件高通之后残留的低频功率**不等于**被恢复的 LFP，不得改称为 LFP。这条话专门针对一种很有诱惑力的做法——300 Hz 高通之后 1–4 Hz 频段的积分功率仍然是个非零数字，它在药物相和基线相之间甚至可能有差异。那个差异是真的（它是残余、混叠、共模的某种组合），但把它叫作 delta 功率是错的。

配置层面，`default.yaml` 的 `lfp.max_hardware_hpf_hz: 5.0` 与 `enforce_eligibility: true` 复刻了同一条界线，`maxwell_pharmacology.yaml` 在注释里明确写着不要为了强行跑 LFP 而调低这个阈值。第 21 章会展开这个资格门的完整行为、它写出的资格报告、以及 `enforce_eligibility: false` 唯一正当的用途（产出明确标注为残余审计的产物）。

**这件事必须由实验者决定，而且必须在采集前决定。** 如果研究问题需要 LFP，硬件高通要在录制时就设成低通带；分析阶段没有任何补救办法。

## 5.5 先审计，再处理

审计脚本直接读 H5，不建缓存、不解压、不写中间二进制：

```bash
python scripts/audit_maxwell_recording.py RECORDING.h5 \
  --output-dir DERIVATIVES/audit

# 附带谱检查：从每个相位各取一个起点（常规项目也可直接运行 `mea doctor --dir ./my_study`）
python scripts/audit_maxwell_recording.py RECORDING.h5 \
  --times-s BASELINE_START,DRUG_START,WASHOUT_START \
  --segment-seconds 4 --output-dir DERIVATIVES/audit
```

谱审计那一段的做法决定了那些数字能回答什么问题。对每个起点，脚本读取全部路由通道的一个片段（MaxOne 的 HDF5 分块跨全部通道，一次读全反而比挑通道读更省），先算跨通道中位数作为共模参考，再选 32 个等距通道，减去各自的时间中位数、再减去去均值后的共模，然后做 Welch（Hann 窗、`nperseg = min(65536, N)`、50% 重叠、`detrend="constant"`、密度标度）。通道间取中位 PSD，再在十个预定频带上做梯形积分。`--segment-seconds` 短于 2048 个样本会直接报错——太短的窗口给不出可用的频率分辨率。

先审计的理由很实际：`prepare` 阶段产出的 AP 二进制是未压缩的 `n_channels × n_frames × 2 字节`，700 通道两小时的录制就是两百 GB 量级。在花掉那份磁盘和那几个小时之前，先花两分钟确认采样率、通道数、`spike_only` 和 `hardware_hpf_hz` 确实是你以为的那样。审计脚本还会列出全部数据集路径（`datasets`）和"看起来像连续流"的候选（路径以 `/raw`、`/sig`、`/lfp` 结尾）。

> **为什么不在读入时就把 ADC counts 换成 µV？**  
> 因为换算是一次乘常数，管线里没有任何判断会因此改变（稳健 z、比例阈值、以 MAD 为单位的判据全都尺度不变），收益为零；而代价是把"未经验证的头字段"伪装成"物理测量"。如果某个文件的 `lsb` 缺失、为零，或厂商改了它的定义，整张表的 µV 会静默地错掉，而下游没有任何一步有能力发现——因为所有下游判断本来就与尺度无关。只有在 LSB 被独立核实之后，`array-waveform-map` 才会打上 `uV` 标签，并把 `lsb_uv` 一起写进产物。

---

# 6　协议表、半开区间与实验单位

## 6.1 从协议 YAML 到 recordings.csv / events.csv

管线接受两种方式生成元数据表，可信度不同。

第一种是从文件名解析。`maxone_mea.cli inventory` 调用 `events.py`，按 `filename_semantics: initial_condition_transition_minutes` 切分：第一个条件标签从 0 秒开始，每个标签后跟的分钟数是**这一段的结束、下一段的开始**，最后一个分钟数是预定的录制终点。于是 `VEH_18_DRUG_37_VEH_60` 解析成 VEH `[0, 1080)`、DRUG `[1080, 2220)`、VEH `[2220, 3600)`。相位角色不靠硬编码的介质名认出：列在 `condition_concentrations_nM` 里的是药物相 `drug_<X>`，第一个非药物条件是 `baseline_<X>`，药物之后回到非药物条件是 `washout_after_<X>`。代价是 `condition_concentrations_nM` 必须写全——漏掉一个药物 token，它会被当成基线或洗脱。

这条路径还会去同目录找 PNG 注释：用 H5 文件名前 13 个字符 glob，对候选打分。打分的第一顺位是**终点与实际时长的差**，第二才是识别出的标签数。为什么终点优先？因为若按"标签多者胜"，一个提前结束的录制很容易借来隔壁跑满全程的 PNG 注释，最后一相凭空多出十几分钟。异常都写进 `event_parse_warnings.csv`：未标注的终端区间、非递增端点、以及 `duration_tolerance_s`（默认 90 秒）之外的时长不符；覆盖不到录制末尾时还会补一行显式的 `UNLABELED` / `MISSING_TERMINAL_INTERVAL` 相位，而不是悄悄让最后一段变短。

第二种、也是应当用于正式分析的方式，是使用 `mea init` 生成并审阅的 `experiment_sheet.xlsx`（参见 `README.md`），或人工审阅过的协议 YAML：

```bash
python scripts/make_protocol_tables.py PROTOCOL.yaml \
  --output-dir DERIVATIVES/metadata
```

```
DERIVATIVES/metadata/
├── recordings.csv                 # recording_id, recording_path, experimental_unit_id, subject_id, group
├── events.csv                     # 每相一行：phase/condition/concentration_nM/start_s/stop_s
└── protocol_table_manifest.json   # duration_s, protocol_stop_s, duration_difference_s
```

这个脚本做三件文件名解析做不到的事。它强制相邻相位**严格连续**：`abs(start_s - previous_stop) > 1e-6` 就退出并告诉你期望的 `start_s`。它要求 `stop_s > start_s`。最重要的是，它打开 H5 读出真实时长，把最后一相的 `stop_s` 与之对账，差值超过 `duration_tolerance_s`（示例协议里是 1.0 秒）就拒绝写表，除非显式加 `--allow-duration-mismatch`。手写 CSV 得不到这个对账。

**这些必须由实验者决定**：相位边界的真实时刻究竟以阀门切换为准还是以药物到达组织为准（两者相差一个灌流死体积的时间）、`uncertainty_s` 填多少、浓度数值、`confirm_status` 是 `draft` 还是 `confirmed`。管线保证这些字段被一致传播，不保证它们是对的。

## 6.2 为什么区间是半开的 [start, stop)

`[start, stop)` 不是风格偏好，它是代码里被反复兑现的同一条语义：

| 位置 | 代码 |
| --- | --- |
| `intervals.mask_times_to_intervals` | `(times_s >= start_s) & (times_s < stop_s)` |
| `vendor_spikes._assign_conditions` | `searchsorted(starts, t, side="right") - 1`，再加 `times_s < stops` |
| `vendor_spikes.export_vendor_spikes` | `frames >= raw_frame_start` 且 `frames < raw_frame_stop_exclusive` |
| `contracts.validate_analysis_contracts` | 重叠判据是严格小于：`start_s[1:] < stop_s[:-1]` |
| `lfp.bands` | 配置注释写明 half-open `[low, high)` Hz |

如果改成闭区间会发生什么？恰好落在边界样本上的 spike 会同时满足两个相位的条件，两边计数各加一。在 20 kHz、两个边界的录制里这只是几个 spike，听起来无关紧要；真正的问题在分母：两相的 `valid_duration_s` 之和会超过录制时长，比率不再可加。反过来留缝——比如为"避免重叠"把 `stop_s` 写成 `1199.99995`——漏掉的样本无声消失，总计数少于实际，而且没有任何一列会记录这件事。

正因为重叠检查用的是严格小于，`stop_s == 下一个 start_s` 是**合法且唯一正确**的写法。人为拉开一点缝隙既过不了 `make_protocol_tables.py` 的连续性检查，也在下游制造不可见的数据损失。

## 6.3 事件窗口必须落在录制之内

`events.csv` 里的 `start_s`/`stop_s` 是**声明的**端点，来自实验计划而不是文件。两者不一致是常态：计划录 120 分钟，实际因为磁盘满、操作员中止或采集软件崩溃在 115 分钟停下。

现在 `vendor_spikes.py` 和 `features.py` 在把任何窗长送进速率分母之前，都先把窗口 clip 到 `[0, duration]`，并把结果写进产物：

| 列 | 含义 |
| --- | --- |
| `declared_duration_s` | 协议声明的窗长，未经裁剪 |
| `in_recording_duration_s` | 裁剪到录制时长之后的窗长 |
| `event_outside_recording` | `in_recording_duration_s <= 0`，即相位完全落在录制之外 |
| `valid_duration_s` | 再扣掉 `bad_intervals` 后实际可观测的干净秒数 |
| `excluded_duration_s` | 二者之差（`features.py` 侧） |

`firing_rate_hz` 的分母是 `valid_duration_s`，用 `np.divide(..., where=valid_duration_s > 0)` 保护——分母为零时结果是 `NaN` 而不是 0.0。summary 侧新增 `event_windows_clipped_to_recording`、`n_events_outside_recording` 和 `event_truncated_total_s`（被截断的总秒数）。

部分超出的情况同样值得警惕。一个声明为 `[1200, 1800)` 的洗脱相落在 1500 秒结束的录制上：未裁剪的分母是 600 秒，实际只观测了 300 秒，速率被系统性低估两倍。这个偏倚的方向恰好和"洗脱应当恢复"相反——你会看到一个不恢复的洗脱，从而得出药效不可逆的结论，而真实原因只是录制提前结束了。

有一处必须诚实说明：`features.unit_condition_features` 的 `sorting_duration_s` 若为 `None`，函数会回退到 `events["stop_s"].max()` 当作时长，此时**截断无法被检测**——"录制时长"就是由声明端点定义的。文档串明确要求知道真实时长的调用者显式传入。

**这件事必须由实验者决定**：超出录制的相位是删掉、缩短，还是保留为 NaN 并在方法里说明。管线只负责不撒谎。

> **为什么不能直接把 0 Hz 当作"完全抑制"？**  
> 因为 0 Hz 是一个合法的、有生物学含义的**测量结果**，而窗口落在录制之外意味着**根本没有测量**。把后者写成前者，下游每一步都会把它当成最强的效应：组均值被拉低、log2FC 撞上 `rate_floor_hz`、`response_patterns` 把它标成完全响应的单元。更糟的是它不触发任何 QC——分母大于零，数值有限，格式合法。一个纯粹的记账错误就这样伪装成了这批数据里最漂亮的药理结果。NaN 会在统计里被显式丢弃或报错，0 Hz 不会。

## 6.4 实验单位：谁才是一个独立样本

`contracts.py` 把 `experimental_unit_id` 列为必填，`validate_analysis_contracts` 的文档串直接给出理由：把电极、分选单元或重复录制当成独立的生物学重复，是 MEA 研究中制造虚假精度的主要来源。一块芯片上有一千个通道，各算一个 n 的话任何组间差异都会显著。

校验器围绕这一点建立了层级一致性约束：一个 `experimental_unit_id` 只能对应一个 `subject_id` 和一个 `group`，一个 `subject_id` 只能对应一个 `group`，违反都是 error。`subject_id` 缺失时从 `experimental_unit_id` 复制、`group` 缺失时赋 `"all"`，各给一个 warning——这两个 warning 不是可忽略的噪声，它们意味着你的分组信息没有真正进入表里。

`group.py` 把这个层级用在推断上。`inference_unit: auto` 的含义是：只要有任何一个 subject 贡献了多于一个实验单位，推断单位就自动上升到 `subject_id`，否则用 `experimental_unit_id`。选定结果写进 `inference_unit_type` 列，n 数写进 `n_inference_units`。`minimum_n_for_test: 6` 是做检验的最低 n，不足时只输出描述统计。校验报告里还有一行写死的 `replicate_warning`："Inferential replication uses experimental_unit_id, never electrodes or sorted units."

**这件事必须由实验者决定**：同一只动物的两张切片算不算独立。它们共享基因型、饲养史、处死时间和解剖操作，多数设计里不独立；管线通过 `subject_id` 给了你表达这件事的位置，也会在检测到"一个 subject 多个实验单位"时发 warning，但它无法替你判断哪一层才是随机化单位。

## 6.5 契约校验会拦下什么

```bash
axonflow validate \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --output-dir DERIVATIVES/validation
```

| 严重度 | 触发条件 |
| --- | --- |
| error | 缺必需列：`recordings` 的 `recording_id` / `recording_path` / `experimental_unit_id`，`events` 的 `recording_id` / `event_id` / `start_s` / `stop_s` / `condition` |
| error | `recording_id` 重复；`(recording_id, event_id)` 重复；`experimental_unit_id` 为空 |
| error | `recording_path` 文件不存在（`require_source_files=True` 时）；`events` 引用未知 `recording_id` |
| error | `start_s`/`stop_s` 非有限、`start_s < 0`、`stop_s <= start_s`；同一录制内区间重叠 |
| error | 一个 `experimental_unit_id` 对应多个 `subject_id` 或 `group` |
| error | 某些录制没有任何事件 |
| warning | `subject_id` 或 `group` 缺失（分别从 `experimental_unit_id` 复制、赋 `"all"`）；或同一 `subject_id` 映射多个 `group`（仅允许用于有意为之的同源供体/分脑区配对设计） |
| warning | 存在贡献多个实验单位的 subject（提示推断应聚合到 `subject_id`） |

缺列是短路的：一旦发现必需列缺失就立即返回，不再做后续检查，所以修完缺列要重跑一次才能看到剩下的问题。校验器同时写回规范化后的表——`recordings_validated.csv` 里 `recording_path` 已解析为绝对路径，`events_validated.csv` 里缺失的 `phase` 已用 `condition` 填上——后续阶段应当消费这两份而不是原始输入。

有两件事 `validate` **不做**。第一，它不打开 H5，因此**不检查事件窗口是否落在录制时长之内**；该保护实际由第 3 章、第 27.3 节的重入规则配合 `mea init` / `make_protocol_tables.py` 的时长对账，以及 6.3 描述的运行时裁剪共同完成。第二，它不检查相位之间是否留有缝隙——重叠是 error，但两相之间空出三十秒完全合法，连续性只由 `make_protocol_tables.py` 与 Excel 协议编译强制。手写 `events.csv` 会把这两道防线一起绕过。

---

# 7　通道 QC：先决定什么还能被观察

## 7.1 采样窗口而不是全时程

`compute_sampled_qc` 不读整条录制，它只读若干段短窗口。`choose_qc_chunks` 的规则是：如果总时长不超过 `chunk_duration_s` 就只取一块；否则在 `[margin, duration - margin]` 上取 `n_uniform_chunks` 个等距点（`margin` 是半块长），各自减去 `margin` 得到块起点；如果 `include_condition_midpoints` 为真且传了事件表，再把每个事件的中点也加进来；最后统一 clip 到 `[0, duration - chunk]` 并按 6 位小数去重。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `chunk_duration_s` | 0.5 | 每块的秒数 |
| `n_uniform_chunks` | 12 | 均匀分布的块数 |
| `include_condition_midpoints` | true | 额外在每个事件中点采一块 |

代入一个两小时、三相位的录制：12 × 0.5 = 6 秒均匀采样，加 3 个相位中点共 7.5 秒，占全程约 0.1%。为什么这样够用？因为通道级的"死、噪、平"是**硬件属性**，在时间上高度稳定——一个焊点虚接的通道不会在第 47 分钟突然变好。而全时程的逐通道分位数在 700–1000 通道 × 每通道 1.44 亿样本的规模上根本不可行，`_channel_metrics` 里连 p01/p99 都只用 `traces_f[::10]` 做确定性时间降采样，就是因为完整排序的内存开销不可接受。

代价被显式记录下来，不靠读者记忆。`channel_qc` 有一列 `qc_scope` 固定为 `sampled_chunks`；`qc_summary.json` 里有 `scope_warning: "Sampled QC only; run full artifact scan before production sorting"`，还有两个不同的覆盖度数字：`sampled_duration_s` 是块的**并集**长度，`sampled_chunk_seconds_total` 是块秒数的简单求和。两者不等说明有块相互重叠（短录制上事件中点和均匀点会撞在一起），实际覆盖比你以为的少。

事件中点那一块的作用值得单独说：如果只做均匀采样，一个只在药物灌注期间才出问题的通道有相当概率整个躲进采样缝隙。把每个相位的中点纳入，至少保证每个实验条件都被看过一眼。

## 7.2 稳健统计量与三类排除

每一块里，`_channel_metrics` 对每个通道计算：时间中位数 `median_count`；在 `300 Hz` 零相位高通滤波后估计的背景噪声 `mad_sigma_count` 与 `rms_hpf_count`（避免 1 Hz 宽带记录的生理慢波 LFP 扭曲 AP 噪声基线），同时保留未滤波宽带 `rms_count`；降采样分位数 `p01_count` / `p99_count`；以及 `flat_fraction`，即相邻样本完全相等的比例（`mean(diff(traces, axis=0) == 0)`）。跨块聚合用的是**中位数**而不是均值：某一块恰好撞上一段伪迹，不应该改变整条通道的结论。

判据建立在 `robust_z(log1p(rms_hpf_count))` 上——先取 `log1p` 再做以中位数为中心、以 1.4826×MAD 为尺度的稳健 z。

| 标签 | 判据 | 配置键 | 默认值 |
| --- | --- | --- | --- |
| `noisy` | RMS 异常且背景 MAD 抬高，或背景 MAD 单独达到排除阈值 | RMS robust z、MAD 比值 | z > 6 且比值 ≥ 1.5，或比值 ≥ 4 |
| `dead` | RMS 异常低，或非零背景 MAD 显著降低 | RMS robust z、MAD 比值 | z < −6 或 0 < 比值 ≤ 0.25 |
| `flat` | `flat_fraction >` | `flat_fraction_max` | 0.98 |

先说为什么要取 `log1p`。通道 RMS 的分布是重右偏的，直接做 z 会让高端极度稀疏、低端挤成一团，结果是 `dead` 阈值在实践中几乎不可达，而 `noisy` 一抓一大把。取对数把它拉成大致对称的分布，两个方向的阈值才有可比的严格程度。

再说为什么阈值是 ±6 而不是常见的 ±3。这是**异常剔除**，不是质量门槛。HD-MEA 上通道 RMS 本来就横跨一个数量级，±3 会把大量正常但安静的通道判成 `dead`。而"安静"恰恰可能是药物抑制的结果——在 QC 阶段就把它们剔掉，等于在做测量之前先把答案删掉了，而且删除的方向与自变量相关：药物相里安静的通道更多，被误删的也更多。QC 这一步的任务只有一个，就是移除明确的硬件失效；所有需要对照才能下的生物学判断都留给后面有基线可比的阶段。

`flat_fraction_max: 0.98` 同理。真实的 10-bit 数据即使在安静通道上也有大量相邻样本完全相等，把阈值设到 0.5 会误伤一片；0.98 只抓"几乎完全卡住"的通道。

多个原因会被同时记录：`qc_label` 用 `+` 连接（如 `dead+flat`），`exclusion_reason` 用 `;` 连接，`is_good` 就是 `qc_label == "good"`。之后按 `channel_id` 左连接 `recording_channel_table` 取几何坐标，用 `validate="one_to_one"` 约束，任何 `electrode_id` 为 NaN 都会抛出"Some recording channels could not be joined to the extractor mapping"。`geometry_available` 列如实记录提取器有没有给出坐标——没有的话 `x_um`/`y_um` 是 NaN 而**不是**编造的零。

背景 MAD 比值以有效参考通道的 MAD 中位数为分母，参考集剔除了零 MAD、平坦和饱和通道。高 RMS 缺少背景噪声支持、或 MAD 比值达到 2 倍但尚未满足排除条件时，查看 `noise_review` 和原始波形。`qc_summary.json` 的 `sampled_fraction` 是抽样窗口去重后占全记录的比例。`channel_id` 对应放大器通道，`electrode_id` 对应采集映射中的物理电极；设备未提供时电极列留空。

## 7.3 饱和检测与 ADC 轨

第四个标签 `saturated` 的机制和前三个完全不同：它不是统计判据，而是硬件边界判据。`saturation_fraction = mean((traces <= adc_min) | (traces >= adc_max))`，注意它算在**原始整数** traces 上，不是 float32 副本——比较的是采样值有没有撞到 ADC 的量程边界。

| 配置键 | `default.yaml` | `maxwell_pharmacology.yaml` |
| --- | --- | --- |
| `qc.adc_min_count` | `null` | 0 |
| `qc.adc_max_count` | `null` | 1023 |
| `qc.saturation_fraction_max` | 0.0001 | 继承 |

`null` 的语义是**关闭检测**：`_channel_metrics` 在 `adc_min` 或 `adc_max` 为 `None` 时直接返回一个全零的 `saturation_fraction`，于是没有任何通道会被标成 `saturated`。关键是——`qc` 这个命令在这种情况下**不报错**，它只在 `qc_summary.json` 里写一行 `saturation_detection_enabled: false`。这和 `scan-artifacts` 的行为不同（那里会直接拒绝运行），第 8.4 节解释为什么两者的处理可以不一样：在 QC 阶段饱和只是四个标签之一，关掉它还有三个判据在工作；而在硬掩膜阶段饱和是默认的唯一理由，关掉它整个掩膜就空了。

`saturation_fraction_max: 0.0001` 是万分之一。一块 0.5 秒 × 20 kHz 的窗口有一万个样本，万分之一就是**一个样本**。换句话说：在采样窗口里撞轨一次就出局。为什么这么严？因为撞轨意味着放大器已经进入非线性区，那一段的波形形状不再是输入的形状——而分选器唯一看的就是形状。一个偶尔削顶的通道会稳定地产出畸变模板，那些模板看起来像单元、有像样的 SNR、通过 ISI 检验，然后作为"神经元"进入你的结果。

**这件事必须由实验者决定**：这块芯片、这个 dtype 的真实 ADC 轨是多少。两个方向都会出错——填得太窄会把正常的大幅信号判成饱和并大量剔除好通道，填得太宽等于悄悄关掉检测。正确做法是从 H5 里 `raw` 的 dtype 和厂商文档确认，而不是照抄 0/1023；`maxwell_pharmacology.yaml` 里的 0/1023 是 MaxOne 10-bit 的值，换一代硬件就未必成立。

## 7.4 通道 QC 不标记时间段

`is_good` 是一个通道级的布尔值，覆盖整条录制。它回答的是"这个电极还能不能被观察"，它**不**回答"什么时候能被观察"。这两个问题正交，缺一不可，而混淆它们会产生一种特别难发现的错误。

具体设想一下：灌流管里进了一个气泡，三分钟内四十个通道反复饱和。两小时的录制里，QC 的十二个均匀块有很大概率一块都不落进那三分钟；即便运气不好落进一块，跨块聚合取的是**中位数**——一块的 `saturation_fraction = 1.0` 拉不动十二块的中位数。结果是这四十个通道全部标记为 `good`，那三分钟的伪迹原封不动地进入分选器和速率分母。QC 报告上什么都看不出来，因为 QC 从设计上就没在看那段时间。这正是为什么第 8 章的全时程扫描不是可选的补充步骤，而是必须跑的第二道防线：QC 定义**通道集合**，扫描定义**时间集合**。

`is_good` 会被三个下游阶段消费，每一处都有各自的失败守卫。`scan-artifacts` 只从 `is_good` 通道里挑扫描子集，一个都没有就抛 "No QC-passing channels available for artifact scanning"。`prepare` 用它选通道，与录制通道 id 无交集时抛 "No QC-passing channels match the recording channel IDs"。`vendor-mua` 用它给每个 spike 打 `channel_is_good`，并且把 good 通道集合当作速率表的通道全集（`analysis_channels`），以便保留零计数的通道×条件组合——丢掉这些组合会让 MUA 均值以"有活动"为条件，系统性抬高被抑制条件的估计。

最后一处守卫值得单独强调，因为它防的是一种完全静默的失效。`channel_qc` 的 `channel_id` 来自 SpikeInterface 提取器，而 H5 `spikes` 数据集里的 `channel` 字段是另一套编号；如果 QC 表是按电极号建的，两个集合可能**完全不相交**。朴素写法 `.map(good).fillna(False)` 会把每一个 spike 标成坏通道，于是所有条件速率变成 0 Hz——而且是"合法的" 0 Hz，因为分母仍然大于零，不会退化成 NaN。代码因此在交集为空时直接 `ValueError`，并在消息里各打印五个双方的样本 id，让你一眼看出这是两套命名空间；部分匹配的情况则由 summary 里的 `qc_channel_match_fraction` 暴露出来。

> **为什么通道 id 对不上会比一次报错更危险？**  
> 因为 `.map(...).fillna(False)` 的结果不是缺失值，而是一份完整、格式合法、每个数字都有限的表：每个 spike 被标记为坏通道，每个条件的速率是 0.0 Hz，分母大于零所以除法正常返回。你会得到"药物完全抑制、洗脱不恢复"这个在药理实验里最容易被相信的结果，而真实原因只是 QC 表按电极号建、spike 流按通道号建。`export_vendor_spikes` 因此把空交集当作致命错误并列出双方样本 id——一次停机换掉一份看不出问题的假结果。

---

# 8　全时程伪迹扫描与硬掩膜

## 8.1 候选与硬掩膜是两件事

饱和扫描覆盖每个通过 QC 的电极和完整时间轴。同步电压和共模指标另外选取按空间排序的子集，默认最多 96 个通道。摘要分别报告实际扫描通道数。逐通道 RMS 也覆盖整段记录。每个读块计算去均值 RMS，与该通道抽样 QC 的 RMS 中位数比较。默认达到 3 倍或低至 1/3 的窗口进入候选表，记录 `channel_noise_review`、起止时间和比值，供检查晚期噪声变化或放电变化。

扫描按 `scan_chunk_duration_s`（5 秒）分块读取，每块内算三个逐采样点的量，再在 `metric_bin_s`（0.01 秒）的小格里取最大值：

| reason | 测量什么 | 判据 | 默认阈值 |
| --- | --- | --- | --- |
| `cross_channel_voltage` | 同一采样点上偏离超过阈值的通道**比例** | `≥ channel_occupancy_threshold` | 0.25（阈值 `voltage_threshold_sigma` = 10σ） |
| `common_median` | 通道间中位数相对参考噪声的幅度 | `≥ common_median_threshold_sigma` | 12 |
| `saturation` | 撞 ADC 轨的通道比例 | `≥ saturation_occupancy_threshold` | 0.10 |

电压阈值以单通道背景 MAD 估计噪声，共模阈值以跨通道中位数的估计标准差归一化。同一个电极连续触轨达到 `local_saturation_min_s`（默认 5 ms）时，保存精确的起止时刻和 `channel_id`。读块边界不会截断持续时间。阵列同步饱和和换液缓冲的 `channel_id` 留空。`rail_duration_s_by_channel` 记录各电极实际触轨秒数，包含短于硬掩膜门槛的触轨样本。

但只有 `hard_mask_candidate_reasons`（默认 `[saturation, flat_top_clipping]`）里列出的原因，才会进入 `bad_intervals.parquet`；此外启用默认 `closed_loop_channel_demotion: true` 时，全时程扫描还会将局部饱和超限（默认 `>0.5%`）或高频高通噪声漂移超限（默认 `>25%` 窗口）的个别坏电极自动降级并写出 `channel_qc_effective.parquet`，避免单通道故障抹掉全脑片公共干净时间。`candidate_requires_hard_mask` 做的是集合交——一个小格的 `reason` 是多个原因用 `;` 连成的字符串，只要含有一个硬原因，整格进掩膜。

```bash
# 推荐：使用高层预检命令（自动完成 QC + 伪迹闭环降级 + 漂移诊断 + MUA + 合规 LFP）
mea precheck ./my_study

# 或直接调用底层阶段驱动
python -m maxone_mea.bundled_workflows.run_mea_pipeline ... --stages qc,scan-artifacts
```

```
DERIVATIVES/recordings/<RECORDING_ID>/artifacts/
├── artifact_candidate_bins.parquet   # 全部触发格 + 连续诊断量
├── bad_intervals.parquet             # 仅硬原因 + 条件切换缓冲（会被下游消费）
├── channel_qc_effective.parquet      # 两阶段闭环降级后的有效通道 QC 表
├── artifact_scan_summary.json        # n_candidate_bins / bad_fraction / closed_loop_demotion …
└── run_manifest.json
```

## 8.2 同步事件可能是生物学网络爆发

这是本管线最重要的一条政策，也是最容易被"自动清洗"破坏的一条。

跨通道同步、幅度大、持续短——这正是**网络爆发**的定义。而 `cross_channel_voltage`（25% 的通道在同一采样点上超过 10σ）和 `common_median`（共模超过 12σ）在一次真实的群体爆发上必然触发。如果默认把它们掩掉，你不是在清洗噪声，你是在系统性地删掉信号最强的时间段。

更要命的是这个删除是**不对称**的。基线期爆发多，药物抑制期爆发少，于是基线被删掉的时间显著多于药物期。`valid_duration_s` 是速率分母，基线分母变小，基线速率被抬高，而药物期几乎不受影响——药效凭空被夸大。这不是随机噪声，是一个与自变量方向一致的偏倚，任何统计检验都无法把它区分出来，因为它长得和真效应一模一样。

所以默认只有 `saturation` 与 `flat_top_clipping`（硬件数字撞轨与模拟前端削顶）进硬掩膜：它们是可验证的硬件非线性失效，正常神经元活动不会让放大器长期卡在常数平台。`default.yaml` 在这一段的注释里写得很直白："Synchronous events may be biological network bursts. Only verified hard failures are blanked; review candidate bins before expanding this list."

第二类进入 `bad_intervals` 的东西是条件切换缓冲，但它不是**探测**出来的，而是从**审阅过的 events 表**推出来的。`include_condition_transitions: true` 时，对每个非零的 `events["start_s"]` 生成一段 `[boundary − transition_exclude_before_s, boundary + transition_exclude_after_s)`，reason 记为 `condition_transition`，source 记为 `events_table`。注意它**跨边界**：吃掉前一相的尾巴和后一相的开头。

| 配置 | `default.yaml` | `maxwell_pharmacology.yaml` |
| --- | --- | --- |
| `events.transition_exclude_before_s` | 1.0 | 10.0 |
| `events.transition_exclude_after_s` | 1.0 | 60.0 |

**这件事必须由实验者决定**：60 秒够不够，取决于你的灌流系统死体积、流速和换液时间常数。这个数字应当来自你自己的灌流标定（例如用染料或电导率测量到达时间），不是照抄配置文件。写小了，换液过程中的浓度梯度期被当作稳态药物期；写大了，你在每个边界白白丢掉 70 秒真实数据，而且丢的位置恰好是药效起效最快的那一段。

如果你确实有独立证据判定某类同步事件是伪迹（比如已经和刺激器日志对上时间），扩展 `hard_mask_candidate_reasons` 是一个**显式**动作：它写在 config 里，会被 `write_run_manifest` 记进产物，也会出现在 `artifact_scan_summary.json` 的 `hard_mask_candidate_reasons` 字段里。审稿人能看到你做了什么，这和默认就删掉是完全不同性质的两件事。

## 8.3 掩膜如何向下游传播

进入掩膜的区间先经过 `merge_intervals`：按起点排序，当 `row.start_s <= current.stop_s + merge_gap_s`（默认 0.05 秒）时合并，`reason` 和 `source` 取并集后排序去重再用 `;` 连接；结果 clip 到 `[0, duration]`，丢掉零长区间；编号为 `bad_interval_000001` 起的连续 id，并补上 `duration_s` 列。填充是**非对称**的：`pad_before_s: 0.01`、`pad_after_s: 0.02`，因为伪迹的尾巴（放大器恢复、滤波振铃）比它的前沿长。

单电极 MUA 和逐通道 LFP 带功率使用该通道及全阵列的掩膜。群体 MUA、阵列频谱、SUA 分选与网络统计使用各通道共同可观测的时间。重叠区间按并集扣除。

| 消费者 | 怎么用 | 不用会怎样 |
| --- | --- | --- |
| `vendor-mua` | 每个 spike 打 `time_is_good`；每个事件的分母是 `subtract_bad_intervals` 后的干净秒数；1 秒 bin 的 `network_rate` 也用逐 bin 有效时长 | 伪迹期的阈值穿越计入分子，而分母按名义窗长计算，速率被抬高 |
| `prepare` | `silence_periods(mode="zeros")` 把掩膜区间置零 | 伪迹进入分选器，产生大量假单元并污染真单元的模板 |
| `unit-features` | 每个单元每个事件按干净子区间切开，ISI 特征在**每个子区间内部**分别计算 | 跨掩膜缝隙的 ISI 是假的长间隔，污染 CV、CV2 和 burst 比例 |

`prepare` 那一步的**顺序**是有讲究的，代码注释专门解释了它。`unsigned_to_signed` 会减去 32768，而 MaxOne 的 10-bit 数据本来只在几百 counts 附近。如果不先 `center`（中位数居中，输出 int16）就直接置零，每一个掩膜边界都会变成一个约 32000 counts 的人工阶跃，而 Kilosort 的原生高通会把这个阶跃变成一个跨所有通道的同步瞬变——你为了删掉伪迹，反而制造了一个比原伪迹更整齐、更像"事件"的伪迹。

`excluded_duration_s = in_recording_duration_s − valid_duration_s` 让你随时能看到某个相位被扣掉了多少时间。这个数字异常大通常意味着切换缓冲和真实伪迹叠在了一起，值得回去看 `artifact_candidate_bins.parquet`。最后回指 5.2 的前提：vendor spike 活在帧号时间轴上，掩膜活在存储样本时间轴上，掉帧偏移超过 5 ms 时 `export_vendor_spikes` 拒绝套用掩膜。

## 8.4 默认配置为什么会主动报错

一个事实：`default.yaml` 同时写着 `hard_mask_candidate_reasons: [saturation, flat_top_clipping]` 和 `adc_min_count: null` / `adc_max_count: null`。用它直接跑 `scan-artifacts` 会得到一个 `ValueError`，消息里给出两条明确的出路。

这是**故意设计的**。两个设置单独看都合理：ADC 轨是硬件和 dtype 相关的，通用默认不该猜；饱和是唯一足够安全、可以自动清除的硬掩膜理由。但组合起来它们构成一个闭环——探测器永远不会触发，硬掩膜里永远只剩条件切换缓冲，而 `bad_intervals.parquet` 照常生成、`n_bad_intervals` 有值、每个阶段都返回成功。

> **为什么一个静默的空掩膜比一次报错更危险？**  
> 因为它没有任何症状。管线不报错，产物齐全，`bad_fraction` 接近零，看起来就像"这条录制很干净"——而这恰恰是你希望看到的结果，所以你不会去查。实际发生的是：饱和时段进了 `prepare` 的二进制、进了 Kilosort，在削顶期间产生大量假的阈值穿越（被分选成"单元"，或污染真单元的模板形状），同时那段时间照样计入 `valid_duration_s` 分母。分子被伪迹抬高，分母没有相应缩小，速率是错的；波形被削顶，细胞类型分类是错的。而这一切都发生在没有任何一个红色标志的情况下。一次报错让你停五分钟；一个空掩膜让你在几周后被问到"你怎么处理饱和"时才发现自己根本没处理。

为了让这件事不依赖你的记忆，`artifact_scan_summary.json` 和 `qc_summary.json` 都新增了 `saturation_detection_enabled` 字段，把探测器的开关状态写进产物本身。前者还有 `n_candidate_bins` 和 `n_hard_mask_candidate_bins` 两个分开的计数，以及一行固定的 `candidate_policy`。

出路只有两条，而且都必须是显式决定：

1. 配上**验证过的**该硬件 ADC 轨。`maxwell_pharmacology.yaml` 就是这么做的，在 `qc` 和 `artifact_scan` 两个 section 里各写一次 `adc_min_count: 0` / `adc_max_count: 1023`。
2. 从 `hard_mask_candidate_reasons` 里删掉 `saturation`，接受一个只含条件切换缓冲的掩膜——并在方法部分写明这条录制没有做饱和掩膜。

关于配置继承，有三件事需要知道。`extends: default.yaml` 里的相对路径按**子配置所在目录**解析，这也是 `maxwell_pharmacology.yaml` 能直接写文件名的原因。`_deep_merge` 是逐层深合并：两边都是 dict 就递归进去，否则整体替换——所以覆盖一个列表（例如 `hard_mask_candidate_reasons`）是**整体替换而不是追加**，你必须把想保留的项一起写全。

第三件是一个**已知弱点，必须如实知道**：合并不校验键名。写错的键会被当作一个新键静默地并进配置。`adc_max_counts: 1023` 不会有任何提示，`adc_max_count` 仍然是 `null`，然后你会撞上本节开头那个 `ValueError`——这次算你运气好，fail-loud 把一个拼写错误变成了一次停机，而不是一份看不出问题的错误结果。在没有 fail-loud 保护的配置项上（例如某个阈值），同样的拼写错误就会安静地让默认值继续生效。改完配置后花三十秒读一遍 run manifest 里回写的完整配置，是目前唯一可靠的自查方式。
