# 23　为什么统计单位必须是动物

前面几章把一条记录不断拆细：通道、单元、事件窗口、波形类别、网络端点。到这一章方向反了过来，所有这些东西必须重新塌缩成很少的几个数字，才被允许进入组间检验。这一步测量的不是"信号有多干净"，而是"这项研究到底观察了多少个互相独立的生物学个体"。`group.py` 在这里做的大部分工作是主动丢弃信息——把一张切片上的上千个单元压成一个均值，把一只动物的三张切片压成一行——因为不丢弃它们，置信区间会凭空变窄，而变窄的部分完全是假的。

> 电极数、单元数、时间窗口数在任何情况下都不是 n。可以写进方法学的 n，只有 `inference_unit_level` 表里 `inference_unit_id` 的去重计数；它属于哪个层级由同表的 `inference_unit_type` 一列自证，不需要读者相信作者的口头说明。

## 23.1 伪重复的三个来源

MEA 数据的诱惑在于数量：一块 MaxOne 芯片一次记录就能给出几千个通道、几百个单元、几十个时间窗口。把它们当作样本量，可以让任何微弱的组间差异获得极小的 p 值。伪重复有三个来源，它们看起来完全不同，但错误的机制是同一个：被当作独立观测的东西，其实共享同一个不可观测的随机效应。

| 来源 | 典型写法 | 共享了什么 | 后果 |
|---|---|---|---|
| 电极 / 单元 | "SNI 组 n = 1842 units，Welch t 检验 p < 1e-20" | 同一张切片的灌流、温度、切片损伤、贴壁质量、排序参数 | 组间差异被切片效应污染，p 值可以任意小 |
| 时间窗口 | "每片切 12 个 5 min 窗口，n = 12 × 8 = 96" | 同一次记录的全部条件；窗口之间高度自相关 | 有效样本量接近记录数，而非窗口数 |
| 同一动物的多张切片 | "n = 24 slices（8 只动物）" | 动物的基因型、损伤程度、手术当天状态、取材时间 | 动物间方差被误当作切片间方差 |

`contracts.py` 把第一层防线放在数据契约里而不是分析代码里。`RECORDING_REQUIRED` 强制 `recordings.csv` 必须有 `experimental_unit_id`，空值直接是 error；同一个 `experimental_unit_id` 对应多个 `subject_id`、或同一个 `subject_id` 对应多个 `group`，同样是 error。当有动物贡献了多个实验单元时，校验会给出 warning 并在报告里写明 `n_subjects_with_multiple_experimental_units`，同时报告字段固定携带一句 `replicate_warning: "Inferential replication uses experimental_unit_id, never electrodes or sorted units."`。这些检查跑在任何统计之前，所以一张把每个电极当成一行"样本"的元数据表根本进不了聚合阶段。

需要实验者决定的只有一件事，但它决定了后面一切：`experimental_unit_id` 和 `subject_id` 分别指什么。同一只动物取两张切片、每张切片记录三次，那么 `subject_id` 是动物，`experimental_unit_id` 是切片，`recording_id` 是记录。如果是原代培养或类器官，"动物"这一层可能根本不存在，此时把 `subject_id` 设为培养批次通常比设为孔位更诚实——批次才是共享培养基、传代次数和操作日的那一层。

## 23.2 先聚合，再检验

`summarize_experiment()` 的结构是一部三级阶梯，每一级都是无权重均值，检验只发生在最后一级。

| 层级 | 输出表 | 聚合方式 | 用途 |
|---|---|---|---|
| 记录 × 事件 | `recording_level` | 对该窗口内所有单元求 `mean_unit_rate_hz`、`median_unit_rate_hz`、`active_unit_fraction`、`n_units`，并合并网络与 MUA 端点 | QC、作图、追溯异常记录 |
| 实验单元 | `experimental_unit_level` | 对同一 `experimental_unit_id` 的各条记录求均值 | 切片层描述 |
| 推断单元 | `inference_unit_level` | 若升级到 subject，再对同一 `subject_id` 的各实验单元求均值 | 唯一进入检验的层 |

只有 `inference_unit_level` 被 melt 成长表，再由 `group_descriptive` 给出 `n_inference_units`、均值、标准差、中位数和四分位数。配对对比在同一 `group` 内、跨两个 `analysis_label` 之间做 Wilcoxon 符号秩检验，配对键是 `inference_unit_id`。

这里有两个必须看懂的细节。第一，`active_unit_fraction` 的定义是 `mean(n_spikes > 0)`，它只有在单元 × 事件网格完整时才有意义——这一点在 24.2 会展开，因为它是本轮修复的重点。第二，每一级都是无权重均值：一张有 300 个单元的切片和一张只有 30 个单元的切片，在实验单元层的权重完全相同。这是有意的，因为单元数本身受排序产率影响，用它加权等于让产率高的切片支配结论；代价是各推断单元的测量精度不一致而模型不知道。如果某只动物只有一张勉强达标的切片，正确的做法是在 QC 阶段把它排除，而不是指望统计加权替你处理。

配对检验的功效边界被显式写进了输出。Wilcoxon 会丢弃差值为零的配对，因此分辨率由非零配对数 k 决定，双侧 p 的下界是 `2 / 2^k`：k = 4 时最小可能 p 为 0.125，k = 5 时为 0.0625，k = 6 时才第一次降到 0.03125。这正是 `minimum_n_for_test: 6` 的由来。每一行对比都带 `n_nonzero_differences`、`min_achievable_two_sided_p` 和 `underpowered_by_design`（当下界超过 0.05 时为真），并用 `inferential_test_run` 标明这一行到底跑没跑检验。没跑检验的行 `wilcoxon_p` 是 NaN，也不会进入 BH 的族。

对比本身来自一份预先写好的 `analysis_plan.yaml`，其中的 `reference` / `comparison` 必须是 `label_column` 里真实出现过的值。写错标签不会静默消失：`contrast_diagnostics` 会给出 `label_not_in_data` 并附上实际可用标签列表；标签存在但没有任何推断单元同时具备两个标签时，状态是 `no_paired_experimental_units`。这两种状态在语义上完全不同——前者是拼写或词表错误，后者是设计缺陷（例如给药组和基线组不是同一批切片）——所以它们没有被合并成一个"无结果"。

```bash
PYTHONPATH=SKILL_DIR/scripts/pipeline/src \
python -m maxone_mea.cli group-summary \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --features DERIVATIVES/recordings/REC1/spikes/kilosort4/features/unit_condition_features.parquet \
  --features DERIVATIVES/recordings/REC2/spikes/kilosort4/features/unit_condition_features.parquet \
  --analysis-plan PROJECT/analysis_plan.yaml \
  --output-dir DERIVATIVES/group
```

`group-summary` 不在 `run_pipeline.py` 的 stage 列表里，只能这样直接调用；`--features` 对每条记录重复一次。

## 23.3 自动升级到 subject 的条件

`inference_unit: auto` 的判定规则只有一行代码的信息量，但后果很大：如果 `recordings.csv` 中**任何一只**动物贡献了超过一个 `experimental_unit_id`，整个数据集的推断层级就升级到 `subject_id`；否则保持在 `experimental_unit_id`。

| 设置 | 行为 | 适用情形 |
|---|---|---|
| `auto`（默认） | 检测到一动物多切片则全体升级到 subject，否则用实验单元 | 绝大多数在体取材设计 |
| `subject_id` | 无条件按动物聚合 | 明知设计里有嵌套但当前批数据恰好每动物一片 |
| `experimental_unit_id` | 无条件按实验单元聚合 | 每个"单元"本身就是独立个体（独立供体、独立培养批） |

三点必须理解清楚。其一，这是全局开关而非逐动物开关：只要有一只动物贡献两张切片，所有单切片动物也会走 subject 分支（对它们而言这次聚合是恒等变换，不改变数值，只统一层级标签）。其二，升级发生在均值的均值上，即先在切片内平均、再跨切片平均，因此一只有三张切片的动物不会因为切片多而在组均值里占更大权重。其三，也是最危险的一点：如果 `recordings.csv` 根本没有 `subject_id` 列，`validate_analysis_contracts()` 会把 `experimental_unit_id` 复制过去并记一条 warning——此时每只动物都"只有一个实验单元"，`auto` 永远不会升级，八只动物的二十四张切片会被当成二十四个独立样本。这条 warning 出现在 `contract_issues` 里而不是终端顶部的醒目位置，所以它是这条管线上最容易被跳过、后果又最严重的一条提示。

需要实验者决定的是：什么算"同一只动物"。同一动物左右半球的两张切片是两个实验单元、一个 subject；同一动物在两个时间点取材通常也应算一个 subject。把左右半球写成两个 `subject_id` 会让 n 翻倍，而契约校验不会报错——它无法知道两个不同的字符串其实是同一只动物。

## 23.4 单元层级的 p 值什么时候有意义

禁止把单元当动物，不等于单元层的统计毫无用处。判据是问题本身的抽样单位是什么。

有意义的三类用法。第一类是把单元间的分布当作特征而不是当作样本：`_distribution_summary()` 对每个记录 × 事件计算配置列的 `mean`、`median`、`sd`、`q10`、`q90`，并对放电率额外计算 `gini`。`sua_firing_rate_hz_sd` 描述的是"这张切片内部单元有多不齐"，它是该推断单元的一个标量，异质性信息因此完整进入模型而不冒充 n。第二类是纯技术性问题，例如"本次排序产出的单元里有多少通过 curation"，分母天然是单元，结论也只关于排序。第三类是明确限定在一张切片内部的描述，例如某张切片的单元放电率分布是否双峰——结论只对该切片成立，不外推到组。

没有意义的用法只有一类，但它是文献里最常见的：用几千个单元做组间 t 检验或 Mann-Whitney，报告 p < 1e-20。这个 p 值在数学上没错，它检验的是"这两堆单元是否来自同一分布"；错的是把它当成"SNI 与 Sham 两组动物是否不同"的证据，因为动物与切片这两层随机效应完全没有进入模型。八只动物的实验，无论排序出多少单元，关于组差异的信息量上界仍由八决定。

管线在这一点上是自洽的：`cluster_downstream` 做波形/活动类别的成分比较时，同样先构造 `inference_unit_id`，Aitchison PERMANOVA 的置换也在推断单元层进行（默认 2000 次），而不是在单元层。整条管线里没有任何一个组间 p 值是在单元层算出来的。

---

# 24　可逆表型签名与疾病轴

## 24.1 这一阶段回答的科学问题

`phenotype-signatures` 是一个可选阶段，因为它需要一份研究者亲自写、亲自审的 `signature_plan.yaml`——健康组、疾病组、基线标签、各干预标签的名字都是研究特异的，不可能有默认值。它把一个笼统的"药能不能救回来"拆成三个可分别证伪的问题：

1. 哪些电生理端点在**基线**上区分健康与疾病？
2. 哪些端点在参考干预（通常是 ketamine）下**向相反方向移动并接近健康水平**，且这种移动在疾病组比在健康组更强？
3. 一个只用基线训练的多变量疾病轴，在候选化合物作用下是否朝健康方向移动，而没有大幅偏离这条轴？

> 疾病轴的定义权只属于基线。任何为了"提高 n"而把 ketamine 或候选药行放进训练集的做法，都会把 rescue 分数变成自证：模型学到的是药效方向，再用它去证明药有效。

第一问和第二问由 `screen_reversible_features()` 在单特征层面回答，第三问由 `fit_disease_signature()` 在多变量层面回答。三问的分离很重要：干预引起的变化本身不构成疾病特征。一个在健康和疾病切片里同样降低放电率的化合物，可以让第二问的"方向相反"成立，却与疾病无关。

## 24.2 特征矩阵：从记录到推断单位

`build_phenotype_matrix()` 先把所有来源横向拼成"每条记录 × 每个事件一行"的定宽表，再走与第 23 章相同的三级阶梯聚合到推断单元。可拼入的块与前缀是固定的：

| 来源 | 前缀 | 内容 |
|---|---|---|
| SUA 单元特征 | `sua_` | 配置列的 mean/median/sd/q10/q90、放电率 gini、`sua_n_units`、`sua_active_unit_fraction` |
| 共享波形类别 | `sua_class_` | 各类比例、类内放电率中位数、类内活跃比例、`sua_class_assignment_coverage` |
| 基线活动类别 | `sua_baseline_activity_class_` | 同上，`phase_scope = declared_baseline_only` |
| 药效反应模式 | `sua_pharmacodynamic_pattern_` | 同上，但 `phase_scope = post_treatment_response` |
| 网络端点 | `network_` | 记录级数值列的中位数 |
| 厂商 MUA | `mua_` | 通道放电率分布、`mua_active_channel_fraction` |
| 合格 LFP | `lfp_` | 各频段绝对/相对功率分布 |
| 自定义端点表 | `endpoint_<文件名>_` | 诱发反应、传播速度等 |

`phenotype_feature_catalog` 给每一列标注 `role` 与 `recommended_for_model`。计数列（`sua_n_units`）标为 `yield_qc`，时长列标为 `duration_qc`，分配覆盖率标为 `assignment_coverage_qc`，含 `n_`、`duration`、`threshold`、`estimable` 的端点列标为 `technical_qc`，这些默认都不是模型输入。活跃比例类特征标为 `biological_endpoint_with_yield_sensitivity`——它们是生物学端点，但同时随排序产率漂移，这个标签是提醒而不是排除。

**网格完整性**是这一版的关键修复。`require_complete_event_grid()` 现在被 `group.py` 与 signatures 的两个聚合器（`_aggregate_unit_features` 与 `_aggregate_mua`）共用：对每条记录，行数必须精确等于"实体数 × 事件数"，否则直接抛错并在消息里点明"zero-firing rows must be explicit"。原因是这样一类习惯：导出时顺手过滤掉本窗口没有发放的单元或通道。这会让 `sua_firing_rate_hz_mean` 变成"在活跃单元上的条件均值"，让 `sua_active_unit_fraction` 恒等于 1。更糟的是偏倚方向随组别系统性不同：活动本来就低的疾病组被删掉的零行更多，条件均值反而被抬得更高，可以把真实的下降翻转成上升。本管线自己的导出是合规的——`unit_condition_features()` 对每个单元 × 每个事件都写一行，厂商 MUA 用 `MultiIndex.from_product` 强制补零——这道闸门主要拦的是外部表、手工筛过的表和"只导出活跃单元"的第三方产物。事件为 `None` 时退化为用表内实际出现的 `event_id` 数自洽检查，仍能拒绝参差不齐的网格。

**残差 LFP 守卫**是第二道显式拒绝。`_aggregate_lfp()` 检查 `output_class` 列，只要出现任何不等于 `standard_lfp` 的值就报错。300 Hz 硬件高通记录的低频成分在采集时就已被衰减和相移，数字滤波无法还原；这类输出只能作为清楚标注的残差审计存在，一旦混进表型特征，delta/theta 这些列名就会给出它们并不具备的物理含义。注意 LFP 块没有网格完整性检查，只有重复行检查——LFP 通道的缺失通常来自 QC 掩蔽而非"只导出活跃"。

最后，`phenotype_diagnostics` 逐特征给出缺失率与状态（`all_missing` / `high_missingness` / `ok`，阈值 `feature_missing_fraction_max: 0.20`），并附一行 `scope = replication` 记录解析出的推断层级。

## 24.3 疾病相关与疾病特异性反转

`screen_reversible_features()` 对每个（特征 × 干预）组合输出一行。核心量的定义必须逐字看清：

```text
disease_effect                 = mean(疾病基线[配对子集]) - mean(健康基线)
drug_effect_in_disease         = mean(给药后 - 给药前)        # 疾病组配对
drug_effect_in_healthy         = mean(给药后 - 给药前)        # 健康组配对
interaction_effect             = mean(疾病组变化) - mean(健康组变化)
reversal_fraction              = 1 - |mean(疾病给药后) - mean(健康基线)| / |disease_effect|
healthy_effect_fraction        = |drug_effect_in_healthy| / (|drug_effect_in_disease| + eps)
```

`selected_reversible_feature` 是六个条件的合取，缺一不可：

| 门 | 判据 | 默认阈值 |
|---|---|---|
| 样本量 | 健康基线、疾病基线、疾病配对各自的推断单元数 | `minimum_inference_units_per_group: 4` |
| 疾病相关 | `disease_effect_welch_p_bh` | `≤ fdr_alpha = 0.10` |
| 方向 | `disease_effect × drug_effect_in_disease < 0` | 符号积为负 |
| 幅度 | `reversal_fraction` | `≥ 0.50` |
| 方向稳定性 | `bootstrap_reversal_probability` | `≥ 0.80` |
| 疾病特异性 | 交互 BH p `≤ 0.10` 且 `healthy_effect_fraction ≤ 0.50` | `require_disease_specificity: true` |

`reversal_fraction` 同时惩罚不足与过冲，因为分子是给药后与健康基线之间的**绝对**距离：完全回到健康水平得 1，纹丝不动得 0，冲过头越远数值越小，可以为负。`bootstrap_reversal_probability` 是 500 次自助中"符号积为负"的比例，它衡量的是方向能否在重抽样下站住，与幅度是两件事。TOST 等效（24.3 之后详述）默认只报告不设门。

**配对集合一致性**是本轮另一处修复，值得单独理解，因为旧写法会产生一个诊断性很强的怪象：点估计落在自己的置信区间之外。旧实现的 `reversal_fraction` 分母用的是**全部**疾病基线样本算出的效应，而 bootstrap 每次只重抽**配对**子集。当有疾病动物只有基线、没有给药后记录时，两个集合不同，两条曲线各自居中于不同的值，点估计自然可能落到 CI 外面。现在分母改用与 bootstrap 完全相同的配对子集，全基线口径迁到新列 `disease_effect_all_baseline` 保留以供对照；`reversal_fraction_clipped` 与 `bootstrap_reversal_fraction_ci_low_clipped` / `_high_clipped` 按同一规则裁剪到 [-1, 1]，使点估计与区间可以直接并排画。分母近零时不再输出巨大的假比值，而是 `reversal_fraction = NaN` 并置 `reversal_fraction_denominator_near_zero = True`——疾病效应本身接近零时，"逆转了百分之多少"这个问题无定义。

## 24.4 只用基线拟合疾病轴

`fit_disease_signature()` 的第一件事是把训练集切到只剩 `analysis_label == baseline_label` 且 `group ∈ {healthy_group, disease_group}` 的行，并检查这些行的 `inference_unit_id` 不重复。ketamine 行、washout 行、候选药行、以及健康组的给药行，全部不在训练集内；它们要到模型冻结之后才被投影。

第二道防线在特征侧，是 role 与 phase_scope 的双重 default-deny。`_resolve_model_features()` 拒绝 `role == post_treatment_response_descriptor` 的列，也拒绝 `phase_scope == post_treatment_response` 的列——后者额外覆盖了由给药后标签派生出的计数列和分配覆盖率列，它们的 role 不是"descriptor"却同样带着给药后信息。目录里查不到的列一律拒绝，理由是没有声明来源就无法核查泄漏。用户在 `model_features` 里显式点名一个被禁的列时，命令不是跳过而是抛错并说明 role 与 phase_scope，因为显式点名意味着这是有意为之，静默忽略会让人以为它已被使用。

为什么不把 ketamine 行也放进训练集？如果放进去，模型会同时学习"疾病 vs 健康"和"给药 vs 未给药"两个方向，两者在这份数据里高度纠缠。之后再用它给 ketamine 行打分，得到的低疾病概率有一部分只是模型认出了自己见过的那一类样本，rescue 分数于是变成自证。这也是 `signature_plan.example.yaml` 里把 ketamine 标为 `reference_signature: true` 而非某种"训练标签"的原因：参考干预用于定义单特征可逆面板与提供阳性对照读数，从不参与疾病轴拟合。

## 24.5 嵌套 CV、按 subject 分组与置换检验

疾病轴是弹性网逻辑回归，外层 `StratifiedGroupKFold`（默认 5 折，`groups = subject_id`），每个外层训练折内再用 `StratifiedGroupKFold`（默认 4 折）在 `c_values × l1_ratios` 网格上按 AUC 选参。三个泄漏面同时被堵：

- **调参泄漏**：内层只看得到外层训练集，测试折在选参时不存在。
- **预处理泄漏**：中位数插补与 RobustScaler 封装在 fold 内的 `Pipeline` 里，中位数与尺度只由训练折估计。
- **个体泄漏**：分组键是 `subject_id`，同一动物的不同切片永远不会一半在训练、一半在测试。

折数会按数据自动收缩：`min(配置折数, 每类的最少 subject 数)`。外层不足 2 折直接报错；内层不足 2 折时静默退回网格中点（`C = 1.0`、`l1_ratio = 0.1`）。这一退化目前没有写进任何输出列，所以当每组只有三四只动物时，最好把"内层调参可能未真正发生"当作默认假设。

**置换检验重放嵌套调参**是本轮第三处修复，也是最容易被忽视的一处。旧实现用真实标签选出的固定超参去跑零分布，而观测统计量享受了逐折自适应调参带来的乐观增益；两者的"调参自由度"不对等，方向上使零分布偏低、p 值偏小，属于反保守。现在每次置换都在每个外层折内对置换后的标签重跑内层调参，模型 artifact 与 `signature_model_performance` 都带 `permutation_null_replays_nested_tuning = True` 供审稿人核查。置换本身在 subject 层进行：`_permute_labels_by_subject()` 先确认每只动物只带一个标签（否则报错），再在动物之间打乱标签，绝不在动物内部打乱——真实标签在动物内恒定，行级洗牌会造出设计根本产生不了的标签模式。

p 值是 `(1 + #{null ≥ obs}) / (1 + N)`。默认 `permutation_repeats: 100`，因此最小可达 p 是 1/101 ≈ 0.0099；报告里写 "p < 0.01" 是这个设置能给出的全部信息，写 "p < 0.001" 需要把重复数提到至少 1000。代价是实打实的：

| 环节 | 弹性网拟合次数（默认设置） |
|---|---|
| 观测统计量（外 5 折 × 内 4 折 × 12 组超参 + 每折终模型） | 约 245 |
| 最终全数据模型的调参与拟合 | 约 49 |
| 100 次置换零分布 | 约 24 500 |

AUC 的置信区间用按 subject 的整群自助（默认 1000 次，类内重抽 subject，保持类别平衡），因为逐行重抽会把同一动物的姊妹切片当成独立观测、给出过窄的区间。系数稳定性由 `outer_fold_nonzero_fraction ≥ 0.60` 与 `outer_fold_sign_agreement_with_final ≥ 0.80` 两条共同判定，写在 `stable_nonzero_feature` 列。注意 AUC 是把各折的 out-of-fold 概率汇总后一次算出的，不是各折 AUC 的平均，这隐含假设各折模型的概率标度可比。

## 24.6 rescue 分数、off-axis 与冻结模型

模型冻结之后，`_score_with_artifact()` 把**所有**行（包括各干预标签、健康组给药行）投影进同一个空间，输出四列：`disease_axis_logit`、`disease_probability`、`disease_axis_projection`（相对健康质心、沿系数方向的有符号投影）、`off_axis_distance`（去掉沿轴分量后残差的均方根）。rescue 分数是

```text
phenotypic_rescue_score = (disease_baseline_probability_median - S)
                          / (disease_baseline_probability_median
                             - healthy_baseline_probability_median)
```

约等于 0 表示没有移动，约等于 1 表示移动到了健康基线的水平。`compound_screen_scores` 再给出一个探索性排序：`clip(中位 rescue, -1, 1) - 0.25 × off_axis_excess`，其中 `off_axis_excess` 是疾病组给药后的中位离轴距离超出健康基线 95 分位数的相对量。

三条必须写进结果说明的限制。第一，**锚点是 in-sample 的**：两个概率中位数来自最终模型对训练数据自身的预测，过拟合会把健康与疾病两端推得更开，从而系统性压低 rescue 的绝对值；换句话说这个刻度是相对的，不能解释成"恢复了百分之多少的疗效"。第二，`score_external_signature()` 应用冻结模型时**不重算锚点**，外部队列拿到的分数仍在发现队列的刻度上，所以外部验证应当同时计算该队列自身的健康/疾病基线概率中位数并对照。第三，off-axis 惩罚是几何代理而非生理异常检测：它能发现"移到了一个既不像疾病也不像健康的地方"，但不会识别放电崩塌、极端高同步或癫痫样爆发本身。因此每一行都硬编码写着 `toxicity_or_viability_assessed = False` 与 `screening_status = "efficacy_profile_only_requires_orthogonal_safety_assay"`，模型 artifact 里则是 `external_validation_required = True`。这些不是礼貌用语，是这条管线能力边界的机器可读声明。

---

# 25　多重比较、等效检验与报告边界

## 25.1 FDR 的族是怎么定义的

"做了 BH 校正"这句话本身没有信息量，有信息量的是**族里有多少个检验**。这条管线里 BH 的族不止一个，各自的分母不同，混淆它们会让读者高估或低估校正的严格程度。

| 输出列 | 族的范围 | 分母 m 随什么增长 |
|---|---|---|
| `paired_contrasts.wilcoxon_p_bh` | 一次运行中**所有实际执行过**的对比行（对比 × 组 × 指标） | 增加对比、组或指标 |
| `feature_reversal_statistics.disease_effect_welch_p_bh` | 按 `feature` 去重后的特征集合 | 只随特征数增长 |
| `drug_effect_in_disease_wilcoxon_p_bh` | 同一 `intervention_label` 内的全部特征 | 每种干预各自成族 |
| `model_by_intervention_interaction_welch_p_bh` | 同一 `intervention_label` 内的全部特征 | 每种干预各自成族 |

由此可以推出几条实用后果。疾病效应的族按特征去重，所以同一个特征在不同干预行里的 `disease_effect_welch_p_bh` 完全相同——它本来就是同一个检验，不该被干预数量重复惩罚。药效与交互则是每种干预自成一族，因此多加一个候选化合物不会让 ketamine 那一族更难通过，但会新增一族它自己的检验。而多加特征会同时放大所有族。这意味着"把能算的端点全算上"不是免费的：一份 200 列的表型矩阵会让每一族的 m 变成 200。

两个技术细节值得记住。`_bh_adjust()` 先 dropna 再排序，所以未执行的检验（`inferential_test_run = False`、p 为 NaN）不进入族，不会人为稀释 FDR；这是合理的，因为它们从未产生过假阳性的机会。另外 `paired_contrasts` 的 `multiplicity_method` 列会把族的定义写进表里（"Benjamini-Hochberg across executed contrasts"），审稿人不必去读代码。

默认 `fdr_alpha: 0.10` 而不是 0.05。这是发现阶段的常规选择——目标是产出待验证的候选而非终局结论——但它必须在正文里写明，并且和"内部交叉验证不是外部验证"的声明放在一起。

## 25.2 等效检验回答的是另一个问题

`disease_effect_welch_p > 0.05` 不能推出"疾病组与健康组相同"，这是把"没有证据"当成"证据表明没有"。要主张相同，必须做等效检验。管线用的是双单侧检验（TOST）：

```text
margin = equivalence_margin_sd × pooled_sd(疾病基线, 健康基线)      # 默认 0.50 × SD
比较对象 = 疾病组给药后的值 vs 健康组基线的值                        # 独立两样本，非配对
tost_p = max(下侧单侧 p, 上侧单侧 p)，采用 Welch–Satterthwaite 自由度
equivalent_to_healthy_within_margin = (tost_p < 0.05)
```

它回答的是"给药后的疾病切片，是否已经落进以健康基线为中心、半宽 0.5 个合并标准差的区间内"。这与 `reversal_fraction ≥ 0.5` 不是同一件事：后者衡量移动了多少，前者衡量终点是否够近。一个从极端偏离出发、移动了 80% 的特征可能仍未等效；一个本来就偏离很小的特征可能不动也等效。

四点必须注意。等效边界 `margin` 由合并标准差定义，噪声大的特征自动获得宽松边界，等效更容易成立——这是相对边界的固有代价，如果某个端点有公认的生物学最小重要差值，应当直接用它替换而不是沿用 0.5 SD。TOST 的判定阈值是硬编码的 0.05，既不跟随 `fdr_alpha`，也**不做多重比较校正**。默认 `require_equivalence: false`，所以等效只报告、不参与 `selected_reversible_feature`；把它设为 `true` 会显著收紧筛选，在小样本下几乎必然导致全空。最后，当两组方差都为零时代码退回到"差值绝对值是否小于边界"的直接判断，这在恒定特征上会给出形式上的"等效"，但这类特征通常已被疾病效应门挡在外面。

## 25.3 小样本下的诚实退化

3–6 只动物每组是这条管线的现实工作点，也是它最容易被误读的工作点。下表给出几条硬边界：

| 环节 | 硬性要求 | 每组 n = 4 时的结果 |
|---|---|---|
| 单特征筛选 | `minimum_inference_units_per_group: 4` | 勉强通过 `minimum_n_met` |
| 疾病轴训练 | `minimum_training_units_per_group: 6` | 抛错，模型不拟合 |
| 外层 CV | 每类至少 2 个 subject 分组 | 折数收缩到 4 |
| 配对 Wilcoxon | 双侧 p 下界 `2 / 2^k` | k = 4 时最小 p = 0.125 |
| 交互 Welch + BH ≤ 0.10 | 4 vs 4 的双样本 t | 在数十个特征的族里几乎不可能通过 |

于是典型现象是：`feature_reversal_statistics` 有几百行，`selected_reversible_feature` 全是 False；或者筛选表写出来了，但命令在拟合疾病轴时以 `signature_model_status.json`（`status: not_fitted`，附原因）终止。**这是诚实退化，不是"不存在可逆表型"的证据。** 正确的读法是：在当前样本量下，这套预先声明的门槛无法把任何特征与噪声区分开。正确的写法是报告效应量、方向、`reversal_fraction` 的点估计与自助区间、以及 `underpowered_by_design` 标志，并明确声明未通过预设门槛；错误的写法是事后把 `fdr_alpha` 调到 0.2、把 `minimum_bootstrap_reversal_probability` 调到 0.6，直到有东西被选中。

有一个失效场景值得单独警告，因为它会让筛选结果**必然**全空而看起来像生物学结论：没有跑健康组 + 干预。此时 `paired_healthy` 为空，`drug_effect_in_healthy` 是 NaN，`healthy_effect_fraction_of_disease_effect` 是 NaN，交互效应与交互 p 也是 NaN；由于 NaN 的比较一律为 False，`disease_specific_intervention_effect` 恒为 False，而 `require_disease_specificity` 默认为 true，`selected_reversible_feature` 就永远不可能为 True。这正是 MEA_SNI 模型文档第 4.1 节把 `Sham + ketamine` 列为必需组的原因：没有它，"疾病特异性"这个概念在数据里根本无法定义。要么补做这一组，要么显式把 `require_disease_specificity` 设为 false 并在正文里承认结论只到"药物相关"而非"疾病特异"。

样本量小还有一个反直觉的后果：AUC 会很高。四对四的完全分离在随机数据里也时有发生，所以 `roc_auc = 1.0` 配上宽得几乎无信息的自助区间是常态。判断依据应当是置换 p 与区间下界，而不是 AUC 点估计。

## 25.4 什么可以说，什么不能说

| 结果 | 可以说 | 不能说 |
|---|---|---|
| `disease_effect_welch_p_bh ≤ 0.10` | 该端点在基线上与疾病状态相关（FDR 10%，发现阶段） | 该端点由疾病导致，或可作为诊断标志 |
| `selected_reversible_feature = True` | 在本队列中满足预设的方向、幅度、稳定性与特异性门槛 | 已验证的可逆生物标志；换一批动物同样成立 |
| `roc_auc` 及其自助区间 | 按动物分组的内部嵌套交叉验证表现 | 诊断准确率；外部泛化能力 |
| `permutation_p ≈ 0.0099` | 在 100 次置换下达到了可达的最小 p | p < 0.001；效应量大 |
| `phenotypic_rescue_score` | 相对本队列训练内锚点的探索性逆转刻度 | 恢复了百分之多少的疗效；临床效力比例 |
| `exploratory_rescue_minus_off_axis_score` 排名靠前 | 疗效侧的候选优先级 | 命中化合物；安全或无毒 |

已知且必须在局限性段落中列出的缺口，全部来自 MEA_SNI 模型文档提出而管线尚未落地的要求：

- **subject 之上没有批次层级。** `recordings_metadata_template.csv` 里有 `operator`、`chip_id` 等列可以填写，但没有任何分析阶段按实验日期、操作者、芯片、培养基批号或药物配制批次做分层、校正或划分；模型文档第 15.2、15.3 节要求的 leave-one-batch-out 与"检查模型是否在识别批次而非疾病"目前无法由本管线自动完成。如果疾病组与健康组的记录日期不平衡，AUC 有多少来自批次是未知量。
- **概率校准未评估。** `signature_model_performance` 报告 `roc_auc`（含按 subject 整群自助区间）、`accuracy`、`balanced_accuracy`、`brier_score` 与置换 p；模型文档第 16.1 节还要求 PR-AUC、敏感度/特异度、校准曲线和动物级混淆矩阵。Brier 分数已有，但没有可靠性曲线或任何重新校准步骤，而 rescue 分数直接建立在概率标度上——概率是否校准良好会直接影响 rescue 的解释。动物级混淆矩阵可以从 `signature_cv_predictions` 手工构造。
- **置换分辨率受重复数限制。** 默认 100 次给出 p ≥ 0.0099 的地板。
- **rescue 分数不含 ketamine 方向一致性项。** 模型文档第 11.3 节定义的 `cos(v_drug, v_ket)` 未在代码中实现；参考干预只通过 `reference_signature` 标记与单特征可逆面板参与，`compound_screen_scores` 里的排序只由 rescue 与离轴惩罚两项构成。若要做方向一致性分析，需要另行在冻结模型的变换空间里计算。
- **异常状态惩罚是几何代理。** 模型文档第 11.4 节列出的放电崩塌、活跃电极骤降、broadband power collapse、极端高同步、癫痫样爆发等判据均未实现为显式检测。

最后一条报告纪律最简单也最重要：任何写进结果的 n，都应当同时写出它的层级。管线已经把这件事做成了机器可读的——`inference_unit_type`、`n_inference_units`、`n_paired_inference_units`、`inference_unit_level` 表本身——正文只需要如实转述。写"n = 8 animals（24 slices，1842 units）"永远比写"n = 24"更容易通过审稿，也更接近这份数据真正支持的结论。
