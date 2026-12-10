# AxonFlow

**版本 2.0.6** · [变更日志](CHANGELOG.md) · [28 章中文学习手册源码](docs/parts/front.md)

以 **MaxWell MaxOne / MaxTwo 高密度微电极阵列（HD-MEA）** 离体脑片药理学与诱发响应实验为核心支持，同时通过 SpikeInterface 显式 `input.reader`（如 `nwb_recording`、`mcsraw`、`biocam`、`openephys`）兼容多平台胞外记录的**独立科研分析工具包**（CLI 同时支持 `axonflow` 与 `mea` 两个等价命令，Python 同时支持 `import axonflow` 与 `import maxone_mea`）。

无需手写几十份 YAML 配置，也无需记忆底层 23 个阶段参数：用 **1 张 Excel 实验登记表 + 9 条直观的 `mea` 命令**，即可完成从原始 `.raw.h5` 质控、漂移诊断、Kilosort4 全记录分选、强制人工波形审核，到标准药理/刺激挑战统计与英文论文 Methods 草稿生成的完整可溯源分析。

---

## 一、环境安装与一键体检

```bash
conda env create -f environment.yml
conda activate mea-analysis
python -m pip install --no-deps -e .

# 开跑前一键检查 Python、PyTorch CUDA GPU、Kilosort4 与磁盘剩余容量
mea doctor --dir ./my_study
```

---

## 二、湿实验同学 5 步快速上手

### 第 1 步：自动扫描 H5 并生成 Excel 实验登记表
```bash
mea init --h5-dir /path/to/raw_h5 --out ./my_study --template washin-washout
```
`--template` 可选：`washin-washout`（默认三段药理）、`dose-response`（浓度梯度）、`blocker-challenge`（抑制剂 + 电/光/高钾挑战）、`cohort-compare`（多组队列对比）。

打开生成的 `./my_study/experiment_sheet.xlsx`：
- **`Recordings` 表**：硬件采样率、真实总秒数、HPF 与预计缓存大小已自动填好；只需核对填写 `subject_id`（动物编号，同鼠多张切片填同一动物号）、`group`（如 `Sham` / `SNI`）和 `treatment_arm`（如 `Vehicle` / `Drug`）。
- **`Phases` 表**：填写各阶段 `role`、`condition` 与起止时间（推荐直接写秒数 `1200`、分钟 `20m` 或小时 `1.5h`，避免在未设为文本格式的 Excel 单元格中输入 `20:00` 被自动转为 20 小时；**最后一段终止时间直接填 `END` 即可自动精确对齐每条 H5 的真实结尾**）。
- **`Pulses` 表（仅电刺激/光遗传实验需填）**：支持填单脉冲秒数、规律脉冲串（起止时间 + `frequency_hz` + `n_pulses`），或留空由程序自动从 H5 内置事件表读取。

### 第 2 步：运行几分钟预检并查看中文质控/漂移报告
```bash
mea precheck ./my_study
```
自动完成采样初筛 QC、全时程两阶段闭环坏通道降级、长时程 MUA/幅值漂移诊断、电极级 MUA 与合规 LFP（仅硬件 HPF $\le 5\text{ Hz}$ 记录产出），并生成单文件离线 **`derivatives/qc_report.html`**。在启动数小时 GPU 分选前先打开该网页确认：
1. 好通道数量与局部高频饱和通道是否已自动降级剔除；
2. 右侧微图是否存在 **Z 轴贴壁松弛告警（`Z_AXIS_COUPLING_DECAY`）**；
3. 非饱和跨通道大事件属于真实生物 Network Burst 还是灌流伪迹。

### 第 3 步：全记录一次 Spike Sorting 与人工波形审核
```bash
mea upstream ./my_study
```
整段记录一次分选以保持跨条件神经元身份连续。运行结束后在浏览器打开终端提示的 `spike_waveform_review.html`（默认全部保留，**点击异常波形卡片标记剔除**），点击下载审核 CSV 后签字锁定标准中间数据包：
```bash
mea resume ./my_study --review-csv ~/Downloads/manual_waveform_review.csv
```

### 第 4 步：秒级运行 4 大标准下游模板
标准数据包（`bundle_lock.json`）锁定后，下游分析完全在 CPU 上秒级运行，可反复切换无需重跑分选：
```bash
# 1. 经典给药-洗脱（默认 `--no-detrend` 保留真实持久药效并执行末端高钾存活核验；若存在漂移可显式加 `--detrend`）
mea analyze ./my_study --recipe washin-washout

# 2. 累积多浓度量效曲线
mea analyze ./my_study --recipe dose-response

# 3. 抑制剂预处理 + 电/光脉冲诱发阻断 或 高钾去极化挑战（自动识别子模式）
mea analyze ./my_study --recipe blocker-challenge

# 4. 双组/多组队列基线对比 + 同时程溶剂对照组双差分（Vehicle DiD）
mea analyze ./my_study --recipe cohort-compare --vehicle-arm Vehicle
```

### 第 5 步：生成结题报告、英文 Methods 草稿与安全释放大缓存
```bash
mea status ./my_study              # 随时查看队列各记录进度与红黄灯
mea report ./my_study              # 生成 summary_report.html 与填入实测参数的 methods_draft.md
mea clean ./my_study               # 先预览可回收的 prepared_ap/recording.dat 大小
mea clean ./my_study --apply       # 验证 bundle_lock.json 存在后安全释放数百 GB 缓存
```

---

## 三、核心科学保障（内置不可绕过的防错机制）

1. **两阶段闭环通道 QC**：全时程扫描自动将局部间歇饱和 $>0.5\%$ 或持续噪声漂移的个别坏电极回退剔除，避免单个不稳定电极抹掉全脑片公共干净时间；掩膜边界施加 `3 ms` 余弦过渡窗消除滤波振铃。
2. **长时程 MUA 下滑机制拆解**：联合追踪背景底噪 `MAD(t)`、`-4σ/-5σ/-6σ` 离线 MUA 与峰值幅度/半峰宽，明确区分 **Z 轴贴壁松弛（假性跌破固定阈值）** 与 **真实生理 Rundown / 药理抑制**。
3. **电/光脉冲与高钾去极化保护**：已知脉冲豁免 `[-1, +5] ms` 饱和外扩，在零相位带通滤波前对 `[-0.2, +1.5] ms` 做平滑桥接插值，完整保住 `2–50 ms` 突触诱发响应；高钾挑战期自动按基线锚定评估单元在线率与幅值稳定性，防止去极化阻滞真神经元被误剔除。
4. **分频段参考与 LFP 硬门控**：AP 频段采用全局中位数参考（CMR）；LFP 严格限制在连续流且硬件高通 $\le 5\text{ Hz}$ 的记录上运行，并支持片外安静液体电极参考（`off_tissue`）与局部环状参考（`local_annulus`），防止全局参考抵消全脑片同步慢波。
5. **严禁伪重复与基线污染**：所有下游检验强制聚合至独立动物（`subject_id`）或独立切片层级，严禁拿神经元/电极数充当生物学样本量 $N$；$N < 6$ 时仅输出效应量并标记 `descriptive_underpowered`。
