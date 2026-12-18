# AxonFlow

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gregliu9627/AxonFlow/blob/main/notebooks/AxonFlow_Colab_Stress_Test.ipynb)

**Version 2.0.9** · [Changelog](https://github.com/Gregliu9627/AxonFlow/blob/main/CHANGELOG.md) · [Output Files & Custom Downstream Guide](https://github.com/Gregliu9627/AxonFlow/blob/main/docs/OUTPUT_DATA_GUIDE.md) · [28-Chapter Learning Manual Source](https://github.com/Gregliu9627/AxonFlow/blob/main/docs/parts/front.md)

**AxonFlow** is a standalone, reproducible scientific toolkit for extracellular **MaxWell MaxOne / MaxTwo high-density microelectrode array (HD-MEA)** ex vivo slice pharmacology and evoked-response experiments, with explicit SpikeInterface `input.reader` extensibility (`nwb_recording`, `mcsraw`, `biocam`, `openephys`, etc.) across multi-platform extracellular recordings.

- **PyPI package**: `axonflow-mea`
- **CLI aliases**: `axonflow-mea`, `axonflow`, and `mea` (equivalent entry points)
- **Python imports**: `import axonflow_mea`, `import axonflow`, and `import maxone_mea` (identical single-instance module namespace)

No manual authoring of dozens of YAML configs or memorizing 23 low-level pipeline stages: with **1 Excel protocol sheet + 9 intuitive `mea` commands**, you can run end-to-end, hash-verified analysis from raw `.raw.h5` channel QC, drift auditing, full-recording Kilosort4 spike sorting, and mandatory human waveform curation to standard pharmacology/challenge statistics and an auto-populated Methods draft.

---

## 1. Installation & Environment Health Check

### Option 1: Install a specific release or the latest PyPI package
For the GitHub v2.0.9 release, install the tagged source with `pip install "axonflow-mea @ https://github.com/Gregliu9627/AxonFlow/archive/refs/tags/v2.0.9.zip"`. Add `[sorting]` after the package name for GPU or CPU sorting. The commands below install the version currently available on PyPI.

```bash
pip install axonflow-mea

# Optional: also install Kilosort4 / MountainSort5 sorters
# (for GPU sorting, install the matching CUDA build of PyTorch first)
pip install "axonflow-mea[sorting]"
```

### Option 2: Reproduce the full GPU sorting environment via Conda (recommended for source development)
```bash
conda env create -f environment.yml
conda activate mea-analysis
python -m pip install --no-deps -e .

# One-command preflight check of Python, PyTorch CUDA GPU, Kilosort4, and free disk space
mea doctor --dir ./my_study
```

### Option 3: Isolated Stress Test & Public Real-Data Benchmark in Google Colab
Run a clean-room end-to-end stress test of **AxonFlow + AxonFlow-Agent** (GPU Kilosort4 / CPU MountainSort5, native MaxWell `.raw.h5` guardrails, full `pytest` suites, `review-qc`, playbooks, and validator) on automatically downloaded public real HD-MEA datasets (DANDI `001132` human hippocampal slices on MaxWell HD-MEA, GIN MaxOne/MaxTwo `.raw.h5`, DANDI `000618` SpikeForest 600 s / Kampff ground truth, or DANDI `000223` primary cortical HD-MEA):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gregliu9627/AxonFlow/blob/main/notebooks/AxonFlow_Colab_Stress_Test.ipynb) ([`notebooks/AxonFlow_Colab_Stress_Test.ipynb`](notebooks/AxonFlow_Colab_Stress_Test.ipynb))

Select `INSTALL_SOURCE = "github_main"` to test both v2.0.9 tags. The default `google_drive` mode reproduces the earlier pinned transfer bundle. Section 8 waits for a review CSV by default. The unattended benchmark records its bypass in the bundle and scorecard.

The scorecard records package versions, ADC settings and masked intervals by reason. The DANDI 001132 preset uses the MaxWell 10-bit range even though the NWB container stores unsigned 16-bit counts. Unknown ADC ranges disable digital rail detection while retaining the analog flat-top check. For custom inputs, verify the hardware limits before using saturation counts. Keep the notebook and the source archives from the same transfer bundle.

---

## 2. Five-Step Quickstart for Wet-Lab Researchers

### Step 1: Scan raw H5 files and generate the Excel experiment sheet
```bash
mea init --h5-dir /path/to/raw_h5 --out ./my_study --template washin-washout
```
For a MaxTwo file with multiple streams, select the well via `input.reader_kwargs.stream_id` and, when needed, `input.reader_kwargs.rec_name` in the YAML passed to `mea init --config`. Use a separate project per selection. Ambiguous selections report the available pairs. For 10 kHz recordings, choose an AP upper cutoff below 5 kHz in `preprocessing.freq_max_hz` after considering the acquisition passband. QC and plan previews warn about incompatible bands. Execution stops before sorting.

The MaxOne 20160704 reader supports continuous uint16 `/sig` matrices with 1,028 rows, a 20 kHz clock, explicit gain, LSB and hardware HPF, and a channel-to-electrode mapping. It reads by mapped row index, validates the last two 16-bit clock words, and aligns optional `/proc0/spikeTimes` detections to stored samples. Counter wraps require separate handling. Treat legacy digital transitions as unverified unless timing has been checked independently. A spike-only NWB table provides electrode detections and cannot substitute for raw voltages or reviewed single units.

Available `--template` presets: `washin-washout` (default 3-phase pharmacology), `dose-response` (cumulative concentration series), `blocker-challenge` (antagonist + electrical/optogenetic or High-K+ challenge), and `cohort-compare` (multi-group comparison with Vehicle DiD).

Open `./my_study/experiment_sheet.xlsx`:
- **`Recordings` sheet**: Hardware sampling rate, exact duration in seconds, hardware HPF, and estimated cache footprint are pre-populated automatically; verify `subject_id` (animal/donor ID — assign the same `subject_id` to multiple slices from the same animal), `group` (e.g., `Sham` / `SNI`), and `treatment_arm` (e.g., `Vehicle` / `Drug`).
- **`Phases` sheet**: Specify `role`, `condition`, and start/stop times for each phase (prefer seconds such as `1200`, minutes `20m`, or hours `1.5h` so Excel does not auto-convert unformatted `20:00` cells into 20 hours; **use `END` as the final stop time to snap automatically to each H5 file's exact recording end**).
- **`Pulses` sheet (electrical / optogenetic stimulation only)**: Enter explicit pulse timestamps, regular pulse trains (start/stop + `frequency_hz` + `n_pulses`), or leave blank to auto-read MaxWell H5 hardware events.

Each generated phase is a draft. Check `phase_source` and `review_note` against the experiment log. Correct compound names, units, exposure boundaries and any missing settling period. Use a unique phase name for each dose and washout within a recording. Set `Phases.confirm_status` to `confirmed` only for reviewed rows. Older workbooks without this column need a new column with that name. Run `mea precheck` again after editing. Pending phases allow exploratory QC and block freezing.

When a project contains different dose schedules, the wash-in/washout recipe keeps each dose and washout distinct. A shared summary has blank time bounds if its source intervals disagree. Use the event table for timing.

For large Maxwell files, the first clock check reads every frame in bounded blocks. Later calls can reuse a checksummed index in `$XDG_CACHE_HOME/axonflow/clock-v1` (normally `~/.cache/axonflow/clock-v1`) for the same file identity and timestamps. Set `AXONFLOW_FRAME_CACHE=0` for an independent rescan. Local staging can help on high-latency file systems. Budget for the full file copy. Set `lfp.exact_window_cache_mib` to 0 to disable the per-command processed-window cache. This limit covers cached windows only.

### Step 2: Run fast precheck and inspect the offline QC & drift report
```bash
mea precheck ./my_study
```
Automatically performs sampled initial channel QC, full-recording two-stage closed-loop bad-channel demotion, longitudinal MUA/amplitude drift diagnosis, electrode-level MUA, and hardware-gated LFP (only for recordings with hardware HPF $\le 5\text{ Hz}$), producing a self-contained offline **`derivatives/qc_report.html`**. Before launching multi-hour GPU sorting, open this report to verify:
1. Good-channel counts and whether chronically saturating/drifting electrodes were demoted cleanly;
2. Whether the inline sparkline flags **Z-axis tissue-coupling decay (`Z_AXIS_COUPLING_DECAY`)**;
3. Whether non-saturating cross-channel common-mode events correspond to biological network bursts or perfusion/mechanical artifacts.

### Step 3: Full-recording Spike Sorting and mandatory human waveform review
```bash
mea upstream ./my_study
```
This sorts each entire recording to preserve neuron identity across experimental phases. Open the offline page `spike_waveform_review.html` printed by the command. Each unit starts pending. Click a card to focus, then choose 保留 (Retain, R) or 排除 (Exclude, E). Use J/K to navigate, P to locate pending units across all recordings and U to undo. Review the waveform envelope, ISI histogram and expandable evidence. Enter your name in 审核人 and use 导出审核 CSV to save `manual_waveform_review.csv`. The browser saves a local draft and requires a decision for every candidate before export. Run the next command with the complete CSV to resume.

The new diagnostics leave tier assignment and manual decisions unchanged. Use the SNR channel filter to compare the largest peak-to-peak channel with the channel used by the estimator. Expand the card to inspect individual snippets, median, signed trough position, spatial footprint and the timing comparison. The pre-AP panel uses up to 64 matched snippets from the same centered, masked native input before digital filtering. It is unavailable after cache cleanup or when the prepared input is already filtered.

The `waveform_review` configuration controls prompts. The defaults highlight records under 300 valid seconds and absolute trough offsets above 0.25 ms. For the nearest 32 clusters within 50 µm of the display channel, the timing screen searches ±2.5 ms with a ±0.2 ms tolerance on up to 4096 events. It checks the selected peer on full eligible trains and flags at least 10 hits covering at least 20% of eligible events and at least twice the median shifted fraction when available. These are descriptive prompts. Strong synchrony can also produce overlap. Inspect the two directional fractions, matched and remaining snippet means, and missing evidence before deciding. The threshold and tier rules remain separate.

Keep each exported HTML, JSON, index and manifest together. An export with changed diagnostic evidence has a different fingerprint. Preserve older drafts and apply each CSV against the directory it came from. The companion `axonflow-agent review-qc --review-dir REVIEW_DIR` checks the files and summarizes evidence without changing manual decisions.

#### Interpreting the additional SUA evidence

The following comparisons adapt EphysFlow's review design to saved SpikeInterface analyzers. They affect only the offline review export. Neither the automatic tiers nor the downstream inclusion rules depend on them.

- **Signed shape.** The display-channel template keeps its original polarity. The baseline is the mean of the first 0.3 ms (at least two pre-trigger samples). On a 10× cubic-spline grid, asymmetry is (post-peak − pre-peak) / (post-peak + pre-peak) using positive heights above baseline on either side of the negative trough. A negative value means a higher leading peak. Edge peaks, baseline overlap and extrema supported only by interpolation leave the measurement unresolved. Small peaks can depend strongly on baseline choice. Clustering can use a polarity-corrected waveform and different baseline.
- **Stability.** Compare the mean traces, Pearson correlation and peak-to-peak ratio of the two halves of recording time. Each half needs 20 complete valid sampled snippets on the display channel. The traces retain their original timing.
- **Separation.** The shared PCA panel uses the template comparison peer, which can differ from the timing peer. With 20–80 snippets per cluster, five-neighbor agreement measures the same-label fraction in up to six PCs. Ties share votes. This describes one balanced, in-sample comparison on shared unmasked contacts. It cannot rule out other competitors.
- **Refractory evidence.** With a verified Kilosort4 duplicate window, the screen counts all forward pairs strictly inside 1, 1.5, 2 and 2.5 ms within each clean span. It excludes windows no longer than the duplicate window and adjusts exposure for dead time. It uses a one-sided Poisson bound with 90% family confidence and Bonferroni correction. The 10% target is an exploratory model assumption. Bursting and rate changes can violate the assumptions. The bound cannot establish single-neuron identity.

The refractory result is `insufficient` when even zero pairs could not reach the target, `not_supported` when enough events were observed but the bound exceeds the target, and `supported` when the bound meets it. Unknown sorter settings yield `unavailable`. The original ISI panel still measures adjacent intervals. Inspect both statistics separately.

```bash
mea resume ./my_study --review-csv ~/Downloads/manual_waveform_review.csv
```

### Step 4: Run four standard downstream recipes in seconds on CPU
Once `bundle_lock.json` is frozen, downstream statistical analyses execute in seconds on CPU and can be re-run freely without re-sorting:
```bash
# 1. Classic washin-washout (default `--no-detrend` preserves sustained drug effects and audits terminal High-K+ viability; pass `--detrend` when rundown correction is needed)
mea analyze ./my_study --recipe washin-washout

# 2. Cumulative multi-concentration dose-response curve (3PL Hill fit + monotonic trend)
mea analyze ./my_study --recipe dose-response

# 3. Blocker pretreatment + electrical/optogenetic evoked pulses OR High-K+ depolarizing challenge (submode auto-detected)
mea analyze ./my_study --recipe blocker-challenge

# 4. Two-/multi-group baseline cohort comparison + time-matched Vehicle Difference-in-Differences (DiD)
mea analyze ./my_study --recipe cohort-compare --vehicle-arm Vehicle
```

### Step 5: Generate the project summary report, Methods draft, and safely reclaim cache space
```bash
mea status ./my_study              # Check per-recording pipeline progress and traffic-light status
mea report ./my_study              # Generate summary_report.html and auto-populated methods_draft.md
mea clean ./my_study               # Preview reclaimable prepared_ap/recording.dat disk usage
mea clean ./my_study --apply       # Safely delete hundreds of GB of sorting caches after verifying bundle_lock.json
```

---

## 3. Core Scientific Safeguards (Built-In Non-Bypassable Guardrails)

1. **Two-Stage Closed-Loop Channel QC**: Full-recording scanning automatically demotes individual electrodes with chronic intermittent saturation ($>0.5\%$) or persistent noise drift so a single unstable channel never erases the shared clean exposure of the entire slice; mask boundaries apply a `3 ms` cosine taper to suppress filter ringing.
2. **Longitudinal MUA Decline Decomposition**: Jointly tracks background noise `MAD(t)`, `-4σ / -5σ / -6σ` offline MUA, and spike amplitude/half-width to distinguish **Z-axis tissue-coupling decay (threshold-crossing artifact)** from **true physiological rundown or pharmacological suppression**.
3. **Electrical/Optogenetic Pulse & High-K+ Depolarization Protection**: Known stimulus pulses are exempted from `[-1, +5] ms` saturation expansion and bridged smoothly over `[-0.2, +1.5] ms` prior to zero-phase bandpass filtering, preserving `2–50 ms` synaptic evoked responses; depolarizing High-K+ windows use baseline-anchored presence and amplitude stability metrics so real neurons entering depolarization block are never falsely discarded.
4. **Band-Specific Referencing & Hard LFP Gate**: AP band uses global common median referencing (CMR); standard LFP is strictly gated to continuous recordings with hardware HPF $\le 5\text{ Hz}$ and supports quiet off-tissue fluid referencing (`off_tissue`) and local annulus referencing (`local_annulus`) to avoid cancelling whole-slice slow oscillations.
5. **Anti-Pseudoreplication & Baseline Integrity**: All downstream inferential tests aggregate strictly to independent animals (`subject_id`) or independent slices (`experimental_unit_id`) — never treating neurons or electrodes as independent biological replicates $N$. Underpowered cells ($N < 6$) report descriptive effect sizes tagged `descriptive_underpowered` without emitting misleading p-values.

---

## 4. Output Files & Custom Downstream Analysis

Once `mea resume` locks `derivatives/bundle_lock.json`, every curated spike train, waveform morphology table, artifact mask, and statistical summary remains permanently available on disk (even after `mea clean --apply` deletes multi-hundred-GB `prepared_ap/recording.dat` sorting caches):

- **Zero-code (Excel / GraphPad Prism)**: Every table under `derivatives/recipes/<recipe>/` is written in **both `.csv` and `.parquet`** (e.g., `unit_phase_features.csv`, `subject_phase_summary.csv`, `paired_contrast_statistics.csv`, `evoked_psth.csv`, `challenge_timecourse.csv`) alongside vector SVG/PNG plots.
- **Direct columnar access (Python / R / MATLAB)**: Per-recording fine-grained tables live under `derivatives/recordings/<recording_id>/` — including `sorted_unit_spikes.parquet` (`time_s`, `time_is_good`), `unit_condition_features.parquet`, `unit_quality_metrics_manual_curated.parquet`, `unit_waveform_features.parquet`, `channel_qc_effective.parquet`, `bad_intervals.parquet`, `stim_pulses.parquet`, `sttc_edges.parquet`, and (when hardware HPF $\le 5\text{ Hz}$) `lfp_channel_band_power.parquet`.
- **Guardrailed Python API & AI Co-Pilot**: Import `load_canonical_bundle`, `ExposureClock`, `BaselineAnchor`, `EvokedResponseExtractor`, and `SubjectInferenceEngine` from `axonflow.downstream` (or use the companion [`AxonFlow-Agent`](https://github.com/Gregliu9627/AxonFlow-Agent)) to build arbitrary sliding-window kinetics, waveform-stratified analyses, or spatial coupling models with automatic mask accounting and anti-pseudoreplication checks.

See the complete directory map, column schemas, scientific caveats, and copy-paste Python / R / MATLAB / Prism recipes in the **[Output Files & Custom Downstream Analysis Guide](https://github.com/Gregliu9627/AxonFlow/blob/main/docs/OUTPUT_DATA_GUIDE.md)**.
