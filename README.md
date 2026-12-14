# AxonFlow

**Version 2.0.8** · [Changelog](https://github.com/Gregliu9627/AxonFlow/blob/main/CHANGELOG.md) · [Output Files & Custom Downstream Guide](https://github.com/Gregliu9627/AxonFlow/blob/main/docs/OUTPUT_DATA_GUIDE.md) · [28-Chapter Learning Manual Source](https://github.com/Gregliu9627/AxonFlow/blob/main/docs/parts/front.md)

**AxonFlow** is a standalone, reproducible scientific toolkit for extracellular **MaxWell MaxOne / MaxTwo high-density microelectrode array (HD-MEA)** ex vivo slice pharmacology and evoked-response experiments, with explicit SpikeInterface `input.reader` extensibility (`nwb_recording`, `mcsraw`, `biocam`, `openephys`, etc.) across multi-platform extracellular recordings.

- **PyPI package**: `axonflow-mea`
- **CLI aliases**: `axonflow-mea`, `axonflow`, and `mea` (equivalent entry points)
- **Python imports**: `import axonflow_mea`, `import axonflow`, and `import maxone_mea` (identical single-instance module namespace)

No manual authoring of dozens of YAML configs or memorizing 23 low-level pipeline stages: with **1 Excel protocol sheet + 9 intuitive `mea` commands**, you can run end-to-end, hash-verified analysis from raw `.raw.h5` channel QC, drift auditing, full-recording Kilosort4 spike sorting, and mandatory human waveform curation to standard pharmacology/challenge statistics and an auto-populated Methods draft.

---

## 1. Installation & Environment Health Check

### Option 1: Install directly from PyPI (recommended for standard & downstream analysis)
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

---

## 2. Five-Step Quickstart for Wet-Lab Researchers

### Step 1: Scan raw H5 files and generate the Excel experiment sheet
```bash
mea init --h5-dir /path/to/raw_h5 --out ./my_study --template washin-washout
```
Available `--template` presets: `washin-washout` (default 3-phase pharmacology), `dose-response` (cumulative concentration series), `blocker-challenge` (antagonist + electrical/optogenetic or High-K+ challenge), and `cohort-compare` (multi-group comparison with Vehicle DiD).

Open `./my_study/experiment_sheet.xlsx`:
- **`Recordings` sheet**: Hardware sampling rate, exact duration in seconds, hardware HPF, and estimated cache footprint are pre-populated automatically; verify `subject_id` (animal/donor ID — assign the same `subject_id` to multiple slices from the same animal), `group` (e.g., `Sham` / `SNI`), and `treatment_arm` (e.g., `Vehicle` / `Drug`).
- **`Phases` sheet**: Specify `role`, `condition`, and start/stop times for each phase (prefer seconds such as `1200`, minutes `20m`, or hours `1.5h` so Excel does not auto-convert unformatted `20:00` cells into 20 hours; **use `END` as the final stop time to snap automatically to each H5 file's exact recording end**).
- **`Pulses` sheet (electrical / optogenetic stimulation only)**: Enter explicit pulse timestamps, regular pulse trains (start/stop + `frequency_hz` + `n_pulses`), or leave blank to auto-read MaxWell H5 hardware events.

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
Sorts the entire recording in a single pass to preserve neuron identity across experimental phases. Once complete, open the `spike_waveform_review.html` path printed in the terminal (all candidate units pass by default — **click abnormal waveform cards to mark them for deletion**), download the signed review CSV, and freeze the canonical intermediate bundle:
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
