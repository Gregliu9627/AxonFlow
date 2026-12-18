# AxonFlow Output Files & Custom Downstream Analysis Guide

**Applies to**: `axonflow-mea` (`AxonFlow`) v2.0.9+ and companion `axonflow-agent` v2.0.9+ · [Back to README](../README.md) · [28-Chapter Learning Manual](parts/front.md)

This guide explains every table, JSON summary, and report produced under `<project>/derivatives/` once upstream processing completes, and shows how wet-lab and computational researchers can freely build custom downstream analyses in **Excel / GraphPad Prism**, **Python (`axonflow.downstream`)**, **R**, **MATLAB**, or via **natural-language prompts in `axonflow-agent`**.

---

## 1. Core Architecture: Compute Once Upstream, Customize Infinitely Downstream

`AxonFlow` deliberately separates expensive, GPU-bound upstream signal processing from fast, flexible downstream analysis:

1. **Upstream (`mea init` → `mea precheck` → `mea upstream` → `mea resume`)**: Runs full-recording channel QC, closed-loop bad-channel demotion, artifact masking, stimulus pulse blanking, drift auditing, whole-recording spike sorting, and mandatory human waveform curation.
2. **Canonical MEA Bundle (`derivatives/bundle_lock.json`)**: `mea resume` verifies every contract and freezes a SHA-256-indexed snapshot of all curated spike trains, waveform morphologies, channel masks, stimulus pulses, and LFP products.
3. **Safe Space Reclamation (`mea clean --apply`)**: Once `bundle_lock.json` is frozen, `mea clean --apply` safely removes multi-hundred-GB temporary sorting caches (`recordings/<recording_id>/prepared_ap/recording.dat`). **Every curated spike train, waveform table, QC mask, recipe table, and report remains permanently intact** so you can iterate on downstream hypotheses for months on any CPU laptop without touching raw `.raw.h5` files again.

---

## 2. Complete Directory Map of `<project>/derivatives/`

```text
<project>/
├── experiment_sheet.xlsx                       # Master protocol workbook (Recordings, Phases, Pulses)
├── custom_analysis/                            # Recommended home for your own scripts & playbooks
│   └── <my_analysis>/                          # Self-contained custom tables, figures, run_manifest.json
└── derivatives/
    ├── bundle_lock.json                        # SHA-256 fingerprint index of the frozen Canonical MEA Bundle
    ├── run_provenance.json                     # Pipeline version, git commit, and execution history
    ├── qc_report.html                          # Offline HTML precheck & drift diagnostic dashboard
    ├── summary_report.html                     # Offline HTML project summary dashboard
    ├── methods_draft.md                        # Auto-populated Methods section draft for manuscripts
    ├── metadata/
    │   ├── recordings.csv                      # Reviewed per-recording cohort & biological-replicate metadata
    │   ├── events.csv                          # Reviewed experimental phases, roles, doses, start/stop times
    │   └── protocol_table_manifest.json        # Protocol ingestion provenance and pulse-count audit
    ├── recordings/<recording_id>/
    │   ├── qc/
    │   │   ├── channel_qc.parquet              # Initial distributed-chunk channel QC table
    │   │   ├── sampled_chunks_qc.parquet       # Per-chunk noise/saturation QC diagnostics
    │   │   └── qc_summary.json                 # Recording-level channel pass/fail counts
    │   ├── artifacts/
    │   │   ├── channel_qc_effective.parquet    # Final channel QC after closed-loop demotion (authoritative)
    │   │   ├── bad_intervals.parquet           # Shared & channel-local artifact mask intervals (authoritative)
    │   │   ├── artifact_scan_summary.json      # Full-recording scan coverage & demotion audit
    │   │   └── stim_pulses.parquet             # Optional fallback stimulus pulse table (if emitted here)
    │   ├── pulses/
    │   │   └── stim_pulses.parquet             # Resolved electrical/optogenetic pulse timestamps & blanking windows
    │   ├── drift_audit/
    │   │   ├── recording_drift_audit.parquet   # Longitudinal MAD(t), -4/-5/-6σ MUA, amplitude & half-width traces
    │   │   └── drift_audit_summary.json        # Automated drift triage diagnosis (Z-axis, noise, XY, rundown)
    │   ├── vendor_mua/
    │   │   ├── vendor_mua_spikes.parquet       # Hardware-detected electrode-level spikes (MUA, never SUA)
    │   │   ├── vendor_mua_condition_rates.parquet  # Per-electrode MUA firing rates per experimental event
    │   │   ├── vendor_population_rate_1s.parquet   # 1-second array-wide MUA population firing rate trace
    │   │   └── vendor_mua_summary.json
    │   ├── lfp/                                # Standard LFP outputs (generated ONLY if hardware_hpf_hz <= 5 Hz)
    │   │   ├── lfp_eligibility.json            # Hardware HPF audit (eligible vs physically invalid 300 Hz HPF)
    │   │   ├── lfp_channel_band_power.parquet  # Per-channel delta/theta/alpha/beta/gamma band power per event
    │   │   ├── lfp_condition_psd.parquet       # Condition-averaged power spectral density curves
    │   │   ├── lfp_band_power_timecourse.parquet   # Time-resolved LFP band power trajectory
    │   │   └── lfp_coherence.parquet           # Inter-channel LFP coherence (when computed)
    │   ├── lfp_pac/                            # Optional phase-amplitude coupling (hardware_hpf_hz <= 5 Hz only)
    │   ├── prepared_ap/                        # Temporary binary cache (`recording.dat`) — deleted by `mea clean --apply`
    │   └── spikes/<sorter>/                    # e.g. spikes/kilosort4/
    │       ├── sorting/
    │       │   ├── sorting/                    # Saved SpikeInterface SortingExtractor directory
    │       │   └── sorting_summary.json
    │       ├── sua/
    │       │   ├── unit_quality_metrics.parquet                # Automated pre-review quality metrics
    │       │   ├── unit_quality_metrics_manual_curated.parquet # Human-curated authoritative SUA roster
    │       │   ├── unit_waveform_features.parquet              # Upsampled gain-independent waveform shape & coordinates
    │       │   ├── unit_template_waveforms.parquet             # Normalized mean extracellular waveform traces
    │       │   ├── putative_waveform_classes.parquet           # Anonymous W-view extracellular morphology strata
    │       │   └── duplicate_unit_candidates.parquet           # Oversplit candidate pairs flagged for exclusion
    │       ├── features/
    │       │   ├── sorted_unit_spikes.parquet                  # Every spike timestamp (s) + `time_is_good` mask flag
    │       │   └── unit_condition_features.parquet             # Per-unit × per-event rates, valid durations, ISI/burst metrics
    │       ├── network/
    │       │   ├── network_bursts.parquet                      # Detected array-wide network burst events
    │       │   ├── sttc_edges.parquet                          # Pairwise Spike Time Tiling Coefficient (STTC) edges
    │       │   ├── network_condition_summary.parquet           # Per-event network burst & synchrony summary
    │       │   └── network_node_metrics.parquet                # Per-unit graph degree & coupling strength
    │       ├── spike_field/                                    # Spike-LFP phase locking (if LFP-eligible)
    │       └── array_waveform_map/                             # Spatial array glyph source CSV/Parquet & figures
    ├── group/<sorter>/
    │   └── waveform_review/
    │       ├── spike_waveform_review.html      # Single-file interactive browser waveform curation UI
    │       └── manual_curation_manifest.json   # SHA-256 audit binding the researcher's review CSV
    └── recipes/
        ├── washin-washout/                     # Dual `.csv` + `.parquet` tables + `figures/*.{svg,png}`
        ├── dose-response/                      # Dual `.csv` + `.parquet` tables + `figures/*.{svg,png}`
        ├── blocker-challenge/                  # Dual `.csv` + `.parquet` tables + `figures/*.{svg,png}`
        └── cohort-compare/                     # Dual `.csv` + `.parquet` tables + `figures/*.{svg,png}`
```

Every stage directory also contains a `run_manifest.json` recording exact input file fingerprints, configuration parameters, and software version for complete reproducibility.

---

## 3. Detailed Table Schemas, Key Columns & Units

### 3.1 Project Metadata (`derivatives/metadata/`)

| File | Format | Key Columns | Purpose |
| :--- | :--- | :--- | :--- |
| `recordings.csv` | CSV | `recording_id`, `recording_path`, `experimental_unit_id`, `subject_id`, `group`, `treatment_arm` | Maps every recording to its biological replicate (`subject_id` = animal/donor; `experimental_unit_id` = independent slice), disease/genotype `group`, and `treatment_arm`. |
| `events.csv` | CSV | `recording_id`, `event_id`, `phase`, `condition`, `role`, `concentration_nM` (optional), `start_s`, `stop_s` | Declares every experimental epoch (`role` ∈ `settle`, `baseline`, `pretreatment_blocker`, `drug`, `challenge_depolarizing`, `washout`, `viability_positive_control`) in seconds from recording start. |

### 3.2 Curated Spike Trains & Per-Condition Unit Features (`recordings/<id>/spikes/<sorter>/features/`)

| File | Format | Key Columns & Units | Notes |
| :--- | :--- | :--- | :--- |
| `sorted_unit_spikes.parquet` | Parquet | `recording_id`, `unit_id`, `main_channel_id`, `frame_no_relative` (samples), `time_s` (s), `sorting_duration_s` (s), `time_is_good` (bool) | **Primary event-level spike table.** Contains every spike of every curated SUA unit. Always filter to `time_is_good == True` (or use `bundle.unit_spike_trains(rec_id, clean_only=True)`) so spikes inside artifact masks or stimulus blanking dead-zones are never counted. |
| `unit_condition_features.parquet` | Parquet | `recording_id`, `unit_id`, `event_id`, `condition`, `start_s`, `stop_s`, `declared_start_s`, `declared_stop_s`, `declared_duration_s`, `in_recording_duration_s`, `event_outside_recording`, `valid_duration_s` (s), `excluded_duration_s` (s), `n_valid_intervals`, `n_spikes`, `firing_rate_hz` (Hz), `isi_median_s` (s), `isi_cv`, `cv2`, `burst_isi_fraction` | Complete rectangular `curated_unit × event` table. `firing_rate_hz == n_spikes / valid_duration_s` (or `NaN` if `valid_duration_s == 0` / event is outside recording). Silent units (`n_spikes == 0` with `valid_duration_s > 0`) are explicitly preserved as `0.0 Hz`. |

### 3.3 Curated Quality Metrics & Extracellular Waveforms (`recordings/<id>/spikes/<sorter>/sua/`)

| File | Format | Key Columns & Units | Notes |
| :--- | :--- | :--- | :--- |
| `unit_quality_metrics_manual_curated.parquet` | Parquet | `recording_id`, `unit_id`, `quality_tier` (`SUA_strict`, `SUA_lenient`, `multi_unit_or_noise`), `quality_tier_enhanced`, `num_spikes`, `isi_violations_ratio_valid_time`, `snr_valid_noise`, `presence_ratio_valid_time`, `duplicate_candidate_exclude` (bool), `extremum_channel_id`, `x_um`, `y_um` | **Authoritative curated unit roster** bound by SHA-256 to `unit_quality_metrics.parquet` and the researcher's review CSV. Use this table to define the full set of curated SUA units (including 0-spike units in specific phases) and to exclude oversplit `duplicate_candidate_exclude == True` units from pairwise synchrony graphs. |
| `unit_waveform_features.parquet` | Parquet | `recording_id`, `unit_id`, `main_channel_id`, spatial coordinates (`x_um` / `y_um` or `unit_x_um` / `unit_y_um`), `waveform_metric_valid` (bool), `trough_to_peak_ms_upsampled` (ms), `negative_half_width_ms_upsampled` (ms), `peak_to_trough_ratio_upsampled`, `repolarization_slope_normalized_per_ms` (1/ms), `waveform_was_inverted` (bool) | Cubic-spline upsampled, gain-independent extracellular waveform morphology features computed consistently across sampling rates. |
| `unit_template_waveforms.parquet` | Parquet | `recording_id`, `unit_id`, sample time / normalized mean waveform amplitudes | Ready for plotting grand-average normalized spike shapes per cluster or treatment group. |
| `putative_waveform_classes.parquet` | Parquet | `recording_id`, `unit_id`, anonymous W-view cluster assignment, `waveform_phenotype_interpretation` | Unsupervised extracellular morphology strata (`W0`, `W1`, …). |

> **Scientific Interpretation Boundary for Waveform Strata (`W` View)**: As recorded on every row of `putative_waveform_classes.parquet`, extracellular waveform clusters represent **anonymous extracellular waveform morphology strata only**. Do **not** label narrow-spike vs broad-spike clusters as fast-spiking (FS) vs regular-spiking (RS), inhibitory vs excitatory, or GABAergic vs glutamatergic without molecular, optotagged, or intracellular ground truth.

### 3.4 Channel QC, Artifact Masks, Stimulus Pulses & Longitudinal Drift

| Path | Key Columns & Units | Notes |
| :--- | :--- | :--- |
| `artifacts/channel_qc_effective.parquet` | `channel_id`, `x_um` (µm), `y_um` (µm), `is_good` (bool), noise/saturation metrics | Authoritative post-demotion channel table (replaces initial sampled `qc/channel_qc.parquet`). |
| `artifacts/bad_intervals.parquet` | `recording_id`, `channel_id`, `start_s` (s), `stop_s` (s), `reason`, `source` | Rows with blank/null `channel_id` mask the entire array (shared bad intervals); rows with a specific `channel_id` mask only that electrode (channel-local masks). |
| `pulses/stim_pulses.parquet` | `recording_id`, `pulse_id`, `train_id`, `stim_type` (`electrical` / `optogenetic`), `pulse_time_s` (s), `blank_before_ms` (ms), `blank_after_ms` (ms), `source` | Exact stimulus onset times and pre-filter blanking dead-zones. Used automatically by `ExposureClock` and `EvokedResponseExtractor`. |
| `drift_audit/recording_drift_audit.parquet` & `drift_audit_summary.json` | Time-binned `MAD(t)`, `-4σ/-5σ/-6σ` offline MUA, median spike amplitude & half-width, primary diagnosis | Diagnoses `Z_AXIS_COUPLING_DECAY` vs `THRESHOLD_NOISE_DRIFT` vs `XY_MECHANICAL_SHIFT` vs `TRUE_ACTIVITY_RUNDOWN_OR_MODULATION`. |

### 3.5 Network Synchrony, Electrode-Level MUA & Hardware-Gated LFP

| Path | Key Columns & Units | Notes |
| :--- | :--- | :--- |
| `spikes/<sorter>/network/network_bursts.parquet` | `recording_id`, `event_id`, burst start/stop/duration (s), participating unit count, peak population rate | Array-wide synchronous burst events detected on clean time. |
| `spikes/<sorter>/network/sttc_edges.parquet` | `recording_id`, `event_id`, `source`, `target`, `sttc`, `valid_duration_s` | Pairwise Spike Time Tiling Coefficient (STTC) edges (excludes `duplicate_candidate_exclude` units by default). |
| `spikes/<sorter>/network/network_condition_summary.parquet` & `network_node_metrics.parquet` | Per-event burst rate/duration/mean STTC; per-unit degree & weighted coupling | Ready to merge with `unit_waveform_features.parquet` or `recordings.csv`. |
| `vendor_mua/vendor_mua_condition_rates.parquet` & `vendor_population_rate_1s.parquet` | Per-electrode hardware-threshold MUA rates & 1 s population rate trace | Strictly electrode-level multi-unit activity (never treat as SUA). |
| `lfp/lfp_channel_band_power.parquet`, `lfp_condition_psd.parquet`, `lfp_band_power_timecourse.parquet`, `lfp_coherence.parquet` | Per-channel delta/theta/alpha/beta/gamma band power, PSD (Hz vs µV²/Hz), `output_class` | Generated **only** for continuous recordings with `hardware_hpf_hz <= 5 Hz` (`output_class == "standard_lfp"`). Always inspect `lfp/lfp_eligibility.json` first. |

### 3.6 Standard Downstream Recipe Tables (`derivatives/recipes/<recipe>/`)

Every table below is written in **both `.csv` (Excel / GraphPad Prism / R / MATLAB ready) and `.parquet` (fast columnar analytics)** alongside publication-ready vector `figures/*.svg` and `figures/*.png`:

| Recipe (`mea analyze --recipe ...`) | Output Table Stems (`.csv` & `.parquet`) | What Each Table Contains |
| :--- | :--- | :--- |
| **`washin-washout`** | `unit_phase_features`, `subject_phase_summary`, `paired_contrast_statistics`, `vehicle_did_statistics` *(multi-arm)*, `baseline_stationarity_audit`, `terminal_viability_audit` | Per-unit & subject-level firing rate, `delta_vs_baseline`, `log2fc_vs_baseline`, optional rundown-detrended columns, paired Wilcoxon/Hodges-Lehmann contrasts + BH-FDR `fdr_q_value`, Vehicle DiD, baseline stability, and High-K+ viability checks. |
| **`dose-response`** | `unit_dose_features`, `subject_dose_summary`, `dose_vs_baseline_statistics`, `subject_monotonic_trend`, `strata_hill_fits`, `baseline_stationarity_audit` | Concentration-indexed (`concentration_nM`) unit & subject curves, per-subject Spearman monotonic trend (`spearman_dose_rho`), and stratified 3PL Hill fits (`hill_ec50_nM`, `hill_n`, `hill_r2`, `hill_fit_status`). |
| **`blocker-challenge`** *(pulse_evoked)* | `evoked_psth`, `evoked_unit_metrics`, `evoked_subject_summary`, `evoked_blocker_contrasts` | Pulse-locked PSTH time bins, per-unit evoked response probability, net evoked firing rate, first-spike latency & jitter, paired-pulse ratios, and subject-level blocker contrasts. |
| **`blocker-challenge`** *(chemical_challenge)* | `challenge_timecourse`, `challenge_unit_kinetics`, `challenge_subject_kinetics`, `challenge_blocker_statistics`, `challenge_phase_contrasts` | 10 s binned response trajectories, transient peak rate, onset latency, mask-weighted net AUC spikes, depolarization-block flags, and between-arm/within-subject contrasts. |
| **`cohort-compare`** | `cohort_unit_features`, `cohort_subject_summary`, `subject_semantic_stage_summary`, `between_group_baseline_statistics`, `vehicle_did_statistics`, `baseline_stationarity_audit` | Multi-group baseline comparison (`Sham` vs `SNI`, etc.), harmonized semantic stage summary (`baseline`, `post_treatment`, `washout`), and within-group Time-Matched Vehicle DiD. |

### 3.7 Advanced Companion Playbook Tables (`axonflow-agent`)

When running the companion [`AxonFlow-Agent`](https://github.com/Gregliu9627/AxonFlow-Agent) CLI playbooks on `derivatives/`, every table is also emitted as dual `.csv` + `.parquet` + `report.md` + `figures/` + `run_manifest.json`:

- **`axonflow-agent compare`** (Playbook 4): `unified_unit_features`, `unified_subject_summary`, `within_group_phase_contrasts`, `between_group_contrasts`, `vehicle_did_contrasts`, `comparison_methodology_lock.json` + 2 multi-panel 300-DPI dashboards (`unified_group_comparison_dashboard.{svg,png}`, `unified_phase_trajectories.{svg,png}`).
- **`axonflow-agent plot-atlas`** (Playbook 5): 4-figure 300-DPI publication atlas (`fig1_cohort_raster_and_psth`, `fig2_waveform_morphology_and_array_map`, `fig3_unified_group_comparison`, `fig4_network_synchrony_and_coupling`) + `atlas_unit_event_features`, `atlas_subject_phase_summary`, `atlas_psth_summary.csv`.
- **`axonflow-agent sliding-pkpd`**: `unit_sliding_pkpd_timecourse`, `unit_pkpd_kinetics` (`early_onset_effect_log2fc`, `auc_effect_log2fc_min`, `kinetics_fit_status`, `t50_onset_s`, `tau_exp_onset_s`), `subject_sliding_pkpd_timecourse`, `subject_pkpd_kinetics`, `subject_epoch_summary`, `subject_pkpd_contrasts` (supports `--drug-phase all`).
- **`axonflow-agent spatial-coupling`**: `unit_spatial_event_rates`, `pairwise_distance_sttc_edges` (`distance_um` + `sttc`), `recording_spatial_coupling_summary` (`short_local_mean_sttc`, `medium_mesoscale_mean_sttc`, `long_range_mean_sttc`, `lambda_decay_um`, `common_pair_*`, `active_to_array_rg_ratio`), `subject_spatial_coupling_summary`, `subject_spatial_coupling_contrasts`.
- **`axonflow-agent rescue-screen`**: `subject_rescue_scores`, `compound_rescue_ranking`, `vehicle_did_contrasts`, `disease_rescue_model_audit.json` (supports non-Sham/SNI auto-resolution, `--reference-rescue-arm none`, and `--post-phase all`).

---

## 4. Five Scientific Rules for Safe Custom Downstream Analysis

If you write your own scripts directly on the Parquet/CSV tables, follow these five safeguards (all of which are enforced automatically when using `axonflow.downstream`):

1. **Never divide spike counts by raw `(stop_s - start_s)`**: Always filter spikes to `time_is_good == True` (or load via `bundle.unit_spike_trains(rec_id, clean_only=True)`) and divide by `valid_duration_s` after subtracting both shared and channel-local `bad_intervals` plus stimulus blanking dead-zones.
2. **Never drop `0 Hz` silent units**: Grouping directly on `sorted_unit_spikes.parquet` silently omits neurons that stopped firing under a drug, inflating post-drug mean firing rates. Always start from the full curated unit roster in `unit_quality_metrics_manual_curated.parquet` (or `bundle.curated_units(rec_id)`).
3. **Never treat neurons or electrodes as independent biological $N$**: Aggregate `unit_id → recording_id → experimental_unit_id → subject_id` before running p-value tests. When independent subject count $N < 6$, report descriptive effect sizes (median, IQR, Hodges-Lehmann shift) without claiming significance (`descriptive_underpowered`).
4. **Exclude oversplit duplicates from pairwise correlation/STTC analyses**: Filter out units where `duplicate_candidate_exclude == True` in `unit_quality_metrics_manual_curated.parquet` before computing STTC, cross-correlograms, or graph metrics so a single split neuron does not create artificial `STTC ≈ 1.0` edges.
5. **Respect hardware and claim boundaries**: Only run LFP / PAC / spike-field analyses when `lfp_eligibility.json` confirms `eligible == true` (`hardware_hpf_hz <= 5 Hz`), and report `W`-view waveform clusters as anonymous extracellular waveform morphology strata unless independently validated.

---

## 5. Copy-Paste Examples Across 4 Customization Workflows

### Workflow A: Zero-Code Analysis in Excel / GraphPad Prism

Open any `.csv` inside `derivatives/recipes/<recipe>/`:
- **Before–After paired drug plot (Prism Paired / Repeated Measures)**: Open `subject_phase_summary.csv`, filter or pivot `inference_unit_id` (rows) × `analysis_label` (columns) using `firing_rate_hz`, `firing_rate_hz_log2fc_vs_baseline`, or `burst_rate_per_min`.
- **Dose–Response curve (Prism XY Nonlinear Regression)**: Open `subject_dose_summary.csv` and plot `concentration_nM` (X) vs `firing_rate_hz_log2fc_vs_baseline` (Y), grouped by `group` / `treatment_arm`; compare your fit against `strata_hill_fits.csv`.
- **Evoked PSTH or High-K+ timecourse**: Open `evoked_psth.csv` (ms bin vs evoked rate Hz) or `challenge_timecourse.csv` (10 s bin vs firing rate Hz).
- **Single-neuron distribution plots (violin/raincloud)**: Open `unit_phase_features.csv` for descriptive unit-level distributions (while keeping inferential p-values strictly anchored on `subject_phase_summary.csv` / `paired_contrast_statistics.csv`).

---

### Workflow B: Custom Python Analysis via `axonflow.downstream` (Recommended)

The `axonflow.downstream` module (also importable as `axonflow_mea.downstream` or `maxone_mea.downstream`) enforces hash verification, artifact/pulse exposure accounting, complete zero-firing grids, baseline isolation, and anti-pseudoreplication automatically.

#### Example B1: Custom Sliding-Window Timecourse + Baseline Normalization + Subject Rollup
```python
from pathlib import Path
import pandas as pd
from axonflow.downstream import (
    BaselineAnchor,
    ExposureClock,
    SubjectInferenceEngine,
    load_canonical_bundle,
)

# 1. Load & SHA-256 verify the frozen upstream bundle (runs in <1 s on CPU)
bundle = load_canonical_bundle("./my_study/derivatives", verify_hashes=True)

# 2. Compute custom 30 s sliding windows (15 s step) with exact artifact & pulse blanking
per_rec_frames = []
for rec_id in bundle.recording_ids:
    trains = bundle.unit_spike_trains(rec_id, clean_only=True)  # keeps 0-spike curated units
    ch_map = bundle.unit_channel_map(rec_id)
    qc = bundle.channel_qc(rec_id)
    good_ch = qc.loc[qc["is_good"].astype(bool), "channel_id"].astype(str).tolist()

    clock = ExposureClock(
        rec_id,
        bundle.recording_duration_s(rec_id),
        bad_intervals=bundle.bad_intervals(rec_id),
        pulses=bundle.pulses(rec_id),
        retained_channel_ids=good_ch,
    )
    windows = clock.build_sliding_windows(
        start_s=0.0,
        stop_s=bundle.recording_duration_s(rec_id),
        window_s=30.0,
        step_s=15.0,
        min_valid_fraction=0.5,
    )
    df_rec = clock.measure_spike_trains(
        trains,
        windows,
        entity_column="unit_id",
        window_id_column="window_id",
        entity_channels=ch_map,
    )
    per_rec_frames.append(df_rec)

sliding_df = pd.concat(per_rec_frames, ignore_index=True)

# 3. Measure full-phase features, normalize strictly to pre-drug baseline, and roll up to subjects
phase_frames = []
for rec_id in bundle.recording_ids:
    trains = bundle.unit_spike_trains(rec_id, clean_only=True)
    clock = ExposureClock(
        rec_id,
        bundle.recording_duration_s(rec_id),
        bad_intervals=bundle.bad_intervals(rec_id),
        pulses=bundle.pulses(rec_id),
    )
    rec_events = bundle.events.loc[bundle.events["recording_id"] == rec_id]
    phase_frames.append(
        clock.measure_spike_trains(
            trains,
            rec_events,
            entity_column="unit_id",
            window_id_column="event_id",
            entity_channels=bundle.unit_channel_map(rec_id),
        )
    )

unit_phase_df = pd.concat(phase_frames, ignore_index=True)
anchor = BaselineAnchor.from_events(bundle.events)
unit_norm_df = anchor.normalize_features(unit_phase_df, value_columns=("firing_rate_hz",))

engine = SubjectInferenceEngine(bundle.recordings, inference_unit="auto", minimum_n_for_test=6)
subject_df = engine.aggregate_to_inference_units(unit_norm_df, label_column="phase")

out_dir = Path("./my_study/custom_analysis/my_sliding_study")
out_dir.mkdir(parents=True, exist_ok=True)
sliding_df.to_csv(out_dir / "custom_sliding_30s.csv", index=False)
subject_df.to_csv(out_dir / "custom_subject_summary.csv", index=False)
```

#### Example B2: Stratifying Drug Response by Extracellular Waveform Morphology (`trough_to_peak_ms_upsampled`)
```python
import pandas as pd
from axonflow.downstream import load_canonical_bundle

bundle = load_canonical_bundle("./my_study/derivatives")

# Load unit-level phase features already generated by `mea analyze --recipe washin-washout`
unit_phase = pd.read_parquet("./my_study/derivatives/recipes/washin-washout/unit_phase_features.parquet")

# Merge upsampled extracellular waveform morphology features across all recordings
wf_parts = []
for rec_id in bundle.recording_ids:
    wf = bundle.waveform_features(rec_id)
    if wf is not None and not wf.empty:
        wf_parts.append(wf[["recording_id", "unit_id", "trough_to_peak_ms_upsampled", "negative_half_width_ms_upsampled", "waveform_metric_valid"]])

wf_all = pd.concat(wf_parts, ignore_index=True)
merged = unit_phase.merge(wf_all, on=["recording_id", "unit_id"], how="left")

# Example: anonymous narrow-trough (<0.45 ms) vs broad-trough (>=0.45 ms) morphology strata
valid_wf = merged.loc[merged["waveform_metric_valid"].fillna(False)].copy()
valid_wf["waveform_stratum"] = valid_wf["trough_to_peak_ms_upsampled"].lt(0.45).map(
    {True: "narrow_morphology", False: "broad_morphology"}
)
print(
    valid_wf.groupby(["phase", "waveform_stratum"])["firing_rate_hz_log2fc_vs_baseline"]
    .agg(["count", "median"])
)
```

#### Example B3: Custom Pulse-Locked Evoked PSTH & First-Spike Latency
```python
from axonflow.downstream import EvokedResponseExtractor, load_canonical_bundle

bundle = load_canonical_bundle("./my_study/derivatives")
rec_id = bundle.recording_ids[0]
extractor = EvokedResponseExtractor(
    rec_id,
    bundle.recording_duration_s(rec_id),
    bad_intervals=bundle.bad_intervals(rec_id),
)
psth_df, unit_evoked_df, phase_summary_df = extractor.extract(
    bundle.unit_spike_trains(rec_id, clean_only=True),
    bundle.pulses(rec_id),
    bundle.events,
    entity_channels=bundle.unit_channel_map(rec_id),
)
psth_df.to_csv("./my_study/custom_analysis/custom_psth.csv", index=False)
```

---

### Workflow C: Direct Loading in R and MATLAB

#### R (`arrow` + `dplyr`)
```r
library(arrow)
library(dplyr)
library(readr)

# 1. Ready-to-plot subject summary from standard recipe
subj <- read_csv("my_study/derivatives/recipes/washin-washout/subject_phase_summary.csv")

# 2. Direct per-recording Parquet inspection (preserving curated 0-Hz roster & clean spikes)
rec_dir <- "my_study/derivatives/recordings/rec_01/spikes/kilosort4"
curated <- read_parquet(file.path(rec_dir, "sua/unit_quality_metrics_manual_curated.parquet")) |>
  filter(quality_tier %in% c("SUA_strict", "SUA_lenient"))

clean_spikes <- read_parquet(file.path(rec_dir, "features/sorted_unit_spikes.parquet")) |>
  filter(time_is_good == TRUE, unit_id %in% curated$unit_id)

unit_feats <- read_parquet(file.path(rec_dir, "features/unit_condition_features.parquet"))
waveforms  <- read_parquet(file.path(rec_dir, "sua/unit_waveform_features.parquet"))
```

#### MATLAB (`readtable` & `parquetread`)
```matlab
% 1. Ready-to-plot subject summary CSV
subj = readtable("my_study/derivatives/recipes/washin-washout/subject_phase_summary.csv");

% 2. Direct per-recording Parquet spike & waveform tables
recDir = "my_study/derivatives/recordings/rec_01/spikes/kilosort4";
spikes = parquetread(fullfile(recDir, "features", "sorted_unit_spikes.parquet"));
cleanSpikes = spikes(spikes.time_is_good == true, :);
unitFeats = parquetread(fullfile(recDir, "features", "unit_condition_features.parquet"));
waveforms = parquetread(fullfile(recDir, "sua", "unit_waveform_features.parquet"));
```

---

### Workflow D: Natural-Language Custom Analyses & Automated Contract Validation (`axonflow-agent`)

If you also install the companion package (`pip install "axonflow-mea @ https://github.com/Gregliu9627/AxonFlow/archive/refs/tags/v2.0.9.zip" "axonflow-agent @ https://github.com/Gregliu9627/AxonFlow-Agent/archive/refs/tags/v2.0.9.zip"` and `axonflow-agent install-skill`), you can describe bespoke analyses in plain language to your AI coding assistant (Antigravity, Claude Code, Codex CLI, Cursor), or run the preflight inspector and 5 built-in playbooks directly offline:

```bash
# Inspect groups, replicate counts N, phases, SUA/LFP readiness & pre-filled commands
axonflow-agent inspect --derivatives ./my_study/derivatives

# Run unified methodology-locked comparison & 4-figure publication atlas
axonflow-agent compare --derivatives ./my_study/derivatives --output-dir ./my_study/custom_analysis/compare
axonflow-agent plot-atlas --derivatives ./my_study/derivatives --output-dir ./my_study/custom_analysis/atlas

# Run specialized playbooks directly on a locked bundle
axonflow-agent sliding-pkpd --derivatives ./my_study/derivatives --output-dir ./my_study/custom_analysis/pkpd
axonflow-agent spatial-coupling --derivatives ./my_study/derivatives --output-dir ./my_study/custom_analysis/spatial
axonflow-agent rescue-screen --derivatives ./my_study/derivatives --output-dir ./my_study/custom_analysis/rescue

# Audit ANY custom downstream folder (yours or AI-authored) for scientific & provenance compliance
axonflow-agent validate ./my_study/custom_analysis/my_sliding_study --bundle ./my_study/derivatives
```

The validator checks SHA-256 `bundle_lock.json` provenance (`run_manifest.json`), `firing_rate_hz == n_spikes / valid_duration_s` mask arithmetic, complete zero-firing unit grids, absence of unit/electrode pseudoreplication or underpowered finite p-values, and non-empty source-data CSVs beside figures.
