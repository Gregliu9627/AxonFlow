# 5 MaxOne H5: Routing, Sampling, and Hardware High-Pass Filtering

## 5.1 What Is Actually Inside the File

On disk, a MaxOne recording file is an HDF5 container. Before doing anything else, `inspect_maxwell_h5` in `io.py` dynamically discovers `/data_store/data*` (defaulting to `/data_store/data0000` for MaxOne, and selectable by `well`/`rec` for MaxTwo) and verifies that all six core paths exist simultaneously: `groups/routed/raw`, `groups/routed/frame_nos`, `groups/routed/channels`, `settings/mapping`, `settings/sampling`, and `settings/hpf`. If any path is missing, it raises `Not a supported routed MaxOne recording; missing: [...]` and halts rather than falling back to a "best-effort" read. This is intentional: for an HDF5 file whose structure does not match expectations, any speculative parsing produces a table that looks normal while silently misreading one or more fields.

Immediately following this is a three-way channel-count contract: the first dimension of `raw`, the length of `settings/mapping`, and the length of `groups/routed/channels` must be strictly equal; otherwise, `Channel contract failed` is raised. Why does this warrant a dedicated check? Because HD-MEAs are **routed**: the chip carries far more electrodes than recording channels, so only a subset is connected to the amplifiers in any given experiment, and `mapping` is the sole record binding `channel`, `electrode`, `x`, and `y` together. If these three counts disagree, channels become misaligned with their geometric coordinates, and that misalignment will never announce itself—it propagates silently into the spatial coverage of artifact scanning, the channel adjacency used by the spike sorter, and the final array waveform map, with every step "succeeding" and every step wrong.

Equally important, the file contains **two timelines**. `frame_nos` records acquisition-side wall-clock frame numbers, whereas the number of columns in `raw` is the number of samples actually written to disk. `inspect_maxwell_h5` records the endpoints of the former as `raw_frame_start` and `raw_frame_stop_exclusive` (the latter being `frame_nos[-1] + 1`, half-open), while `duration_s` is computed from the latter: `n_frames / sampling_rate_hz`. The difference between the two, `frame_span_extra`, is the number of frames dropped during acquisition; its permitted range is `max(1, ceil(n_frames * 1e-4))`, and any negative value or exceedance raises an error.

| Field | H5 Source | Downstream Use |
| --- | --- | --- |
| `sampling_rate_hz` | `settings/sampling` | All seconds ↔ frames conversions |
| `hardware_hpf_hz` | `settings/hpf` | LFP eligibility gate (Chapter 21) |
| `gain` / `lsb_volts` | `settings/gain` / `settings/lsb` | Only `lsb_volts` is consumed; see Section 5.3 |
| `spike_only` | `/assay/inputs/spike_only` | Whether continuous voltage traces were stored |
| `n_frames` / `duration_s` | `raw.shape[1]` | Length of the stored-sample timeline |
| `raw_frame_start` / `raw_frame_stop_exclusive` | First/last of `frame_nos` | Frame-number window for vendor spikes |
| `x_min_um` … `y_max_um` | `settings/mapping` | Spatial extent of the routed array region |

One implementation detail is worth noting: beyond those six mandatory paths, auxiliary fields such as `/version`, `/mxw_version`, `/assay/inputs/spike_only`, `spikes`, and `events` are read defensively (automatically marked as unknown or empty sets when absent rather than guessed). For multi-segment H5 files concatenated with `;`, sampling rate, `gain`, and `lsb_volts` are also cross-checked for consistency across segments.

## 5.2 spike_only Does Not Mean "Spikes Only"

In the H5 container, `spike_only` is stored as a string and evaluated in code via `str(value).strip().lower() == "true"`. Setting `spike_only=false` means that continuous voltage traces were saved to disk. It does **not** mean that those continuous traces are wideband, nor that they are suitable for any low-frequency analysis. This is the single most frequently misread field in the entire workflow: its name sounds as though it describes frequency bandwidth, when in reality it only describes *what was stored*. Bandwidth is governed by `settings/hpf`, and neither field implies the other.

Regardless of the value of `spike_only`, the file typically also contains a `spikes` dataset consisting of online threshold crossings detected by MaxLab during acquisition. These detections represent **electrode-level multi-unit activity (MUA)**, not sorted single neurons. When exporting them, `export_vendor_spikes` hardcodes the amplitude unit as `vendor_native_unverified` and attaches two fixed warnings to the summary: `amplitude_warning` and `entity_warning` (explicitly stating that vendor detections are electrode-level MUA, not sorted units). Calling them "units" is the very first issue a reviewer will flag.

These detections carry another technical trap: they are timestamped using `frameno` (wall-clock frame numbers), whereas artifact masks, spike sorting, and LFP analysis all operate on the stored-sample timeline. During export, the code monotonically maps each valid frame number back to its stored-sample index via `np.searchsorted(frame_nos, frames)`, discarding detections outside `[raw_frame_start, raw_frame_stop_exclusive)` (and excluding stimulation blanking windows whenever stimulation pulses are present). Even so, if frames were dropped during acquisition in unmasked regions, the two timelines can still drift apart; `check_frame_drop_alignment` quantifies `frame_drop_offset_s` and refuses to apply potentially misaligned masks unless `vendor_mua.allow_unmasked_frame_drops: true` is explicitly enabled.

Why not simply "use it if it is approximately aligned"? Because a misaligned mask errs in **both directions**: saturated intervals that should have been removed are retained as good time in both numerator and denominator, while an equally long stretch of genuinely clean recording is needlessly discarded. The two errors do not cancel out—you simultaneously retain artifacts and lose clean data, while `bad_fraction` looks completely normal.

## 5.3 Gain, LSB, and When You Can Legitimately Say µV

`inspect_maxwell_h5` reads `settings/gain` and `settings/lsb` verbatim into `RecordingInfo` and writes them to `inventory.parquet`. Note one critical fact, however: the entire QC and artifact-scanning chain **never uses them**. Every `get_traces` call in `qc.py` and `artifacts.py` explicitly passes `return_in_uV=False`, and all summary statistics end with `_count`—`median_count`, `mad_sigma_count`, `rms_count`, `p01_count`, and `p99_count`. In the audit script, the spectral power column is named `median_band_power_adc2`, not `uV2`.

The only place in this pipeline that converts counts to physical units is `array-waveform-map`: if a non-zero `lsb_volts` can be read from the raw H5 header, it computes `lsb_uv = lsb_volts * 1e6` as the conversion factor, writes `uV` to `amplitude_unit`, records the exact numerical value in `lsb_uv`, and labels the colorbar in µV; if it cannot be read (e.g., non-MaxWell input or a read exception), it prints a notice and keeps `adc_counts`. Because the conversion factor and unit label are written together into the output artifact, anyone inspecting the figure can trace exactly how the values were derived.

| Unit Label | Where It Appears | Meaning |
| --- | --- | --- |
| `*_count` columns | `channel_qc.parquet`, `sampled_chunks_qc.parquet` | Raw ADC counts, unconverted |
| `vendor_native_unverified` | `amplitude_unit` of `vendor_spikes` | Vendor-reported amplitude in unverified native units |
| `median_band_power_adc2` | `spectral_band_power.csv` | Squared ADC counts, not µV² |
| `adc_counts` / `uV` | `amplitude_unit` of `array_waveform_map_*` | Depends on whether a verified LSB was obtained |

A seemingly more convenient alternative is to "convert everything to µV on load and never think about units again." The benefits and costs of that choice are severely asymmetric, as discussed in the callout box at the end of this chapter.

**This must be decided by the experimenter**: whether the LSB stored in the H5 header can be treated as "verified." Acceptable verification requires checking it against an injected test signal of known amplitude or a manufacturer calibration record. Until then, reporting ADC counts in the outputs is honest, whereas relabeling them as µV is fabrication.

## 5.4 Hardware High-Pass Filtering Is an Irreversible Choice

`settings/hpf` records the **analog** high-pass cutoff frequency applied prior to digitization by the ADC. On MaxOne, the AP configuration is typically 300 Hz, whereas the LFP configuration is around 1 Hz. A 300 Hz hardware high-pass filter means that signals below 300 Hz were attenuated and phase-distorted **before** being digitized. Digital filtering can only operate on what was already stored; it cannot recover signal components whose amplitude was lost and whose phase near the passband edge was nonlinearly shifted before sampling.

In `audit_maxwell_recording.py`, `lfp_decision` encodes this rule as three mutually exclusive outcomes: if there is no continuous stream or `spike_only=true` → `not_available`; if `hpf_hz <= 5` → `candidate_wideband_for_lfp` (with a reminder to verify the transfer function and check for artifacts); otherwise → `not_valid_for_standard_lfp`, with the rationale written directly into the JSON output: "Hardware HPF is 300 Hz. Sub-cutoff amplitude and phase are distorted at acquisition."

The audit report also embeds a fixed `interpretation_guardrail`: residual low-frequency power remaining after a high hardware HPF is **not** recovered LFP and must not be relabeled as LFP. This guardrail targets a tempting pitfall—even after a 300 Hz high-pass filter, integrated power in the 1–4 Hz band is still a non-zero number and may even differ between drug and baseline phases. That numerical difference may be real (reflecting some mixture of filter bleed-through, aliasing, and common-mode fluctuations), but calling it delta power is invalid.

At the configuration level, `lfp.max_hardware_hpf_hz: 5.0` and `enforce_eligibility: true` in `default.yaml` enforce the same boundary, and comments in `maxwell_pharmacology.yaml` explicitly warn against relaxing this threshold just to force LFP execution. Chapter 21 details the full behavior of this eligibility gate, the eligibility report it generates, and the sole legitimate use of `enforce_eligibility: false` (producing outputs explicitly labeled as residual spectral audits).

**This must be decided by the experimenter—and before acquisition begins.** If the scientific question requires LFP, the hardware high-pass filter must be configured for low-frequency passband recording at acquisition time; no post-hoc remedy exists during analysis.

## 5.5 Audit First, Process Second

The audit script reads the H5 file directly without creating caches, decompressing the full dataset, or writing intermediate binaries:

```bash
python scripts/audit_maxwell_recording.py RECORDING.h5 \
  --output-dir DERIVATIVES/audit

# With spectral inspection: sample one start time from each phase (standard projects can also run `mea doctor --dir ./my_study` directly)
python scripts/audit_maxwell_recording.py RECORDING.h5 \
  --times-s BASELINE_START,DRUG_START,WASHOUT_START \
  --segment-seconds 4 --output-dir DERIVATIVES/audit
```

The mechanics of the spectral audit determine what questions its numbers can answer. At each start time, the script reads a segment across all routed channels (MaxOne HDF5 chunks span all channels, so reading all channels at once is faster than selective channel reads), computes the cross-channel median as a common-mode reference, selects 32 evenly spaced channels, subtracts each channel's temporal median and the zero-meaned common-mode trace, and applies Welch's method (Hann window, `nperseg = min(65536, N)`, 50% overlap, `detrend="constant"`, density scaling). It then takes the median PSD across channels and integrates it trapezoidally across ten predefined frequency bands. Any `--segment-seconds` shorter than 2048 samples immediately raises an error, because too short a window cannot provide usable frequency resolution.

The rationale for auditing first is purely practical: the AP binary written by the `prepare` stage is an uncompressed `n_channels × n_frames × 2 bytes` file—on the order of 200 GB for a 700-channel, two-hour recording. Before committing that disk space and several hours of compute, spend two minutes confirming that the sampling rate, channel count, `spike_only`, and `hardware_hpf_hz` match your expectations. The audit script also lists all dataset paths (`datasets`) and candidates that appear to be continuous streams (paths ending in `/raw`, `/sig`, or `/lfp`).

> **Why not convert ADC counts to µV on load?**  
> Because conversion is merely multiplication by a constant, not a single decision in the pipeline changes (robust z-scores, fractional thresholds, and MAD-normalized criteria are all scale-invariant), yielding zero benefit—at the cost of disguising an unverified header field as a calibrated physical measurement. If a file's `lsb` is missing, zero, or redefined by the vendor, every µV column in the table becomes silently wrong, and no downstream step can catch it precisely because every downstream check is scale-invariant. Only after the LSB is independently verified does `array-waveform-map` label outputs as `uV`, recording `lsb_uv` alongside the unit in the output artifact.

---

# 6 Protocol Tables, Half-Open Intervals, and Experimental Units

## 6.1 From Protocol YAML to recordings.csv / events.csv

The pipeline accepts two ways of generating metadata tables, with different levels of reliability.

The first is filename parsing. `maxone_mea.cli inventory` invokes `events.py` and segments the recording according to `filename_semantics: initial_condition_transition_minutes`: the first condition token starts at 0 s, the minute number following each token marks **the end of that phase and the start of the next**, and the final minute number marks the scheduled end of the recording. Thus `VEH_18_DRUG_37_VEH_60` parses into VEH `[0, 1080)`, DRUG `[1080, 2220)`, and VEH `[2220, 3600)`. Phase roles are not identified by hardcoded medium names: any token listed in `condition_concentrations_nM` is classified as a drug phase `drug_<X>`, the first non-drug condition is `baseline_<X>`, and any return to a non-drug condition after a drug phase is `washout_after_<X>`. The trade-off is that `condition_concentrations_nM` must be complete—omit a single drug token, and it will be misclassified as baseline or washout.

This pathway also searches the same directory for PNG annotations by globbing on the first 13 characters of the H5 filename and scoring candidates. The primary ranking criterion is the **discrepancy between the annotated endpoint and the actual recording duration**; only secondarily does it consider the number of recognized labels. Why prioritize the endpoint? Because under a "most labels win" rule, a recording that terminated early could easily borrow a neighboring full-length PNG annotation, tacking more than ten phantom minutes onto the final phase. All anomalies are written to `event_parse_warnings.csv`: unlabeled terminal intervals, non-increasing endpoints, and duration mismatches exceeding `duration_tolerance_s` (default 90 s). When annotations stop short of the recording's end, an explicit `UNLABELED` / `MISSING_TERMINAL_INTERVAL` phase row is appended rather than silently truncating the final segment.

The second—and the one that should be used for formal analysis—is a reviewed `experiment_sheet.xlsx` generated via `mea init` (see `README.md`), or a manually reviewed protocol YAML:

```bash
python scripts/make_protocol_tables.py PROTOCOL.yaml \
  --output-dir DERIVATIVES/metadata
```

```
DERIVATIVES/metadata/
├── recordings.csv                 # recording_id, recording_path, experimental_unit_id, subject_id, group
├── events.csv                     # One row per phase: phase/condition/concentration_nM/start_s/stop_s
└── protocol_table_manifest.json   # duration_s, protocol_stop_s, duration_difference_s
```

This script enforces three guarantees that filename parsing cannot provide. First, it requires adjacent phases to be **strictly contiguous**: if `abs(start_s - previous_stop) > 1e-6`, it exits and reports the expected `start_s`. Second, it enforces `stop_s > start_s`. Most importantly, it opens the H5 file to read the true recording duration and reconciles the final phase's `stop_s` against it, refusing to write the tables if the difference exceeds `duration_tolerance_s` (1.0 s in the example protocol) unless `--allow-duration-mismatch` is explicitly passed. Hand-written CSVs bypass this reconciliation entirely.

**These must be decided by the experimenter**: whether the true phase boundary corresponds to valve switching or drug arrival at the tissue (the two differ by the perfusion dead-volume delay), what value to enter for `uncertainty_s`, the exact concentration values, and whether `confirm_status` is `draft` or `confirmed`. The pipeline guarantees consistent propagation of these fields, not their biological accuracy.

## 6.2 Why Intervals Are Half-Open [start, stop)

`[start, stop)` is not a stylistic preference; it is a single invariant enforced consistently across the codebase:

| Location | Code |
| --- | --- |
| `intervals.mask_times_to_intervals` | `(times_s >= start_s) & (times_s < stop_s)` |
| `vendor_spikes._assign_conditions` | `searchsorted(starts, t, side="right") - 1`, then `times_s < stops` |
| `vendor_spikes.export_vendor_spikes` | `frames >= raw_frame_start` and `frames < raw_frame_stop_exclusive` |
| `contracts.validate_analysis_contracts` | Overlap criterion is strict inequality: `start_s[1:] < stop_s[:-1]` |
| `lfp.bands` | Config comments specify half-open `[low, high)` Hz |

What happens if closed intervals are used instead? Any spike landing exactly on a boundary sample satisfies both phases simultaneously and is double-counted. At 20 kHz across two transitions, that might only be a handful of spikes and sound negligible; the deeper failure lies in the denominator: the sum of `valid_duration_s` across phases exceeds the total recording duration, breaking additivity. Conversely, leaving gaps—for example writing `stop_s` as `1199.99995` to "avoid overlap"—causes boundary samples to vanish silently, lowering total counts with no column recording the loss.

Precisely because overlap validation uses strict inequality, `stop_s == next start_s` is **both valid and the only correct specification**. Artificially introducing a gap fails the contiguity check in `make_protocol_tables.py` while silently dropping data downstream.

## 6.3 Event Windows Must Lie Within the Recording

The `start_s` and `stop_s` values in `events.csv` are **declared** endpoints derived from the experimental plan rather than the file itself. Discrepancies are routine: a recording planned for 120 minutes may stop at 115 minutes due to a full disk, operator intervention, or acquisition software crash.

Both `vendor_spikes.py` and `features.py` now clip every event window to `[0, duration]` before passing any window length into a rate denominator, and record all intermediate durations in the outputs:

| Column | Meaning |
| --- | --- |
| `declared_duration_s` | Protocol-declared window length prior to clipping |
| `in_recording_duration_s` | Window length after clipping to the actual recording duration |
| `event_outside_recording` | `in_recording_duration_s <= 0`, i.e., the phase lies entirely outside the recording |
| `valid_duration_s` | Observable clean seconds remaining after subtracting `bad_intervals` |
| `excluded_duration_s` | Difference between the two (`features.py` side) |

The denominator of `firing_rate_hz` is `valid_duration_s`, guarded by `np.divide(..., where=valid_duration_s > 0)` so that a zero denominator yields `NaN` rather than 0.0. On the summary side, the pipeline records `event_windows_clipped_to_recording`, `n_events_outside_recording`, and `event_truncated_total_s` (total truncated seconds).

Partial overhang is equally dangerous. Consider a washout phase declared as `[1200, 1800)` on a recording that ends at 1500 s: an unclipped denominator is 600 s when only 300 s were actually observed, systematically underestimating firing rate by a factor of two. This bias pushes directly against expected washout recovery—you observe an apparently unrecovered washout and conclude that the drug effect is irreversible, when the recording simply ended early.

One caveat must be stated candidly: if `sorting_duration_s` is `None` in `features.unit_condition_features`, the function falls back to `events["stop_s"].max()` as the duration, in which case **truncation cannot be detected** because the "recording duration" is defined by the declared endpoints themselves. The docstring explicitly instructs callers who know the true duration to pass it explicitly.

**This must be decided by the experimenter**: whether a phase extending beyond the recording should be dropped, shortened, or retained as NaN and documented in the Methods. The pipeline's job is simply not to lie.

> **Why can't 0 Hz simply be treated as "complete inhibition"?**  
> Because 0 Hz is a valid, biologically meaningful **measurement**, whereas a window outside the recording means **no measurement was made at all**. Writing the latter as the former causes every downstream step to treat it as the strongest possible effect: group means are pulled down, log2FC hits `rate_floor_hz`, and `response_patterns` classifies it as a fully responsive unit. Worse still, it trips no QC check—the denominator is positive, the value is finite, and the format is valid. A pure bookkeeping error thus masquerades as the cleanest pharmacological result in the dataset. NaN is explicitly excluded or flagged in downstream statistics; 0 Hz is not.

## 6.4 Experimental Units: What Counts as an Independent Sample

`contracts.py` designates `experimental_unit_id` as mandatory, and the docstring of `validate_analysis_contracts` states the reason directly: treating electrodes, sorted units, or repeated recordings as independent biological replicates is the primary source of false precision in MEA studies. With a thousand channels on a single chip, counting each channel as an independent *n* makes virtually any between-group difference statistically significant.

Around this principle, the validator enforces hierarchical consistency constraints: each `experimental_unit_id` must map to a single `subject_id` and a single `group`, and each `subject_id` to a single `group`, with violations flagged as errors. If `subject_id` is missing, it is copied from `experimental_unit_id`; if `group` is missing, it is assigned `"all"`, with each emitting a warning—these warnings are not ignorable noise, because they signal that your grouping metadata never actually entered the tables.

`group.py` applies this hierarchy to statistical inference. Under `inference_unit: auto`, if any subject contributes more than one experimental unit, the inference unit automatically escalates to `subject_id`; otherwise `experimental_unit_id` is used. The chosen level is recorded in the `inference_unit_type` column, and the sample size in `n_inference_units`. `minimum_n_for_test: 6` sets the minimum *n* required for hypothesis testing; below this threshold, only descriptive statistics are reported. The validation report also embeds a hardcoded `replicate_warning`: "Inferential replication uses experimental_unit_id, never electrodes or sorted units."

**This must be decided by the experimenter**: whether two slices from the same animal can be treated as independent. They share genotype, housing history, time of sacrifice, and dissection handling, and in most designs are not independent; the pipeline gives you `subject_id` to encode that hierarchy and emits a warning whenever a single subject spans multiple experimental units, but it cannot determine on your behalf which level is the true unit of randomization.

## 6.5 What Contract Validation Catches

```bash
axonflow validate \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --output-dir DERIVATIVES/validation
```

| Severity | Trigger Condition |
| --- | --- |
| error | Missing required columns: `recording_id` / `recording_path` / `experimental_unit_id` in `recordings`; `recording_id` / `event_id` / `start_s` / `stop_s` / `condition` in `events` |
| error | Duplicate `recording_id`; duplicate `(recording_id, event_id)`; empty `experimental_unit_id` |
| error | `recording_path` file does not exist (when `require_source_files=True`); `events` references an unknown `recording_id` |
| error | Non-finite `start_s`/`stop_s`, `start_s < 0`, `stop_s <= start_s`; overlapping intervals within the same recording |
| error | A single `experimental_unit_id` maps to multiple `subject_id` or `group` values |
| error | One or more recordings have no associated events |
| warning | Missing `subject_id` or `group` (copied from `experimental_unit_id` and assigned `"all"`, respectively); or a single `subject_id` mapping to multiple `group` values (permitted only for intentional isogenic-donor / split-region paired designs) |
| warning | At least one subject contributes multiple experimental units (signaling that inference should aggregate to `subject_id`) |

Missing-column checks short-circuit: as soon as any required column is absent, the validator returns immediately without running subsequent checks, so you must re-run validation after fixing missing columns to uncover any remaining issues. The validator also writes normalized tables—`recordings_validated.csv` with `recording_path` resolved to absolute paths, and `events_validated.csv` with missing `phase` values backfilled from `condition`—and downstream stages should consume these validated tables rather than the raw inputs.

There are two things `validate` does **not** do. First, it does not open H5 files and therefore **does not verify that event windows fall within the recording duration**; that protection is jointly provided by the re-entry rules in Chapter 3 and Section 27.3, duration reconciliation in `mea init` / `make_protocol_tables.py`, and the runtime clipping described in Section 6.3. Second, it does not check for gaps between phases—overlaps are errors, whereas leaving a 30-second gap between two phases passes validation; strict contiguity is enforced only by `make_protocol_tables.py` and Excel protocol compilation. Writing `events.csv` by hand bypasses both safeguards at once.

---

# 7 Channel QC: First Deciding What Can Still Be Observed

## 7.1 Sampled Windows Rather Than the Full Recording

`compute_sampled_qc` does not read the entire recording; instead, it inspects a set of short windows. The selection rule in `choose_qc_chunks` works as follows: if total duration does not exceed `chunk_duration_s`, a single chunk is taken; otherwise, `n_uniform_chunks` evenly spaced center points are chosen across `[margin, duration - margin]` (where `margin` is half a chunk duration), and `margin` is subtracted from each to obtain chunk start times. If `include_condition_midpoints` is true and an events table is provided, the midpoint of every event is added as well. Finally, all start times are clipped to `[0, duration - chunk]` and deduplicated to 6 decimal places.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `chunk_duration_s` | 0.5 | Duration of each chunk in seconds |
| `n_uniform_chunks` | 12 | Number of uniformly spaced chunks |
| `include_condition_midpoints` | true | Additionally sample one chunk at the midpoint of every event |

Consider a two-hour, three-phase recording: 12 × 0.5 = 6 s of uniform sampling plus 3 phase midpoints totals 7.5 s, or roughly 0.1% of the recording. Why is that sufficient? Because channel-level "dead, noisy, or flat" states are **hardware properties** that remain highly stable over time—a channel with a bad solder joint does not miraculously heal at minute 47. Meanwhile, computing full-duration per-channel quantiles across 700–1,000 channels × 144 million samples per channel is computationally prohibitive; even within chunks, `_channel_metrics` computes p01/p99 on deterministically decimated `traces_f[::10]` because the memory cost of sorting every sample is unacceptable.

The trade-off is recorded explicitly rather than left to memory. `channel_qc` includes a `qc_scope` column fixed to `sampled_chunks`; `qc_summary.json` carries `scope_warning: "Sampled QC only; run full artifact scan before production sorting"`, together with two distinct coverage metrics: `sampled_duration_s` is the duration of the **union** of sampled chunks, whereas `sampled_chunk_seconds_total` is the raw sum of chunk durations. When the two differ, some chunks overlapped (on short recordings, event midpoints and uniform grid points can collide), meaning actual temporal coverage is smaller than the raw sum implies.

The event-midpoint chunks deserve special note: under purely uniform sampling, a channel that only malfunctions during drug perfusion could easily slip between sampled windows. Including the midpoint of every phase ensures that each experimental condition is inspected at least once.

## 7.2 Robust Statistics and Three Exclusion Categories

Within each chunk, `_channel_metrics` computes for every channel: the temporal median `median_count`; background noise `mad_sigma_count` and `rms_hpf_count` estimated after zero-phase `300 Hz` high-pass filtering (preventing physiological slow-wave LFP in 1 Hz wideband recordings from distorting the AP noise baseline), while retaining the unfiltered wideband `rms_count`; decimated quantiles `p01_count` / `p99_count`; and `flat_fraction`, the proportion of consecutive samples that are strictly identical (`mean(diff(traces, axis=0) == 0)`). Aggregation across chunks uses the **median** rather than the mean: a single chunk happening to land on a transient artifact should not alter the verdict for the entire channel.

Exclusion criteria are built on `robust_z(log1p(rms_hpf_count))`—applying `log1p` first, followed by a robust z-score centered on the median and scaled by 1.4826 × MAD.

| Label | Criterion | Config Key / Metric | Default |
| --- | --- | --- | --- |
| `noisy` | Elevated RMS accompanied by elevated background MAD, or background MAD alone reaching the exclusion threshold | RMS robust z, MAD ratio | z > 6 and ratio ≥ 1.5, or ratio ≥ 4 |
| `dead` | Abnormally low RMS, or non-zero background MAD markedly depressed | RMS robust z, MAD ratio | z < −6 or 0 < ratio ≤ 0.25 |
| `flat` | `flat_fraction >` | `flat_fraction_max` | 0.98 |

First, why apply `log1p`? Across channels, RMS is heavily right-skewed; computing z-scores directly leaves the upper tail sparse and compresses the lower tail together, making the `dead` threshold practically unreachable while flagging `noisy` channels indiscriminately. Taking the logarithm transforms the distribution into a roughly symmetric shape so that upper and lower thresholds have comparable stringency.

Second, why use ±6 instead of the familiar ±3? This step is **outlier rejection**, not a quality bar. On an HD-MEA, healthy channel RMS naturally spans an order of magnitude, so ±3 would misclassify many healthy, quiet channels as `dead`. Yet "quiet" may itself be the result of pharmacological inhibition—discarding quiet channels during QC deletes the answer before measurement even begins, and does so in a direction correlated with the independent variable: more channels are quiet under drug, so more get wrongly dropped. Channel QC has one job only: removing unambiguous hardware failures. Every biological judgment requiring a control comparison belongs downstream where a baseline exists.

The same logic applies to `flat_fraction_max: 0.98`. Genuine 10-bit recordings exhibit many identical consecutive samples on quiet channels; setting the cutoff to 0.5 would discard healthy electrodes wholesale, whereas 0.98 targets only channels that are virtually stuck.

Multiple exclusion reasons are recorded simultaneously: `qc_label` joins them with `+` (e.g., `dead+flat`), `exclusion_reason` joins them with `;`, and `is_good` is defined as `qc_label == "good"`. Next, geometric coordinates are joined via a left join onto `recording_channel_table` by `channel_id` with `validate="one_to_one"`; any NaN `electrode_id` raises "Some recording channels could not be joined to the extractor mapping". The `geometry_available` column truthfully records whether the extractor supplied coordinates—when unavailable, `x_um`/`y_um` remain NaN rather than fabricated zeros.

The background MAD ratio uses the median MAD across valid reference channels as its denominator, excluding zero-MAD, flat, and saturated channels from the reference set. When elevated RMS lacks corroborating background noise, or when the MAD ratio reaches 2× without yet crossing the exclusion threshold, inspect `noise_review` and the raw traces. In `qc_summary.json`, `sampled_fraction` gives the deduplicated union of sampled windows as a fraction of the full recording. `channel_id` identifies the amplifier channel, while `electrode_id` identifies the physical electrode in the acquisition mapping (left empty when not provided by the device).

## 7.3 Saturation Detection and ADC Rails

The fourth label, `saturated`, operates by an entirely different mechanism from the first three: it is not a statistical criterion, but a hardware-bound check. Defined as `saturation_fraction = mean((traces <= adc_min) | (traces >= adc_max))`, it is evaluated on the **raw integer** traces rather than a float32 copy—testing directly whether samples hit the limits of the ADC dynamic range.

| Config Key | `default.yaml` | `maxwell_pharmacology.yaml` |
| --- | --- | --- |
| `qc.adc_min_count` | `null` | 0 |
| `qc.adc_max_count` | `null` | 1023 |
| `qc.saturation_fraction_max` | 0.0001 | Inherited |

Here `null` means **detection disabled**: whenever `adc_min` or `adc_max` is `None`, `_channel_metrics` returns an all-zero `saturation_fraction`, so no channel is flagged as `saturated`. Crucially, the `qc` stage **does not raise an error** in this situation; it simply writes `saturation_detection_enabled: false` into `qc_summary.json`. This differs from `scan-artifacts`, which refuses to run under the same setting. Section 8.4 explains why the two stages handle this differently: during channel QC, saturation is only one of four labels, so disabling it still leaves three active criteria; in hard masking, saturation is the default sole trigger, so disabling it leaves the entire mask empty.

`saturation_fraction_max: 0.0001` is one part in ten thousand. A 0.5 s × 20 kHz chunk contains 10,000 samples, so one part in ten thousand equals **a single sample**. In other words, hitting the rail even once inside the sampled windows disqualifies the channel. Why so strict? Because rail contact means the amplifier has entered its nonlinear regime, where the recorded waveform no longer reflects the true input shape—and shape is the sole feature a spike sorter relies on. A channel that clips even intermittently consistently generates distorted templates that look like real units, achieve respectable SNR, pass ISI checks, and enter your results as "neurons."

**This must be decided by the experimenter**: the true ADC rail limits for your specific chip and `dtype`. Errors in either direction are costly—setting the range too narrow flags legitimate large-amplitude signals as saturated and discards healthy channels en masse, whereas setting it too wide silently disables detection. The proper procedure is to verify the limits against the `raw` dataset's `dtype` in the H5 file and the manufacturer's documentation rather than blindly copying 0/1023; the 0/1023 bounds in `maxwell_pharmacology.yaml` correspond to MaxOne's 10-bit ADC and need not hold for another hardware generation.

## 7.4 Channel QC Does Not Mark Time Intervals

`is_good` is a channel-level Boolean spanning the entire recording. It answers the question "can this electrode be observed at all?"—it does **not** answer "when can it be observed?" These two questions are orthogonal and equally indispensable, and conflating them produces an especially elusive class of error.

Consider a concrete scenario: an air bubble enters the perfusion line, causing forty channels to saturate repeatedly for three minutes. Over a two-hour recording, the twelve uniform QC chunks are very likely to miss those three minutes altogether; even if one chunk happens to land inside them, cross-chunk aggregation takes the **median**—a single chunk with `saturation_fraction = 1.0` cannot budge the median of twelve chunks. Consequently, all forty channels pass as `good`, and those three minutes of artifact flow untouched into the spike sorter and rate denominators. Nothing looks amiss in the QC report because channel QC was never designed to monitor that window. This is precisely why the full-duration scan in Chapter 8 is not an optional add-on, but a mandatory second line of defense: channel QC defines the **set of valid channels**, while artifact scanning defines the **set of valid times**.

`is_good` is consumed by three downstream stages, each equipped with its own fail-fast guard. `scan-artifacts` draws its scan subset exclusively from `is_good` channels, raising "No QC-passing channels available for artifact scanning" if none pass. `prepare` uses it to select channels and raises "No QC-passing channels match the recording channel IDs" if there is no overlap with the recording's channel IDs. `vendor-mua` uses it to tag every spike with `channel_is_good` and treats the set of good channels as the complete channel universe (`analysis_channels`) for rate tables so that zero-count channel × condition combinations are preserved—dropping zero-count combinations would condition the MUA mean on "having activity," systematically inflating rate estimates under inhibited conditions.

The final guard merits special emphasis because it prevents a completely silent failure. The `channel_id` column in `channel_qc` originates from the SpikeInterface extractor, whereas the `channel` field in the H5 `spikes` dataset follows a separate numbering scheme; if the QC table was indexed by electrode ID instead, the two ID sets may be **completely disjoint**. A naive `.map(good).fillna(False)` would mark every single spike as belonging to a bad channel, collapsing all condition firing rates to 0 Hz—and a "valid" 0 Hz at that, since denominators remain positive and never turn into NaN. The code therefore raises a `ValueError` immediately on an empty intersection, printing five sample IDs from each side so the namespace mismatch is immediately obvious; partial mismatches are exposed through `qc_channel_match_fraction` in the summary.

> **Why is a channel-ID mismatch far more dangerous than a crash?**  
> Because `.map(...).fillna(False)` does not produce missing values—it yields a complete, well-formatted table in which every number is finite: every spike is flagged as a bad channel, every condition's rate becomes 0.0 Hz, and division succeeds cleanly because every denominator is positive. You end up with "complete drug inhibition with no washout recovery"—the single most plausible-looking outcome in a pharmacology experiment—solely because the QC table used electrode IDs while the spike stream used channel IDs. `export_vendor_spikes` therefore treats an empty intersection as a fatal error and prints sample IDs from both sides—trading one immediate halt for avoiding an invisible false result.

---

# 8 Full-Duration Artifact Scanning and Hard Masking

## 8.1 Candidate Bins and Hard Masks Are Two Different Things

Saturation scanning covers every QC-passing electrode across the full timeline. Synchronous voltage and common-mode metrics separately sample a spatially ordered subset of up to 96 channels by default, and the summary reports the exact number of scanned channels for each. Per-channel RMS is also evaluated across the entire recording: for each read chunk, the zero-meaned RMS is compared against that channel's median RMS from sampled QC. By default, windows reaching 3× or falling to 1/3 of that baseline enter the candidate table tagged as `channel_noise_review` with their start/stop times and ratios, allowing inspection of late-onset noise shifts or firing-state changes.

The scanner reads the recording in chunks of `scan_chunk_duration_s` (5 s), computes three per-sample metrics within each chunk, and takes their maxima within bins of `metric_bin_s` (0.01 s):

| reason | What It Measures | Criterion | Default Threshold |
| --- | --- | --- | --- |
| `cross_channel_voltage` | **Fraction** of channels exceeding the voltage threshold at the same sample | `≥ channel_occupancy_threshold` | 0.25 (threshold `voltage_threshold_sigma` = 10σ) |
| `common_median` | Amplitude of the cross-channel median relative to reference noise | `≥ common_median_threshold_sigma` | 12 |
| `saturation` | Fraction of channels hitting the ADC rails | `≥ saturation_occupancy_threshold` | 0.10 |

The voltage threshold scales noise using each channel's background MAD, while the common-mode threshold normalizes by the estimated standard deviation of the cross-channel median. Whenever a single electrode remains pinned to a rail continuously for at least `local_saturation_min_s` (default 5 ms), its exact start and stop times and `channel_id` are saved; chunk boundaries do not truncate continuous durations. For array-wide synchronous saturation and perfusion-transition buffers, `channel_id` is left empty. `rail_duration_s_by_channel` records the total seconds each electrode spent on the rail, including brief rail contacts shorter than the hard-mask duration threshold.

However, only reasons listed in `hard_mask_candidate_reasons` (default `[saturation, flat_top_clipping]`) propagate into `bad_intervals.parquet`. In addition, when the default `closed_loop_channel_demotion: true` is enabled, the full-duration scan automatically demotes individual faulty electrodes whose local saturation exceeds the limit (default `>0.5%`) or whose high-pass noise drift exceeds the limit (default `>25%` of windows), writing out `channel_qc_effective.parquet` so that single-channel failures do not erase shared clean recording time across the whole slice. `candidate_requires_hard_mask` performs a set intersection: each bin's `reason` is a `;`-delimited string of triggers, and if any one of them is a hard-mask reason, the entire bin enters the mask.

```bash
# Recommended: use the high-level precheck command (automatically runs QC + closed-loop artifact demotion + drift diagnostics + MUA + compliant LFP)
mea precheck ./my_study

# Or invoke the low-level stage driver directly
python -m maxone_mea.bundled_workflows.run_mea_pipeline ... --stages qc,scan-artifacts
```

```
DERIVATIVES/recordings/<RECORDING_ID>/artifacts/
├── artifact_candidate_bins.parquet   # All triggered bins + continuous diagnostic metrics
├── bad_intervals.parquet             # Hard-mask reasons + condition transition buffers only (consumed downstream)
├── channel_qc_effective.parquet      # Effective channel QC table after two-stage closed-loop demotion
├── artifact_scan_summary.json        # n_candidate_bins / bad_fraction / closed_loop_demotion …
└── run_manifest.json
```

## 8.2 Synchronous Events May Be Biological Network Bursts

This is the most important policy in the pipeline—and the easiest one for "automatic cleaning" to violate.

Cross-channel synchrony, large amplitude, and brief duration—that is the exact signature of a **network burst**. Consequently, `cross_channel_voltage` (25% of channels simultaneously exceeding 10σ) and `common_median` (common-mode median exceeding 12σ) are guaranteed to trigger on genuine population bursts. Masking them out by default does not clean noise; it systematically excises the strongest biological signal in the recording.

Worse still, this excision is **asymmetric**. Bursts are more frequent during baseline and fewer during drug-induced suppression, so substantially more time is masked out from baseline than from the drug phase. Because `valid_duration_s` serves as the rate denominator, shrinking the baseline denominator inflates the baseline rate while leaving the drug phase nearly unaffected—artificially exaggerating the apparent drug effect. This is not random noise; it is a systematic bias aligned with the independent variable, indistinguishable by any statistical test because it looks identical to a real effect.

By default, therefore, only `saturation` and `flat_top_clipping` (digital rail contact and analog front-end clipping) enter the hard mask: both are verifiable nonlinear hardware failures, as physiological neuronal activity does not pin an amplifier to a constant plateau. The comment in `default.yaml` states this plainly: "Synchronous events may be biological network bursts. Only verified hard failures are blanked; review candidate bins before expanding this list."

The second category entering `bad_intervals` consists of condition-transition buffers, which are not **detected** from the signal but derived from the **reviewed events table**. When `include_condition_transitions: true`, each non-zero `events["start_s"]` generates an interval `[boundary − transition_exclude_before_s, boundary + transition_exclude_after_s)` with `reason` set to `condition_transition` and `source` set to `events_table`. Note that it **straddles the boundary**, trimming the tail of the preceding phase and the onset of the following phase.

| Config | `default.yaml` | `maxwell_pharmacology.yaml` |
| --- | --- | --- |
| `events.transition_exclude_before_s` | 1.0 | 10.0 |
| `events.transition_exclude_after_s` | 1.0 | 60.0 |

**This must be decided by the experimenter**: whether 60 s is sufficient depends on your perfusion system's dead volume, flow rate, and bath-exchange time constant. This number should come from your own perfusion calibration (e.g., measuring arrival kinetics with a dye or conductivity step), not copied verbatim from a config file. Set it too short, and the concentration-ramp transient is analyzed as steady-state drug exposure; set it too long, and you throw away 70 s of real data at every boundary—precisely where pharmacological onset is fastest.

If you have independent evidence that a class of synchronous events is artifactual (for instance, time-locked to a stimulator log), expanding `hard_mask_candidate_reasons` is an **explicit** action: it is declared in the configuration, logged into output artifacts by `write_run_manifest`, and recorded under `hard_mask_candidate_reasons` in `artifact_scan_summary.json`. Reviewers can inspect exactly what you masked, which is fundamentally different from silent default deletion.

## 8.3 How Masks Propagate Downstream

Intervals entering the mask first pass through `merge_intervals`: sorted by start time, any interval satisfying `row.start_s <= current.stop_s + merge_gap_s` (default 0.05 s) is merged, with `reason` and `source` combined as sorted, deduplicated `;`-joined unions. The result is clipped to `[0, duration]`, zero-length intervals are dropped, sequential IDs starting at `bad_interval_000001` are assigned, and a `duration_s` column is added. Padding is **asymmetric**—`pad_before_s: 0.01` and `pad_after_s: 0.02`—because artifact tails (amplifier recovery and filter ringing) last longer than their leading edges.

Single-electrode MUA and per-channel LFP band power apply both channel-specific and array-wide masks. Population MUA, array-level spectra, SUA spike sorting, and network statistics use the time intervals jointly observable across channels. Overlapping masked intervals are subtracted as their union.

| Consumer | How It Uses the Mask | What Happens Without It |
| --- | --- | --- |
| `vendor-mua` | Tags each spike with `time_is_good`; computes each event denominator as clean seconds after `subtract_bad_intervals`; 1 s binned `network_rate` also uses per-bin valid duration | Artifact threshold crossings inflate the numerator while the denominator remains the nominal window length, artificially elevating firing rates |
| `prepare` | Zeroes out masked intervals via `silence_periods(mode="zeros")` | Artifacts enter the spike sorter, generating spurious units and contaminating true unit templates |
| `unit-features` | Splits each unit × event into clean sub-intervals and computes ISI metrics strictly **within each sub-interval** | ISIs spanning masked gaps create spurious long intervals that corrupt CV, CV2, and burst fractions |

The **operation order** in `prepare` matters greatly, as explicitly documented in code comments. `unsigned_to_signed` subtracts 32768, whereas MaxOne 10-bit traces sit around a few hundred counts. If masked periods were zeroed before `center` (median-centering to int16), every mask boundary would become an artificial ~32,000-count step discontinuity, which Kilosort's internal high-pass filter would convert into a synchronous transient across every channel—meaning your attempt to remove an artifact would fabricate an even cleaner, more "event-like" artifact in its place.

`excluded_duration_s = in_recording_duration_s − valid_duration_s` lets you inspect at any time how much duration was excised from each phase. An unusually large value often indicates that transition buffers overlapped with genuine artifacts and warrants inspecting `artifact_candidate_bins.parquet`. Finally, recall the caveat from Section 5.2: vendor spikes live on the frame-number timeline whereas masks live on the stored-sample timeline, so `export_vendor_spikes` refuses to apply masks whenever frame-drop offset exceeds 5 ms.

## 8.4 Why the Default Configuration Intentionally Raises an Error

Here is a deliberate fact: `default.yaml` specifies both `hard_mask_candidate_reasons: [saturation, flat_top_clipping]` and `adc_min_count: null` / `adc_max_count: null`. Running `scan-artifacts` directly with this default raises a `ValueError` whose message lays out two explicit paths forward.

This is **by design**. Each setting makes sense in isolation: ADC rails depend on hardware and `dtype`, so a generic default should never guess them; meanwhile, saturation is the one criterion safe enough to blank automatically. Taken together, however, they would form a silent trap—the detector would never trigger, the hard mask would contain only condition-transition buffers, yet `bad_intervals.parquet` would still be written, `n_bad_intervals` would be non-zero, and every stage would exit cleanly.

> **Why is a silent empty mask far more dangerous than a crash?**  
> Because it exhibits no symptoms. The pipeline raises no errors, all outputs are present, and `bad_fraction` is near zero, looking exactly like "a very clean recording"—which is precisely what you hoped to see, so you never investigate. In reality, saturated intervals flow straight into the `prepare` binary and Kilosort, producing false threshold crossings during clipping (sorted into phantom "units" or corrupting real unit templates) while remaining in the `valid_duration_s` denominator. Numerators are inflated by artifacts while denominators stay unreduced, corrupting firing rates; clipped waveforms distort cell-type classification—all without a single red flag. A hard error costs you five minutes; a silent empty mask waits weeks until a reviewer asks "how did you handle saturation?" before you discover you never did.

So that this state never depends on memory, both `artifact_scan_summary.json` and `qc_summary.json` record a `saturation_detection_enabled` field directly in the output artifacts. The former also reports separate counts for `n_candidate_bins` and `n_hard_mask_candidate_bins`, alongside a fixed `candidate_policy` string.

There are only two ways forward, and both require an explicit decision:

1. Configure the **verified** ADC rails for your hardware. This is what `maxwell_pharmacology.yaml` does, specifying `adc_min_count: 0` and `adc_max_count: 1023` in both the `qc` and `artifact_scan` sections.
2. Remove `saturation` from `hard_mask_candidate_reasons`, explicitly accepting a mask containing only condition-transition buffers—and document in the Methods that saturation masking was not performed for this recording.

Regarding configuration inheritance, three behaviors are worth knowing. First, relative paths in `extends: default.yaml` are resolved relative to the **child configuration's directory**, which is why `maxwell_pharmacology.yaml` can reference the base filename directly. Second, `_deep_merge` merges recursively when both sides are dictionaries and replaces values wholesale otherwise—meaning overriding a list (such as `hard_mask_candidate_reasons`) **replaces the entire list rather than appending to it**, so every item you want to keep must be listed explicitly.

Third is a **known limitation that you must be aware of**: configuration merging does not validate key names. A misspelled key is silently merged in as a new key. Writing `adc_max_counts: 1023` triggers no warning, leaving `adc_max_count` at `null` until you hit the `ValueError` described at the start of this section—in that case you are lucky, because fail-loud behavior turns a typo into an immediate halt rather than an invisible erroneous result. For parameters without fail-loud guards (such as a numeric threshold), the exact same typo quietly leaves the default value in force. Spending thirty seconds after any configuration edit to read back the resolved configuration written to the run manifest is currently the only reliable safeguard.
