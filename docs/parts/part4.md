# 9 Vendor MUA: Electrode-Level Activity

## 9.1 What Questions Threshold Crossings Answer

During acquisition, MaxLab performs one online operation: it places a threshold on the real-time signal of each routed electrode and writes a record to `/data_store/data0000/spikes` in the H5 file on every negative-going crossing. This stream contains a frame number, a channel number, and an amplitude. It answers a very specific question—**on which electrode, at which frame, a deflection exceeding threshold occurred**. It does not answer "which neuron produced this deflection," because the online detector has never performed template matching, refractory-period checking, or spatial clustering.

The `vendor-mua` stage (`export_vendor_spikes` in `vendor_spikes.py`) converts this stream into four outputs:

```
DERIVATIVES/recordings/<RECORDING_ID>/vendor_mua/
├── vendor_mua_spikes.parquet            # One row per crossing, with condition/event_id/mask flags
├── vendor_mua_condition_rates.parquet   # Electrode × event-window counts and firing rates
├── vendor_population_rate_1s.parquet    # 1 s binned population firing rate
├── vendor_mua_summary.json
└── run_manifest.json
```

Running this step on its own is worthwhile because its computational cost is orders of magnitude lower than spike sorting: it requires no GPU, writes no hundreds of gigabytes of intermediate binaries, and depends on no sorter version. Before you even settle on sorting parameters, MUA can tell you whether "this slice quieted down overall during drug application." It also provides independent corroboration orthogonal to sorting: if SUA and MUA firing-rate changes move in opposite directions, the discrepancy is far more likely a sorting or curation issue than biology.

There is an easily overlooked timeline trap here, which the code blocks with monotonic mapping plus a hard gate. Vendor spike timestamps come from acquisition-side **wall-clock frame numbers**, whereas `bad_intervals`, spike sorting, and LFP all live on the **stored-sample** timeline. `export_vendor_spikes` first maps frame numbers monotonically back to stored-sample indices using `np.searchsorted(frame_nos, frames)` (while excluding known stimulus-pulse blanking windows), and quantifies frame-drop offsets with `check_frame_drop_alignment`. Once frames have been dropped during acquisition beyond the allowable threshold and `--bad-intervals` is also supplied (without explicitly allowing unmasked frame drops), `export_vendor_spikes` raises an error immediately instead of continuing. The rationale is straightforward: once misaligned, the segment masked as "bad" is actually clean data, while the genuinely saturated segment is counted into good time—both the denominator and the numerator are wrong, and invisibly so. The right course of action in that situation is to export unmasked MUA without `--bad-intervals` and document this in the report, rather than blindly bypassing the guard.

## 9.2 Good-Time Denominators and Zero-Count Channels

Rate = count / time, and disputes always center on the denominator. In this step, the denominator undergoes three successive reductions, all recorded explicitly in the output table:

| Column | Meaning | What Is Subtracted |
| --- | --- | --- |
| `declared_duration_s` | Window duration declared in `events.csv` | None |
| `in_recording_duration_s` | Window duration after clipping to `[0, duration_s]` | Any portion extending beyond the actual recording length |
| `valid_duration_s` | Further subtracting the recording's `bad_intervals` | Masked-out bad intervals |

`firing_rate_hz` divides by `valid_duration_s`, returning NaN rather than 0.0 whenever `valid_duration_s <= 0`. The numerator is similarly constrained: only crossings satisfying `channel_is_good & time_is_good & event_id != "UNASSIGNED"` are counted. The 1 s binned population rate likewise recomputes `valid_duration_s` for each bin individually, so a bin straddling a mask boundary is never treated as a full 1 s.

What truly needs to be understood is **why zero-count channels must remain in the denominator**. Rather than calling `groupby` directly on observed crossings, the code first constructs the full electrode × event grid via `MultiIndex.from_product(event_id × analysis_channels)`, merges in observed counts, and fills missing entries with 0. What happens if you skip this step and call `groupby` directly? Electrodes completely suppressed during drug application do not appear in the result at all, so the "mean drug-phase MUA rate" silently turns into the "mean rate among electrodes **that remained active during the drug phase**"—you are filtering the sample on the outcome. The stronger the suppression, the more electrodes are quietly dropped, pulling the remaining average closer to baseline until you conclude that "the drug had no effect." This is classic activity-conditioned upward bias, and because it affects only the suppressed phase, it looks completely like biology.

The provenance of `analysis_channels` also requires attention: if `--channel-qc` is supplied, the set consists of channels with `is_good` set to true; otherwise it includes all electrodes in the channel mapping. That means **whether to apply channel QC is an experimenter decision, but once chosen it alters the denominator electrode set**, so it must be held consistent across recordings being compared.

The code also guards against a silent-zeroing pitfall: `channel_id` in `channel_qc` may be keyed by electrode numbers, which belong to a completely different namespace from the channel numbers in the H5 spike stream. A naive `.map(...).fillna(False)` would mark every crossing as coming from a bad channel, quietly turning every condition rate into 0 Hz. Now, if the intersection of the two ID sets is empty, the code raises an error and prints sample IDs from both sides; on partial overlap, it writes `qc_channel_match_fraction` to the summary for review.

## 9.3 Why Vendor Detections Cannot Be Called Units

On an HD-MEA, inter-electrode spacing is under twenty micrometers. Several neurons typically sit within the recording radius of a single electrode, while the extracellular field of a single neuron simultaneously appears across several neighboring electrodes. Consequently, there is neither a one-to-one relationship nor any stable mapping between "electrode" and "neuron." A threshold crossing is evidence only that "something fired near an electrode." Treating it as a unit introduces errors in both directions simultaneously: counts on a single electrode mix multiple neurons (multi-unit activity), while spikes from the same neuron are counted repeatedly across multiple electrodes.

`vendor_mua_summary.json` always writes a fixed `entity_warning`:

> Vendor detections are electrode-level MUA, not sorted single units

This contract is enforced structurally downstream. The `network` stage separates node universes via `--node-column`: `unit_id` for SUA and `channel_id` for MUA. In the `phenotype_signatures` configuration, `unit_feature_columns` and `mua_feature_columns` are two separate lists: MUA contributes only `firing_rate_hz`, never `isi_cv`, `cv2`, or `burst_isi_fraction`—because electrode-level ISIs are the interleaved product of multiple neurons, and their coefficient of variation reflects the firing regularity of no single neuron.

The most dangerous failure mode is statistical: treating 300 electrodes with detections as 300 "units," and then treating those 300 as independent observations in hypothesis tests, inflates n by two orders of magnitude. One slice is still n=1, regardless of how many electrodes or units it carries. Rules 4 and 6 of the analysis contract in `SKILL.md` address exactly this—and they are intentionally two separate rules: one forbids treating electrodes as animals, and the other forbids relabeling vendor detections as SUA.

## 9.4 Why Amplitudes Are Marked Unverified

`vendor_mua_spikes.parquet` contains an `amplitude_vendor` column immediately next to a constant column `amplitude_unit = "vendor_native_unverified"`, accompanied by an `amplitude_warning` in the summary. This is not merely cautious wording; it is an explicit status declaration: **the physical units of this quantity have not been verified by this pipeline**.

The H5 settings do include `gain` and `lsb` (which `RecordingInfo` in `io.py` reads out), and multiplying ADC counts by `lsb_volts` yields volts in principle. The problem is that the `amplitude` written by the vendor detector is not guaranteed to be raw ADC counts—it may already have been filtered online, may use an internal scaling convention, or may change meaning across firmware versions. The pipeline's position is strict: until verified directly against raw waveforms, do not perform that multiplication and do not permit downstream stages to treat the value as µV.

The same policy extends to visualization. The documentation for `array_waveform_map` states explicitly that unless the raw header provides a verified LSB, amplitudes remain in native ADC counts, the colorbar states which unit is shown, and **counts must never be relabeled as µV**.

If you genuinely need absolute amplitudes, that requires a validation step performed by the experimenter: take several vendor detection timestamps, extract the corresponding raw snippets from the continuous recording, compare their peak-to-peak values against `amplitude_vendor` to confirm both scale and sign, and document the validation procedure in your report. Until then, `amplitude_vendor` may be used only for relative comparisons **within the same recording**—such as identifying which electrodes exhibit larger detection amplitudes—never as an absolute quantity across recordings or devices.

> **Why cannot vendor detections be treated as units?**  
> Because the online threshold detector never performs unit isolation: it inspects no waveform templates, checks no refractory periods, and performs no spatial deduplication. Counts on one electrode represent a superposition of multiple neurons, while the same neuron is counted multiple times across adjacent electrodes. Treating electrode counts as unit counts corrupts both effect sizes (multi-unit mixing dilutes single-neuron changes) and degrees of freedom (inflating n). MUA is a legitimate and valuable electrode-level readout precisely because it does not pretend to be SUA.

---

# 10 AP Preparation and Kilosort4: Single Full-Recording Sorting

## 10.1 Why the Entire Recording Must Be Sorted in One Pass

The central question of a pharmacological time-course experiment is "how does **the same neuron** change across baseline, drug application, and washout?" That question is well-defined only if unit identity remains consistent across phases, and unit identity is established by the sorter: templates, whitening matrices, and cluster boundaries are all objects defined inside a single sorting run.

Consider a seemingly convenient alternative: split the recording into three phase segments, run Kilosort separately on each segment, and align outputs by unit ID. That scheme fails in three independent ways.

First, unit IDs carry no cross-run meaning. Unit 7 from the baseline segment and unit 7 from the drug segment are simply the seventh outputs of two independent clusterings; the probability that they refer to the same neuron is close to chance.

Second, templates are estimated from the data. If a neuron fires sparsely during the drug phase, it may emit only a few dozen spikes, yielding a noisy template or failing to reach the detection threshold altogether and disappearing completely. What you observe is no longer "this unit was suppressed to 0 Hz," but "this unit does not exist"—a strong effect that belonged in the analysis turns into a missing row.

Third, preprocessing statistics are estimated per segment. Both Kilosort's whitening matrix and CAR depend on the noise covariance of the input segment. If the drug phase is quieter overall, the noise estimate shifts and detection sensitivity shifts with it. As a result, "fewer units detected" blends genuine biology with a purely algorithmic change in sensitivity that cannot be separated post hoc.

The pipeline therefore preprocesses the entire recording into one continuous AP stream, sorts it once from start to finish, and applies event windows only at the **feature stage**. `unit-features` receives a single sorting object and emits one row per `unit_id` × `event_id` combination, while `sorted_unit_spikes.parquet` retains the full-recording spike table annotated with the `time_is_good` flag. Unit identity is unique and unbroken across the entire recording.

The corollary is that **any change to raw data, masking policy, or preprocessing parameters invalidates the sorting**, whereas editing `events.csv` alone does not. The re-entry rules in Section 27.3 turn this into an operational criterion: modifying the event table invalidates event-aligned features, network summaries, and figures while keeping the sorting intact; changing the artifact policy requires restarting from `prepare`.

## 10.2 Native Stimulus Blanking, Unsigned-to-Signed Centering, and Cosine-Tapered Masking

The order of operations in `build_ap_recording` is deliberate; permuting any step breaks correctness:

```
load_recording
  → validate channel geometry (require_channel_geometry)
  → duration_s / max_channels subset (smoke tests only)
  → channel_qc channel selection (preferring closed-loop downgraded channel_qc_effective)
  → wrap_stimulus_blanking_recording (when electrical/optical pulses are present, performs smooth bridging and clipping-recovery outward sweep in the raw ADC count domain)
  → unsigned_to_signed (only when dtype is an unsigned integer)
  → center(mode="median")   ← sorter-native path only
  → apply_ap_signal_processing  ← external filtering path only (e.g., MountainSort5)
  → TaperedBlankingRecording (applies a default 3 ms cosine-tapered zeroing to bad intervals to suppress zero-phase filter boundary ringing)
```

Geometry validation runs first: without probe coordinates there is no `max_channel_distance` and no spatial template, rendering Kilosort's neighborhood logic meaningless—better to fail before reading data.

`unsigned_to_signed` activates only when `dtype` is genuinely an unsigned integer, subtracting 32768. Meanwhile, MaxOne 10-bit data itself oscillates on the order of a few hundred ADC counts. Together, these two facts create a concrete failure mode: if artifact intervals are zeroed without centering first, an artificial step of roughly 32000 counts appears between the zeroed interval and the flanking data. Kilosort's own high-pass filter converts that step into a synchronous transient spanning every channel—meaning that in trying to remove an artifact, you fabricate a new artifact that looks even more like a network burst. Consequently, `center_before_native_sorter` defaults to true, removing the DC offset by median subtraction before silencing, with `centering_seed` ensuring reproducible subsampled estimation.

`silence_period_frames` includes an easily overlooked but critical guard: it first filters `bad_intervals` by `recording_id`, and if the supplied table is non-empty yet contains zero rows matching that `recording_id`, it raises an error listing the recordings actually present in the table. Without this filter, a concatenated multi-recording mask table would silence healthy data in the current recording at **another recording's** artifact timestamps—silencing occurs, just in completely the wrong places.

`silence_mode` defaults to `zeros`: zeroed intervals produce no spikes, yet they still enter noise estimation. This is why artifact masking must remain conservative—`hard_mask_candidate_reasons` defaults to `[saturation, flat_top_clipping]`, while synchronous non-saturating cross-channel events are logged only as candidates rather than hard-masked by default.

## 10.3 The Kilosort4 Native Preprocessing Path

When `sorting.primary_sorter` begins with `kilosort` and `preprocessing.kilosort_native_preprocessing` is true, `apply_signal_processing` is set to False: no external bandpass filter or common reference is applied, and those operations are delegated to Kilosort's own high-pass/CAR/whitening chain. The `signal_preprocessing` field written to metadata is `centered_masked_then_sorter_native`.

Default parameter settings and their rationales:

| `sorter_params.kilosort4` | Default | Rationale |
| --- | --- | --- |
| `nblocks` | `1` | Single block; disables blockwise drift estimation |
| `do_correction` | `false` | Immobilized ex vivo tissue exhibits no probe motion; drift correction only introduces spurious motion |
| `highpass_cutoff` | `300` | Matches `freq_min_hz` of the external AP chain, but filters only once |
| `do_CAR` | `true` | Common average referencing executed by the sorter |
| `nearest_chans` | `16` | Number of neighboring channels contributing to templates |
| `whitening_range` | `64` | Spatial extent of whitening |
| `max_channel_distance` | `70` | Mirrors the 70 µm `postprocessing.sparsity_radius_um` |
| `torch_device` | `auto` | Uses GPU when available |

`maxwell_pharmacology.yaml` overrides only `do_correction: false` and documents why. This profile is a starting point rather than universal truth: when moving to acute brain slices, cultured networks, or different electrode densities, both `max_channel_distance` and `nearest_chans` should be re-evaluated—this is a decision that rests with the experimenter.

The core discipline reduces to one rule: the default Kilosort profile uses its own native high-pass, CAR, and whitening path—**never stack a second undeclared filtering chain on top of it**.

## 10.4 Comparison Sorters and the Double-Filtering Trap

First, establish the roles clearly: `primary_sorter: kilosort4` is the **sole production sorter**, and every downstream stage consumes SUA from it. `comparison_sorters` (`mountainsort5`, `spykingcircus2`) run only in the `sort-comparisons` stage, writing to `spikes/<sorter>/sorting/`—isomorphic sibling directories alongside the primary sorter's `spikes/kilosort4/sorting/` that never overwrite one another. `compare-sorters` computes unit-level matches and writes `sorter_unit_matches.parquet` and `sorter_comparison_summary.parquet`, with the latter carrying a fixed `interpretation` column:

> Sorter agreement is sensitivity evidence, not ground-truth accuracy.

When multiple independent algorithms recover the same unit, that demonstrates the unit is not an idiosyncrasy of one sorter—this is **sensitivity evidence**. It is not ground truth, because all three sorters can make the same mistake together. Comparison outputs are **never merged into the primary sorting** and never used to add or delete primary units.

Now consider double filtering. In SpikeInterface 0.103, the MountainSort5 wrapper defaults to `{'filter': True, 'freq_min': 300, 'freq_max': 6000, ...}`, and SpykingCircus2 defaults to `apply_preprocessing=True`. When a comparison sorter receives data that has already passed through the external AP chain (300–6000 Hz bandpass + common median reference), the wrapper **filters it a second time**. Cascading two identical bandpass filters squares the band-edge roll-off: what was −6 dB near 300 Hz becomes −12 dB. The consequence is not a "slightly cleaner signal," but systematic distortion of spike waveforms—trough-to-peak duration widens, amplitude shrinks, and SNR drops. If you subsequently feed those waveforms into morphological clustering, you can easily manufacture a split between a "narrow-waveform class" and a "broad-waveform class" whose sole origin is how many times the signal was filtered.

The fix automatically disables built-in wrapper filtering:

| Sorter | Automatic Override | Trigger Condition |
| --- | --- | --- |
| `mountainsort5` | `filter: false` | Input has already been externally filtered |
| `spykingcircus2` | `apply_preprocessing: false` | Input has already been externally filtered |

Whitening is **intentionally left untouched**: whitening is part of each sorter's detection model, not a duplication of the external AP chain.

Values written explicitly by the user in `sorter_params` always take precedence, but if an explicit value re-enables wrapper filtering on already-filtered input, `resolve_sorter_filter_overrides` emits a `UserWarning` containing `DOUBLE FILTERING`, specifying the sorter name, key name, current value, and consequence. Any automatic override that actually takes effect is recorded in `sorting_summary.json` under `sorter_param_filter_overrides`—so during post-hoc auditing, "how many times was this run filtered?" is a verifiable fact inside the artifacts rather than a guess reconstructed from logs. `default.yaml` also sets `mountainsort5.filter: false` and `spykingcircus2.apply_preprocessing: false` explicitly so that the configuration is self-explanatory.

## 10.5 Rationale for the Two-Stage prepare / sort-prepared Split

`sort` is a single-step command; `prepare` + `sort-prepared` splits it into two steps. Production workflows use the two-step route for three reasons, none of which are aesthetic.

First is process isolation. Under multiprocessing, lazy SpikeInterface preprocessing chains inherit HDF5 handle state into worker processes, while GPU sorters fork child processes of their own. HDF5 state + CUDA context + `fork` forms a classic deadlock triangle. Materializing the preprocessed recording to a plain binary file first, and reading that binary in a **fresh process**, breaks this chain cleanly.

Second is resumability. The `recording.dat` written by `prepare` consists of `n_channels × n_frames × 2 bytes` of uncompressed data, typically tens to hundreds of gigabytes; if sorting fails or you retry with a different sorter, you do not need to redo preprocessing. `recording_metadata.json` records `expected_bytes` and `fast_hash_blake2b`, and `load_prepared_binary` verifies both file size and fingerprint on every load, refusing to proceed on mismatch.

Third—and newly hardened—is the **reverse guard**. The `signal_preprocessing` field in metadata takes one of two mutually exclusive values corresponding to two incompatible paths:

| `signal_preprocessing` | Meaning | Valid Input for Kilosort? |
| --- | --- | --- |
| `centered_masked_then_sorter_native` | Centered and masked, unfiltered | Yes; this is the correct input |
| `external_ap_filtered_referenced_masked` | Bandpass-filtered and common-referenced | **No**; would stack two filtering chains |

`check_native_sorter_input_compatibility` reads the metadata at the very beginning of `run_sorting_from_prepared_binary` and fails **before opening or hashing a multi-hour binary file**. The error message states the fix directly: re-run `prepare` with a configuration whose `primary_sorter` is a kilosort variant and `kilosort_native_preprocessing` is true. If you genuinely need to force execution, the escape hatch is `--allow-filtered-input-for-native-sorter`—but the default failure is the right behavior, and the escape hatch exists solely for diagnostic scenarios where you know precisely what you are doing.

A companion fix resides in `load_prepared_binary`: the `is_filtered` argument passed to `BinaryRecordingExtractor` is now determined by `is_externally_filtered(metadata["signal_preprocessing"])` rather than hardcoded to False. Downstream sorter wrappers and analyzers read this flag; hardcoding False caused an already-filtered binary to be treated as broadband raw data—the other entry point to double filtering.

Comparison sorters follow a third path: when the sorter is not kilosort and the prepared binary is `centered_masked_then_sorter_native`, `apply_ap_signal_processing` applies the external AP chain in-process on the fly, sets `input_is_filtered` to true to switch off wrapper filtering, and records `comparison_external_ap_preprocessing_applied: true` in that run's summary. A single prepared binary can therefore serve both the native path and the external path, with each path filtering exactly once.

> **Why cannot phases be sorted separately?**  
> Because unit identity is a construct defined inside a single sorting run. After sorting phase segments independently, "unit 7 in baseline" and "unit 7 during drug application" have no reason to refer to the same neuron; units strongly suppressed by a drug may lack sufficient template evidence and vanish altogether, turning a strong effect into missing data; and whitening and CAR estimated per segment cause detection sensitivity itself to vary across phases. Sorting the entire recording in a single pass is the **only** way to make "before-versus-after comparison of the same unit" mathematically well-defined.

---

# 11 Waveform Postprocessing, Quality Tiers, and Duplicate Units

## 11.1 Sparse Waveforms and Quality Metrics

The entry point for `postprocess` is `analyze_sorting`, which first resolves an easily overlooked question: **in which signal domain should quality metrics be computed?** Internally, Kilosort operates in its own high-pass/CAR/whitened domain, where SNR is not comparable across sorters. Accordingly, whenever the prepared binary is tagged `centered_masked_then_sorter_native` (or `unspecified`/missing), `analyze_sorting` proactively applies one external AP chain so that waveforms and metrics live in a controlled, declared 300–6000 Hz + common median reference domain. Sorting uses the sorter's domain; evaluation uses a standardized domain—those are two distinct purposes.

The `SortingAnalyzer` is created in sparse mode: `method="radius"`, `sparsity_radius_um: 70.0`, estimating the sparse channel support from `sparsity_spikes_per_unit: 100` spikes. Sparsity is not merely a disk-saving trick—a neuron's real footprint on an HD-MEA covers only a few tens of micrometers, so saving all channels means storing mostly noise, both slowing computation and diluting subsequent template similarity estimates.

Computed extensions and key parameters:

| Extension | Config Key | Default |
| --- | --- | --- |
| `random_spikes` | `random_spikes_per_unit` | 500 |
| `waveforms` | `waveform_ms_before` / `waveform_ms_after` | 1.0 / 2.0 ms |
| `templates`, `noise_levels`, `spike_amplitudes`, `unit_locations` | — | Always computed |
| `spike_locations` | `spike_location_method` | `center_of_mass` |
| `principal_components` | `principal_components_n_components` / `_mode` / `_whiten` | 3 / `by_channel_local` / true |
| `template_similarity` | `duplicate_template_max_lag_ms` | cosine, `max_lag_ms=0.2`, `support="union"` |

Two deliberate trade-offs are built in. First, `compute_if_missing` computes only missing extensions—if an export step fails, hours of waveform extraction do not need to be repeated. Second, **correlograms are not precomputed prior to curation**: an N×N correlogram tensor across roughly two thousand candidate units takes several gigabytes, the vast majority of which are pairs that will be discarded; pairwise structure is deferred to the network stage on curated units.

The metrics table also carries two metadata columns: `spikeinterface_version` and `snr_threshold_policy`. The latter is a fixed policy statement—SNR thresholds are **version-bound**, meaning curation thresholds must be recalibrated whenever SpikeInterface changes its SNR implementation. Native sorter labels (`KSLabel`, `ContamPct`, `Amplitude`) are preserved as `sorter_label`, `sorter_contamination_pct`, and `sorter_amplitude` and reported alongside reproducible SpikeInterface rules as orthogonal evidence, **never replacing** them.

## 11.2 Roles of the lenient / strict / high-confidence Tiers

`assign_quality_tiers` evaluates three rule sets to produce two independent label columns:

| Rule Set | `num_spikes_min` | `snr_min` | `isi_violations_ratio_max` | `amplitude_cutoff_max` | Additional Criteria |
| --- | --- | --- | --- | --- | --- |
| `lenient` | 100 | 3.0 | 0.5 | — | — |
| `strict` | 500 | 5.0 | 0.1 | 0.15 | — |
| `enhanced_strict` | 500 | 5.0 | 0.1 | 0.15 | `amplitude_cv_range_max: 0.50`, `presence_ratio_min: 0.80`, `drift_ptp_max: 50.0`, `isolation_distance_min: 20.0`, `l_ratio_max: 0.20`, `nn_hit_rate_min: 0.90`, `nn_miss_rate_max: 0.10` |

The primary column `quality_tier` takes values `SUA_strict` / `SUA_lenient` / `multi_unit_or_noise`: passing all strict rules yields `SUA_strict`; otherwise passing all lenient rules yields `SUA_lenient`, with `quality_tier_reason` recording which strict criteria failed; failing both yields `multi_unit_or_noise`. Boolean flags `passes_sua_strict` and `passes_sua_lenient` are provided alongside.

The enhanced tier is stored in a **separate column**, `quality_tier_enhanced`, taking values `SUA_high_confidence_sensitivity` / `not_high_confidence` (or `not_configured` when disabled). It adds stability and isolation metrics: presence ratio, amplitude drift, PCA-space isolation distance, and nearest-neighbor hit/miss rates.

In `unit-features`, `--quality-tiers` defaults to `SUA_strict,SUA_lenient`, filtering by the **union** across both columns (a unit is retained if either `quality_tier` or `quality_tier_enhanced` matches). As noted directly in the configuration file, these thresholds are starting points rather than universal truth; the proper practice is to calibrate them against manually reviewed waveforms, a second sorter, or synthetic ground-truth benchmarks.

## 11.3 Why the High-Confidence Tier Must Not Replace the Primary Tier

A natural question arises: since `enhanced_strict` is stricter, why not adopt it directly as the primary criterion? The answer is that doing so **selects on the outcome**.

Look at two of its extra rules: `presence_ratio_min: 0.80` requires the unit to fire during at least 80% of the recording duration, and `drift_ptp_max: 50.0` caps amplitude drift. Now consider a neuron completely suppressed by a drug: it fires steadily during baseline, falls nearly silent during drug application, and partially recovers during washout. Because of that long silent middle period, its presence ratio drops below 0.8, so it is labeled `not_high_confidence`. If this tier were the primary filter, that unit would be removed from the primary cohort—even though **it is the unit exhibiting the strongest pharmacological effect**. You would discard your strongest evidence as a quality failure, leaving a cohort dominated by drug-insensitive units and systematically biasing measured effect sizes toward zero.

This is the full meaning of the configuration comment `"so pharmacology-induced silencing is not silently selected away."` Keeping the enhanced tier in a separate sensitivity column allows you to report honestly either that "the conclusions still hold when restricted to high-confidence units" or that "effect sizes attenuate in the high-confidence subset because strongly responsive units are preferentially excluded by the presence-ratio criterion"—both statements are transparent, whereas making it the primary filter removes the possibility of ever making the second statement.

What the experimenter must decide is which tier serves as the primary analysis and which serves as the sensitivity analysis, and state both explicitly in the Methods. The pipeline computes and preserves all three tiers without choosing on your behalf.

## 11.4 Duplicate Units: Template Similarity Plus Temporal Coincidence

Spike sorters can split a single neuron into two units—a common occurrence on HD-MEAs, particularly when drift or amplitude changes cause a template to bifurcate. `identify_duplicate_unit_candidates` flags candidates using two criteria that must be satisfied **simultaneously**:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `template_similarity_min` | 0.95 | Minimum template cosine similarity (screens candidate pairs first) |
| `coincidence_fraction_min` | 0.50 | Minimum temporal coincidence fraction |
| `coincidence_tolerance_ms` | 0.2 | Tolerance for declaring spikes "simultaneous," converted to frames |

Template similarity alone is insufficient—two genuinely distinct neurons with similar morphology can share very similar templates. Adding temporal coincidence provides discriminative power: when one neuron is split in two, the two spike trains coincide heavily within ±0.2 ms. `_coincidence_fractions` uses a two-pointer one-to-one greedy matching algorithm, avoiding construction of a dense pairwise time matrix.

Here lies a critical recent fix. Previously, the criterion used `min(fraction_a, fraction_b)`; it now uses **the coincidence fraction of the smaller spike train** (mathematically equivalent to `max` of the two directional fractions). Why are these not the same? Consider a 350-spike unit whose spikes **all** fall inside the spike times of a 1000-spike unit. Here `fraction_a = 350/350 = 1.00` and `fraction_b = 350/1000 = 0.35`. The legacy `min` yielded 0.35, below the 0.50 threshold, missing this blatant **containment duplicate**. The new criterion yields 1.00 and flags it correctly. Containment duplicates are one of the most characteristic sorter failure modes—a "shadow unit" capturing a subset of the primary unit's spikes.

The pair table `duplicate_unit_candidates.parquet` retains all evidence for auditing: `coincidence_fraction_a`, `coincidence_fraction_b`, the newly added `coincidence_fraction_smaller_train` (replacing the legacy minimum-fraction criterion), `n_coincident_spikes`, `duplicate_candidate`, and the recommended `recommended_keep_unit_id` / `recommended_exclude_unit_id`. Which unit is recommended to keep is ranked by `(tier_score, snr, num_spikes)`, where `SUA_strict`=2 > `SUA_lenient`=1 > `multi_unit_or_noise`=0.

Two summary columns are merged back into the metrics table: `duplicate_candidate_exclude` and `duplicate_candidate_partner_count`.

One point must be emphasized: **this is flagging, not automatic merging**. As the code comment makes explicit, it is an auditable sensitivity flag rather than an irreversible automatic merge. In the default configuration, `waveform_clustering.exclude_duplicate_candidates: true` prevents split copies of the same neuron from stretching a unimodal distribution into a spurious bimodal one (to retain duplicate candidates for a sensitivity check, explicitly set it to `false`). Merging two units is an irreversible scientific judgment that should be made by a human who has inspected both the waveforms and the correlograms.

## 11.5 Fail-Closed Behavior When Metrics Are Missing

The core of `_rule_failures` is only a few lines long, yet its semantics matter deeply:

```python
if column not in row.index or pd.isna(row[column]):
    failures.append(f"missing:{column}")
elif not predicate(float(row[column]), float(threshold)):
    failures.append(f"fail:{column}")
```

Both a **missing** metric and a **failing** metric count as failure, but they are recorded under two distinct strings. Because that distinction is preserved in `quality_tier_reason` and `quality_tier_enhanced_reason`, reviewers can immediately tell the difference between "this unit's SNR was too low" and "this unit's SNR was never computed."

Imagine the opposite design—treating missing values as passing. If `postprocessing.compute_principal_components` is set to false, `skip_pc_metrics` is activated, so `isolation_distance`, `l_ratio`, `nn_hit_rate`, and `nn_miss_rate` do not exist at all. Under missing-equals-pass, four of the seven rules in `enhanced_strict` would automatically pass, turning units "high confidence" overnight—an invisible apparent quality upgrade caused purely by a configuration edit. Under fail-closed semantics, those units are all labeled `not_high_confidence` with reason strings reading `missing:isolation_distance;missing:l_ratio;...`, making the consequence of the change **visible**.

The same function enforces one additional guard: if a rule name is not present in `mapping`, it immediately raises `ValueError: Unknown curation rule`. A misspelled key (such as writing `snr_minimum` instead of `snr_min`) is never silently skipped as "unconfigured" and therefore cannot quietly loosen quality thresholds.

> **What should happen when a quality metric cannot be computed?**  
> Record it as `missing:<column>` and fail the rule—never pass it silently. Automated tiering is a machine that cannot inspect waveforms; the only guarantee it can offer is "every criterion I checked passed." A metric that could not be computed means that guarantee does not exist, so labeling the unit `SUA_strict` asserts something without evidence. The opposite direction—passing by human oversight—is handled in the next chapter, where the default must instead be fail-open.

---

# 12 Manual Waveform Review: Fail-Open Semantics and Page Fingerprints

## 12.1 Automated Thresholds Are Policy, Not Truth

All three tiers in Chapter 11 are numerical thresholds, and numbers cannot distinguish whether "this mean waveform looks like an axonal spike or like 60 Hz pickup." The comments in the `curation` section state bluntly that these are starting profiles, not universal biological truth, and must be calibrated against manually reviewed waveforms together with a second sorter or synthetic benchmarks. `export-waveform-review` is the step that puts the human into the loop.

It is a **mandatory** step: `export-waveform-review` is part of the default stage sequence, so after `postprocess` the driver renders the review page and halts (exit code 3, with `run_provenance.json` recording `awaiting_manual_review`). Until every recording has an applied manual review bound to the current postprocessing output, no stage that reads sorted units will execute. Automated quality tiers are metric screens, not reviewed units.

```bash
# Recommended high-level entry point: runs until generating the manual review page, then halts automatically
mea upstream ./my_study

# Or invoke the low-level driver with explicit stages
python -m maxone_mea.bundled_workflows.run_mea_pipeline ... \
  --stages postprocess,export-waveform-review
```

The output is a completely offline page requiring neither a web server nor network access:

```
DERIVATIVES/group/<sorter>/waveform_review/
├── spike_waveform_review.html      # Self-contained; waveforms embedded as compact JSON, rendered as SVG in the browser
├── waveform_review_index.csv       # Frozen review number ↔ unit_key mapping, with review_fingerprint
├── units.json                      # Payload sidecar file
└── run_manifest.json               # sha256 checksums for each of the three files
```

Waveforms are embedded as numeric JSON and drawn as inline SVG in the browser rather than pre-rendering one image per unit—keeping hundreds of units around one megabyte instead of tens of megabytes.

Cards are ordered "most suspicious first" (`triage_sort`): duplicate candidates → invalid automated waveform metrics → lenient before strict → ascending SNR. That way, even if a review session pauses halfway through, the units most needing inspection have already been examined. Each card shows the mean waveform with its 10–90% percentile envelope, `SNR / rate / presence / ISI / spike count`, tier plus duplicate/metric-invalid badges, and two panels: a full-scale view and a view magnified by `baseline_scale` specifically for inspecting baseline stability and tail noise. The magnified baseline view is key to judging whether a trace truly represents an extracellular action potential that returns cleanly to baseline.

## 12.2 Unmarked Units Pass

The review semantics are intentionally fail-open, as stated explicitly in the module docstring: **unmarked units pass**. Clicking a card marks "delete this unit"; clicking it again cancels the mark.

Consequently, an interrupted review can only retain data—it can never silently discard data. Consider the opposite convention, where every unit must be confirmed individually to be kept: a reviewer is interrupted at unit 400 and exports decisions the next day, causing all 1600 unexamined units that follow to be marked for deletion. Worse, that loss is invisible downstream: you see fewer units without seeing why.

This does not contradict the fail-closed rule in Chapter 11; the asymmetry is principled:

| Step | Default | Rationale |
| --- | --- | --- |
| Automated tiering | Fail-closed (missing = fail) | The machine claims "I checked this"; without evidence it cannot make that claim |
| Manual review | Fail-open (unmarked = pass) | Not having inspected a unit does not mean declaring it bad; silence is not grounds for deletion |

The instructions displayed at the top of the review page state this rule directly to the reviewer; `run_manifest.json` likewise records `default_semantics: "unmarked units pass; marked units are deleted"` and explicitly notes `review_numbers_are_stable: false`.

## 12.3 What Page Fingerprints Solve

A `unit_id` is an arbitrary integer assigned by the sorter. The `unit_key` (`recording_id|unit_id`) is stable **within a single sorting run**, but completely unstable across runs—after re-sorting, unit 5 is a different neuron.

Here is the concrete failure scenario: you export a review page, spend two hours marking 30 units for exclusion, and export the CSV. Later, following an artifact policy adjustment (or a Kilosort upgrade), you re-run `prepare` and `sort-prepared`, re-run `postprocess`, and re-export the review page. Still having that two-hour CSV on hand, you naturally apply it. Every `unit_key` exists in the new index (because the integer ID ranges overlap), every check passes, and 30 units are deleted—**except they are 30 completely unrelated neurons**. Nothing in the downstream outputs reveals what just happened. Not only were the reviewer's two hours wasted, the dataset was actively corrupted.

The fix computes a content fingerprint for every export: `payload_fingerprint` takes the SHA-256 hash of the canonicalized payload JSON and truncates it to the first 12 characters. This fingerprint is then used in four places:

| Location | Role |
| --- | --- |
| Browser `localStorage` key `maxone_mea_waveform_review_<fingerprint>` | Namespaces saved state by fingerprint so a newly exported page never preloads marks made on a different unit set |
| On-page display `<code id="fp">` | Lets the reviewer read and transcribe the fingerprint |
| `review_fingerprint` column in the exported CSV | Travels alongside the review decisions |
| `review_fingerprint` column in `waveform_review_index.csv` | Expected value enforced on the apply side |

Whenever the index carries a fingerprint, `parse_browser_csv` requires the CSV to contain a `review_fingerprint` column with a single unique value matching the index; any mismatch is rejected with an error explicitly stating that these decisions came from a different export (for example, an earlier sorting) and cannot be applied here.

The review-number file path is even more fragile because `triage_sort` depends on SNR and flag statuses, so re-exporting reshuffles every review number. Therefore `parse_numbers_file` requires `--review-fingerprint` to be passed **explicitly**, raising an error if it is missing or mismatched. It also validates that no numbers are duplicated and no numbers fall outside the index.

## 12.4 How Curation Propagates Downstream

The first principle of `apply-waveform-curation` is never to mutate any existing artifact:

```bash
python -m maxone_mea.cli apply-waveform-curation \
  --derivatives DERIVATIVES \
  --browser-csv ~/Downloads/manual_waveform_review.csv
  # Review directory, sorter, and recordings are resolved from the unified layout; --recording-id is repeatable to process a subset of recordings
```

`unit_quality_metrics.parquet` is **never modified**. Instead, a sibling file `unit_quality_metrics_manual_curated.parquet` is written, in which:

- Automated tiers are frozen into `automated_quality_tier` and `automated_quality_tier_enhanced`, inserted immediately to the right of the original columns;
- For deleted units, **both** tier columns are overwritten with `manual_excluded_waveform`, and the corresponding `_reason` columns have `; manual spike waveform review: delete` appended;
- New columns `manual_review_no`, `manual_waveform_decision` (`not_reviewed` for units absent from the index), `manual_waveform_reviewed`, and `manual_waveform_exclude` are added;
- A new column `include_in_primary_sua_manual` is added—true when the automated tier passes the primary cohort **and** the unit was not manually excluded.

In this way, both "what the automated rules decided" and "what the human decided" remain inspectable, and the manual step can always be recomputed from scratch. The review directory additionally stores `manual_waveform_decisions.csv`, `manual_waveform_drop_units.csv`, and `manual_curation_manifest.json` containing the input sha256 checksums.

Propagation takes place along two paths. First, `unit-features` and `array-waveform-map` invoke the shared gate `resolve_quality_metrics()` at **execution time**: if the curated file exists and its `source_metrics_sha256` matches the current automated table, it is used; if it is stale, execution fails with an error—so re-running from `unit-features` automatically incorporates the exclusions. When generating commands, the driver passes only the path to the automated table and never chooses on behalf of downstream stages; otherwise, if `postprocess` rewrote the automated table within the same invocation, downstream stages would still receive a curated table bound to old unit IDs. Second, `cluster-waveforms-group` reads waveform tables directly rather than going through the quality table, so the driver forwards the manual decisions to it explicitly—ensuring group waveform clustering does not ignore those exclusions.

```bash
# Recommended high-level entry point: apply the review CSV and lock the Canonical MEA Bundle
mea resume ./my_study --review-csv ~/Downloads/manual_waveform_review.csv

# Or invoke the low-level driver to continue running downstream stages
python -m maxone_mea.bundled_workflows.run_mea_pipeline ... \
  --stages cluster-waveforms-group,unit-features,network
```

`apply-waveform-curation` is **never** invoked automatically by the driver—excluding units is a decision that requires human sign-off. When the driver halts, it prints the recordings awaiting review, the exact apply command, and the downstream stages to resume afterward (for example, `--stages cluster-waveforms-group,unit-features,network,array-waveform-map`). Once review is complete, do not re-run `sort-prepared` or `postprocess`: doing so would overwrite the quality table to which the review is bound, and the driver refuses to run them when a completed review already exists unless you explicitly pass `--discard-manual-review` (which entails re-reviewing). `--ignore-manual-curation` allows explicitly skipping manual review and records that choice in every stage manifest.

> **Why must "unmarked" mean "keep"?**  
> Because silence has two possible meanings—"I inspected it and it looked fine" versus "I never got this far"—and the system cannot distinguish them. Interpreting silence as deletion turns every interruption into silent data destruction; interpreting silence as retention means that in the worst case some units that should have been excluded remain, still carrying their automated tier labels and still visible to downstream `quality_tier` filtering. **Recoverable errors are preferable to invisible errors**—the very same principle behind page fingerprints.

---

# 13 Condition Firing Rates, ISI, and Masked Denominators

## 13.1 Three Representations That Must Never Be Conflated

The same set of spikes can generate three distinct curves, which are **three different estimators** answering three different questions:

| Representation | Definition | What It Answers | What It Cannot Answer |
| --- | --- | --- | --- |
| raw | Spike count per bin / valid duration of that bin (Hz) | Absolute firing level and magnitude differences across units | Comparison of temporal shape (high-firing units dominate any average) |
| within-unit scaled | Within-unit transformation, typically min-max or z-score scaling | Temporal **shape**—when activity rises, bottoms out, and recovers | Any absolute rate; a scaled value of 0.5 is not 0.5 Hz |
| baseline-normalized | Ratio or log2 fold change relative to each unit's own baseline | **Direction and magnitude** of effect, aggregable across units | Units with near-zero baseline (ratios diverge) |

`sua-and-figures.md` mandates that the estimator be explicitly declared and that **raw rates be retained alongside every normalized representation**. Figure 3 presents the raw PSTH and Figure 4 presents the scaled/normalized PSTH—side by side rather than one replacing the other.

How does conflating them fail? Labeling the y-axis of a scaled curve as "Hz" misleads readers into thinking 0.2 during drug application means 0.2 Hz when it may actually correspond to 8 Hz—the scaling is computed independently per unit. Conversely, showing only baseline-normalized curves without raw rates allows a unit moving from 0.002 Hz at baseline to 0.02 Hz during drug application to contribute a 10-fold increase that swamps twenty genuine 1.5-fold changes in the population mean. The thresholds in `activity_patterns`—`rate_floor_hz: 0.001`, `baseline_silent_spike_max: 4`, and `minimum_total_phase_spikes: 15`—exist specifically for this case, and baseline-silent units must be explicitly flagged or separated rather than mixed into ratio distributions.

## 13.2 Masked Time Must Be Subtracted from the Denominator

`unit_condition_features.parquet` decomposes the denominator into auditable columns:

| Column | Meaning |
| --- | --- |
| `declared_duration_s` | Window duration declared in `events.csv` |
| `in_recording_duration_s` | Duration after clipping to recording length |
| `valid_duration_s` | Clean duration after further subtracting `bad_intervals` |
| `excluded_duration_s` | `in_recording_duration_s − valid_duration_s` |
| `n_valid_intervals` | Number of clean segments into which the window was split by masks |

`firing_rate_hz = n_spikes / valid_duration_s`, returning NaN when `valid_duration_s` is 0. On the numerator side, `mask_times_to_intervals` retains only spikes falling inside clean intervals, guaranteeing that numerator and denominator always refer to the exact same time support.

The failure mode of using declared window duration as the denominator is concrete: suppose 40% of a phase is masked out due to saturation artifacts. Spikes are counted only over the remaining 60% of the time, yet dividing by 100% of the declared window yields 0.6 times the true rate. Crucially, artifacts are **not uniformly distributed across phases**—perfusion switching, drug addition, and bath exchange cluster around phase boundaries, which is precisely why `maxwell_pharmacology.yaml` sets `transition_exclude_before_s: 10.0` and `transition_exclude_after_s: 60.0`. Consequently, this 0.6× bias is phase-specific and looks identical to a drug effect.

The exact same discipline governs the MUA side: `vendor_mua_condition_rates.parquet` also uses good time in the denominator, and **every bin** of the 1 s population rate recomputes `valid_duration_s` independently so that a bin straddling a mask boundary is never treated as a full 1 s.

## 13.3 Gap-Safe ISI: Cross-Mask ISIs Are Artifacts

`_isi_features` does not take a single flat array of spike times; it takes `times_by_interval`—a list split by clean intervals. ISIs are computed via `np.diff` strictly within each clean segment, and the resulting within-segment intervals are then concatenated.

Why is this mandatory? Suppose a 12 s saturation artifact is masked out, with one spike just before it and another just after. Taking differences across the concatenated spike series produces a 12 s "ISI." That interval is not a real inter-spike interval of any neuron; it is merely a deleted stretch of recording. That single spurious value inflates `isi_median_s`, inflates `isi_cv`, and depresses `burst_isi_fraction` (by adding a value to the denominator that can never satisfy ≤ 0.1 s).

CV2 fares even worse because it compares **consecutive** ISIs. Pairing across a mask combines "the last ISI before the artifact" with "the first ISI after the artifact," even though more than ten seconds of deleted data separate them. As the code comment highlights, the bias is directional: it systematically inflates CV2 in **the recordings carrying the heaviest artifact burden**. In other words, the "firing irregularity" metric becomes correlated with artifact load—if slices from the disease group happen to saturate more readily, you obtain a conclusion of "more irregular firing in the disease group" driven entirely by data quality. Accordingly, `cv2_parts` is constructed strictly within each segment, and only when that segment contains at least two ISIs.

Associated thresholds:

| Config Key | Default | Role |
| --- | --- | --- |
| `features.burst_isi_s` | 0.1 | ISIs ≤ this value count toward `burst_isi_fraction` |
| `features.min_spikes_for_isi` | 5 | If total spikes in the window fall below this, all four ISI features are set to NaN |
| `baseline_activity_clustering.min_gap_safe_isi_pairs` | 50 | Minimum number of gap-safe ISI pairs required for baseline activity clustering |

Returning NaN rather than 0 reflects the same fail-closed reasoning: a CV computed from five spikes is not a valid estimator, and letting it drop out as NaN is far better than letting a deceptively legitimate-looking number enter a group average.

## 13.4 Clipping Event Windows to Recording Duration

The windows in `events.csv` are **declared** endpoints derived from lab notebooks or filename parsing; they are not guaranteed to fall within the actual duration of the H5 file. Both `features.py` and `vendor_spikes.py` clip every window to `[0, duration_s]` before any denominator is computed, while preserving the declared values for reconciliation:

| Column | Meaning |
| --- | --- |
| `declared_start_s` / `declared_stop_s` | Original declared endpoints |
| `start_s` / `stop_s` | Actual analysis window after clipping |
| `in_recording_duration_s` | Clipped window duration |
| `event_outside_recording` | True when the window has zero overlap with the recording |

Two concrete failure scenarios illustrate why this matters:

First, suppose the washout window is declared as `[1200, 1800]`, whereas the recording actually ended at 1500 s. Without clipping, the denominator is 600 s while only 300 s of data exist, **underestimating firing rate by a factor of two**. Because washout is the final window—and therefore the one most likely to overshoot—a pure bookkeeping error ("low rate during washout") gets misread as "the drug effect is irreversible."

Second, suppose a window falls entirely after the end of the recording. Without clipping, zero spikes divided by the declared duration produces `0.0 Hz`—a dramatic finding resembling "complete silencing" when nothing was ever recorded during that interval. After clipping, `valid_duration_s = 0`, the division guard returns NaN, and `event_outside_recording = True` documents the reason explicitly. **Downstream pipelines handle NaN; they cannot catch a spurious 0.0.**

`vendor_mua_summary.json` summarizes the overall impact of clipping via `event_windows_clipped_to_recording`, `n_events_outside_recording`, and `event_truncated_total_s` (the total seconds truncated across all windows). If the last value is not close to 0, `events.csv` disagrees with the actual recording duration, and you should fix the protocol metadata rather than silently accepting truncation.

There is one dependency here that the experimenter must safeguard: `unit-features` obtains recording duration from `duration_s` in `sorting/sorting_summary.json`. If that file is missing (for instance, if you kept only the sorting directory and deleted the summary), `sorting_duration_s` becomes None and the code falls back to trusting `events["stop_s"].max()`—at which point **no truncation can be detected**, because the declared endpoints have become the "recording duration." When cleaning up intermediate artifacts, `sorting_summary.json` is therefore mandatory metadata to retain; it also carries `sorter_name`, `sorter_params`, `sorter_param_filter_overrides`, and `signal_preprocessing`.

> **Can the three rate representations be plotted on the same figure?**  
> They may be placed side by side, never overlaid on a shared axis, and each y-axis must be labeled with its own estimator. Raw, within-unit scaled, and baseline-normalized rates are three distinct estimators: reading a scaled curve as an absolute rate mistakes 0.2 for 0.2 Hz, while presenting a normalized curve alone lets a unit firing at 0.002 Hz at baseline overwhelm twenty genuine 1.5-fold changes with a 10-fold jump. The pipeline requires retaining a raw panel beside every normalized view and stating the exact normalization statistic in the figure caption—the denominator is the very first question a reviewer will ask.
