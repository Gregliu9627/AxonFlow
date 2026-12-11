# 20 STTC, Network Bursts, and a Fixed Node Universe

By this stage, you already have quality-tiered units, a spike table carrying `time_is_good` flags, and reviewed event windows. Network analysis shifts the question: no longer "how much did this unit fire?" but "did the temporal relationships among these units change?" This question is far easier to get fooled by than it sounds, because nearly every synchrony metric depends simultaneously on firing rate, recording duration, and the number of participating units—and a drug typically changes all three at once. This chapter explains the structural constraints the pipeline uses to close those three contamination pathways.

> **Why might the statement "network density decreased" have measured nothing at all?**  
> The denominator of graph density is n(n−1)/2. If the set of participating nodes changes across conditions—because a drug pushes half the units below the spike threshold and kicks them out of the graph—the denominator changes with it. Any shift in density then conflates two distinct effects, "connectivity changed" and "which nodes stayed in the graph," inside a single inseparable number. The pipeline pins the node universe at the recording level via `sttc_node_scope: recording`: every condition uses the exact same set of nodes, and pairs with too few spikes remain explicit NaNs rather than zeros or dropped rows.

## 20.1 Why STTC Instead of Correlation Coefficients

The Spike Time Tiling Coefficient (STTC) measures how much two spike trains coincide within ±dt beyond the chance overlap expected from their individual firing rates alone. Binning spikes into count series and computing Pearson correlation looks simpler, yet that route contains four pitfalls—all biasing in the same direction.

First, bin width is an implicit definition of synchrony that never shows up in the output. Second, binning sparse spike trains fills the vast majority of bins with zeros, allowing correlation to be dominated by "shared silence"—two units that barely fire can yield a high correlation coefficient. Third, bin edges classify two spikes separated by 1 ms as completely asynchronous simply because they happened to fall on opposite sides of a boundary. Fourth, binned correlation depends strongly on firing rate: suppressing firing rate with a drug alters the correlation distribution by itself, even when coupling structure has not moved.

STTC resolves this with an analytical expectation baseline. For each train, define T_A as the fraction of total valid duration covered by the **union** of ±dt windows around all spikes in A—that is, the probability that a randomly placed spike lands near a spike of A. Then define P_A as the fraction of spikes in A that fall within ±dt of at least one spike in B. Following Cutts & Eglen (2014), the pipeline implements the symmetric average:

```
STTC = 0.5 * [ (P_A − T_B) / (1 − P_A·T_B) + (P_B − T_A) / (1 − P_B·T_A) ]
```

The numerator subtracts chance coincidence and the denominator normalizes the result to [−1, 1]. This implementation has been verified case by case against an independent brute-force reference across 500 random datasets with exact numerical agreement, so you can legitimately state in Methods that it is "verified against an independent reference implementation."

What you must decide is `sttc_dt_s` (default 0.01 s). The parameter dt is your operational definition of "synchrony": 10 ms corresponds roughly to monosynaptic latency and shared-input timescales, whereas 25–50 ms is more appropriate if you care about co-participation within network bursts. Whichever value you choose, it must stay constant across all conditions and recordings and be reported explicitly in the manuscript—which is precisely why `sttc_edges.parquet` stores a `dt_s` column.

## 20.2 How Mask-Aware STTC Is Computed

Computing T has two easily overlooked boundary issues, and both bias STTC upward.

The first is recording boundaries. If a spike occurs 2 ms after the start of a valid interval and dt is 10 ms, 8 ms of its window falls outside the interval. Failing to clip overestimates the numerator of T—or worse, substituting `2·dt·N` as the numerator double-counts overlapping windows as well. `_merged_window_length` clips every window to `[start, stop)`, merges overlapping windows into their union, and sums the resulting total length.

The second is masking. Valid intervals come from `subtract_bad_intervals`, so a saturation or perfusion artifact splits a condition into multiple disjoint segments. The pipeline counts spikes and computes merged window unions independently inside each segment, sums the numerators across segments, and divides by `total_interval_duration`—masked time is already excluded from the denominator. P is accumulated as a spike-count-weighted average across segments divided by total spikes, which is equivalent to computing the fraction over the concatenated valid time.

The key rule is **never stitching across masks**: a spike 1 ms before a mask and another spike 1 ms after it belong to separate segments and are never counted as synchronous. Two common implementation mistakes each generate a predictable artifact: removing spikes inside masked intervals while retaining the original unmasked duration as the denominator systematically underestimates T and pushes every STTC value upward; physically stitching time across mask edges creates cross-seam spurious synchrony simultaneously across all electrode pairs, appearing in plots as "the drug enhanced global synchrony."

Every edge row carries sufficient provenance to audit all of this post hoc:

| Column | Meaning | Audit Purpose |
| --- | --- | --- |
| `dt_s` | Tiling half-width used for this estimate | Verify consistency across conditions |
| `valid_duration_s` | Total valid duration after subtracting masks | Check whether duration disparities across conditions are excessive |
| `source_n_spikes` / `target_n_spikes` | Spike counts of both endpoints within the event window | Verify whether low-spike edges drive the conclusion |
| `estimable` | Whether both the spike threshold was met and the value is finite | Cross-check against NaN entries in `value` |
| `node_universe_scope` / `n_nodes_universe` | Scope and size of the node universe | Demonstrate that the denominator did not drift across conditions |

## 20.3 Fixed Node Universe and the Density Denominator

`sttc_node_scope: recording` fixes the node universe once at the recording level: taking `time_is_good` spikes restricted to any event window of that recording, counting per `unit_id` (or `channel_id` in MUA mode), and admitting nodes that reach `sttc_min_spikes_total` (default 20). Every event thereafter constructs its graph over **the exact same set of nodes**.

When a node falls below `sttc_min_spikes_per_event` (default 20) in a particular condition, every edge involving it remains in the table, simply with `value` set to NaN and `estimable` set to False. This distinction is deliberate: 0 means "measured and found uncoupled," whereas NaN means "not measured." Conflating the two pulls the average downward with artificial zeros. `summarize_network` computes `mean_sttc`, `median_sttc`, `sttc_q95`, and `sttc_q99` strictly over finite values, while also outputting `n_all_pairs`, `n_estimable_pairs`, and `estimable_pair_fraction`—when a reviewer asks "where did the missing pairs go?", the answer sits in those three columns.

Comparison of the consequences under the two scopes:

| | `sttc_node_scope: event` | `sttc_node_scope: recording` (default) |
| --- | --- | --- |
| Node set | Filtered independently per condition | Shared across the entire recording |
| Density denominator | Changes across conditions | Fixed |
| When drug suppresses activity | Weak units drop out of the graph, leaving only strong connections | Weak units stay in the graph with NaN edges |
| Typical artifact | Mean rises → "drug enhances synchrony"; density flat → "network unaffected" | None (changes can only come from the edges themselves) |
| Comparability | Not comparable across conditions | Comparable across conditions |

Density is especially hazardous because the denominator of `density_at_descriptive_threshold` is n(n−1)/2 set by the full node universe. Only once the node universe is fixed does "density decreased" unambiguously mean fewer edges exceeded threshold—making it a claim you can actually defend.

Two accompanying engineering constraints are worth knowing. First, `max_pairs` (default 500000) **raises an error** when exceeded rather than silently subsampling—1000 nodes already produce 499500 pairs, right up against the limit; this failure is a prompt to curate first rather than letting the pipeline downsample behind your back. Second, empty edge tables: when no event produces two qualifying nodes, `compute_sttc_edges` returns an empty table with the complete schema; `summarize_network` normalizes the schema so `groupby` yields zero groups, and the event-level fallback populates one row of NaN metrics per event (`n_nodes` = 0, `density_at_descriptive_threshold` = NaN) while keeping `n_network_bursts` as the true count. Before this fix, a `KeyError` crashed the entire batch over a single fully masked recording; now it outputs the explicit statement that the condition is unestimable.

## 20.4 Network Burst Thresholds and Reference Phases

Network burst detection pools spikes from all nodes into time bins of width `bin_s` (default 0.05 s) and identifies contiguous runs of bins exceeding a robust threshold:

```
threshold = median(counts) + burst_threshold_mad × max(1.4826 × MAD(counts), 1.0)
```

`burst_threshold_mad` defaults to 6.0. The `max(..., 1.0)` floor is not decorative: during quiet baselines, most bins contain zero spikes so MAD is 0, which would collapse the threshold onto the median itself and turn every single spike into a "network burst." The floor pins the threshold at least 6 counts above the median.

The real scientific contract lies in pairing `burst_threshold_scope: recording` with `burst_reference_phases`. Consider the alternative where the threshold adapts within each event: ketamine cuts overall activity in half, so the threshold drops in half as well, yielding an apparent "unchanged burst rate"—you are measuring fluctuations relative to each phase's own scale rather than absolute population events. That is pure circular reasoning.

Yet setting scope to `recording` alone is still insufficient. Without specifying reference phases, the threshold calibrates across all events in the recording, including drug phases; because different recordings can have different drug-exposure durations, calibration baselines diverge and cross-recording comparability breaks down again. The proper configuration sets `burst_reference_phases` to reviewed baseline phase labels so the threshold calibrates strictly on those phases.

The pipeline refuses silent fallbacks here and raises an error in all three failure cases:

| Condition | Behavior |
| --- | --- |
| Reference phases configured, but event table lacks a `phase` column | `ValueError` |
| None of the configured phases exist in that recording | `ValueError`, listing the phases actually present in the recording |
| Reference intervals are completely masked or shorter than one bin | `ValueError`, noting that no usable bins exist |

As documented in the code comments, silent fallback would calibrate one recording against a different reference than its peers, introducing a discrepancy completely invisible in summary tables. The output columns `threshold_scope` and `threshold_reference` record the exact calibration basis used (`phases:baseline_VEHICLE`, `all_recording_events`, or `event:<id>`)—copy these directly into your Methods section.

Two additional decisions belong to you. First, deciding which phases constitute baseline—they must be manually reviewed and free of saturation or perfusion artifacts, because the threshold for the entire recording rests on them. Second, setting `burst_min_participants` (default 3): this minimal floor prevents a single bursting unit from being called a network event when SUA counts are very low, but when hundreds of nodes are active, three participants do not constitute a meaningful "network burst" and the cutoff should be scaled up as a fraction of active nodes. One implementation detail to note: `_time_bin_edges` appends a trailing bin at the end of each valid segment that may be shorter than `bin_s`; its lower expected count only makes bursts at segment tails harder to detect and never creates false positives.

## 20.5 Edge Thresholds Are Descriptive

`descriptive_edge_threshold` (default 0.05) exists solely for visualization and descriptive graph summaries. The pipeline embeds this contract directly into the column names: `n_edges_at_descriptive_threshold`, `density_at_descriptive_threshold`, `transitivity_at_descriptive_threshold`, and `degree_at_descriptive_threshold` in the node table. Every column bearing that suffix describes "what the graph looks like under this conventional cutoff," not "statistically significant connections."

It is not a significance test because the pipeline runs no spike-jitter surrogates, constructs no permutation null distribution, and applies no multiple-comparison correction. The value 0.05 is simply a convenient readable convention unrelated to p-values; presenting it as a statistical significance threshold is the easiest claim in this chapter for a reviewer to overturn.

Primary conclusions should therefore rest on threshold-free metrics:

| Threshold-Free (Suitable for Primary Conclusions) | Threshold-Dependent (Accompanying Descriptive Summaries Only) |
| --- | --- |
| `mean_sttc` / `median_sttc` | `n_edges_at_descriptive_threshold` |
| `sttc_q95` / `sttc_q99` | `density_at_descriptive_threshold` |
| `mean_incident_sttc` (node table) | `transitivity_at_descriptive_threshold` |
| `positive_strength` / `max_incident_sttc` (node table) | `degree_at_descriptive_threshold` |
| `estimable_pair_fraction` (coverage) | `n_connected_components` / `largest_component_nodes` |

If you do report threshold-dependent quantities, the minimum requirement is a robustness check: rerun across several `descriptive_edge_threshold` values to verify that the direction of the effect does not flip, and report this check in the Supplementary Material.

Finally, observe the statistical hierarchy. Pairwise edge comparisons across several hundred nodes span 10⁴–10⁵ pairs; running uncorrected edge-wise tests lights up the screen with false positives. The proper sequence aggregates per-condition network metrics to the experimental unit (typically the brain slice) first, then performs statistical inference at the experimental-unit level—the exact same discipline as for spike endpoints.

---

# 21 The LFP Eligibility Gate: Why 300 Hz Recordings Cannot Be Used for LFP

This chapter covers the safeguard most likely to be dismissed as "unnecessary red tape": the data clearly contain low-frequency power, so why won't the pipeline let me compute delta? The answer is that those low-frequency components are not LFP, and no digital signal processing can turn them back into LFP. The pipeline accordingly enforces a gate that halts the entire stage—and on the override path that lets you bypass it, stamps "this is not standard LFP" onto every single output row.

> **Why cannot digital filtering rescue LFP under a 300 Hz high-pass filter?**  
> Hardware high-pass filtering occurs before the ADC and irreversibly alters components below the cutoff in two ways: frequency-dependent amplitude attenuation according to |H(f)| and phase distortion according to ∠H(f). A digital low-pass filter merely multiplies by another transfer function and cannot restore energy already pushed below the noise floor. True inverse filtering is equally untenable: you do not have the exact analytical transfer function of that specific hardware channel (RC tolerances and thermal drift are absent from datasheets), and amplifying the attenuated band amplifies in-band noise alongside the signal. Seeing nonzero power between 1 and 100 Hz is no proof of eligibility: finite filter roll-off, filter transients, low-frequency envelopes of synchronous AP waveforms, common-mode mechanical and perfusion motion, saturation recovery, and numerical leakage all leave energy in that band.

## 21.1 Acquisition-Time High-Pass Filtering Is Irreversible

It is important to distinguish this from digital preprocessing: whether filtering is reversible depends on *when* information is discarded. If you store broadband raw voltages, you can apply any number of digital bandpass filters afterward because the raw waveform remains on disk and you can always re-run with another band. By contrast, a hardware high-pass filter strips out low-frequency energy *before* digitization—that information never enters the stored file at all. This is acquisition-stage information loss, not an analysis-stage parameter choice.

`references/lfp-eligibility.md` states the physical reality after a 300 Hz hardware high-pass filter plainly: amplitudes below the cutoff are attenuated in a frequency-dependent manner, phases are distorted, the original low-frequency waveform cannot be identified from the stored signal, digital low-pass filtering cannot recover removed information, and inverse filtering without the exact analog transfer function merely amplifies noise. The MaxLab Live manual itself specifies that the Filter setting controls hardware-level high-pass filtering, recommending 300 Hz for action potentials and 1 Hz for low-frequency signals such as LFP—making this an experimental decision that must be taken at acquisition time, not an analysis setting.

The most common misjudgment looks like this: the file contains a routed continuous voltage stream sampled at 20 kHz, `spike_only=false`, `hpf=300 Hz`, and no second low-HPF stream. A quick spectral check reveals nonzero power below 300 Hz, leading someone to declare "the data are broadband." In fact, `spike_only=false` proves only that continuous voltage traces were saved to disk; it says nothing about whether they were acquired through a low hardware high-pass filter.

## 21.2 What the Eligibility Gate Checks

`assess_lfp_eligibility` takes three facts—hardware HPF, whether the file is spike-only, and whether a continuous stream exists—and returns a status dictionary without ever raising an exception; turning rejection into a hard stop is handled by `require_lfp_eligibility` and CLI `enforce_eligibility`. There are four possible statuses:

| status | Trigger Condition | eligible | permitted_outputs |
| --- | --- | --- | --- |
| `not_available` | `require_continuous_stream` is true, and spike-only or no continuous stream | False | Empty |
| `unknown` | Hardware HPF is None or non-finite | False | Empty |
| `candidate_wideband_for_lfp` | HPF ≤ `max_hardware_hpf_hz` (default 5.0) | True | Low-frequency waveforms, Welch PSD, band power, band timecourse, spectrogram, validated coherence |
| `not_valid_for_standard_lfp` | HPF > `max_hardware_hpf_hz` | False | 300 Hz-HPF residual audit, spike-band power, high-frequency envelope |

The check order is intentional: continuous stream first, HPF second. Because "having a continuous stream" is the fact most often misread as proof of LFP eligibility, screening it first prevents the HPF check from being treated as a secondary detail.

The `unknown` status merits special attention. When the header omits the HPF field or stores NaN, the gate does not assume "MaxOne probably defaulted to 1 Hz"—it rejects the recording and requires you to verify the acquisition settings. Fail-closed rejection is the right default here: guessing wrong invalidates a main figure of the manuscript, whereas verifying costs only checking one acquisition log.

`max_hardware_hpf_hz` defaults to 5.0 Hz, leaving generous margin above MaxOne's ~1 Hz LFP mode while reliably blocking the 300 Hz AP mode. Under `enforce_eligibility: true` (default), on an ineligible recording the CLI writes only `lfp_eligibility.json` and a run manifest marked `computed: false`, prints the rejection reason, and exits without creating any band-power tables:

```bash
axonflow lfp \
  --recording RECORDING.h5 \
  --recording-id RECORDING_ID \
  --events DERIVATIVES/metadata/events.csv \
  --channel-qc DERIVATIVES/recordings/RECORDING_ID/qc/channel_qc.parquet \
  --bad-intervals DERIVATIVES/recordings/RECORDING_ID/artifacts/bad_intervals.parquet \
  --output-dir DERIVATIVES/recordings/RECORDING_ID/lfp \
  --config maxwell_pharmacology.yaml
```

## 21.3 Mask-Aware PSD and Band Power

On eligible recordings, the LFP branch produces per-condition, per-channel absolute and relative power across declared bands (where the relative denominator is total power across `freq_min_hz`–`freq_max_hz`), channel-median PSD, band-power timecourses, and spectrograms. None of the default parameters are arbitrary:

| Parameter | Default | Rationale |
| --- | --- | --- |
| `filter_margin_ms` | 2000.0 | A 0.5 Hz high-pass filter settles on the order of seconds; SpikeInterface's 5 ms default margin causes each independently filtered window to start with edge transients, inflating delta power and leaving periodic seams in chunked spectrograms |
| `target_fs_hz` | 1000.0 | Decimation prior to spectral estimation; `freq_max_hz` must remain below the post-resampling Nyquist frequency, otherwise `build_lfp_recording` raises an error directly |
| `welch_segment_s` | 4.0 | Yields 0.25 Hz frequency resolution, giving enough frequency bins inside the 1–4 Hz delta band |
| `min_window_s` | 4.0 | Windows shorter than a single Welch segment cannot yield stable estimates and are dropped |
| `psd_chunk_s` | 60.0 | Caps the duration loaded per read so long recordings do not exhaust memory |
| `timecourse_bin_s` | 10.0 | Time bin width for band-power timecourses |

Masks are excluded through **window selection**. `valid_analysis_windows` first subtracts bad intervals from each condition, splits each clean segment into chunks no longer than `psd_chunk_s`, and discards windows shorter than `min_window_s`; Welch estimation runs independently on each valid window and combines them weighted by frame count. Zero-filling is never used at any stage.

Why zero-filling is forbidden: replacing masked intervals with zeros introduces step discontinuities at mask boundaries whose 1/f² power spectrum elevates the exact low-frequency bands you intend to measure; worse, those zeros enter Welch's constant detrending and bias each segment's mean. Zero-filling looks convenient, at the cost of injecting artificial energy straight into the frequency bands supporting your conclusions.

Band integration uses rectangular integration `df * sum(psd)` over the half-open interval `[low, high)` (valid whenever at least one frequency sample falls inside the band, avoiding double-counting or omitting shared band edges under strong decimation). Band-power timecourses follow the same logic: each time bin uses only its **longest** clean stretch, and if that stretch is shorter than one Welch segment, all band powers for that bin are set to NaN while `valid_duration_s` records why. Always inspect `valid_duration_s` alongside timecourse plots, lest a string of NaNs be misread as "activity vanished."

Spectrogram computation differs slightly and merits noting: it computes STFT power spectra independently for each channel in the selected subset, takes the cross-channel median in the **power domain** (preventing anti-phase oscillations from canceling out under time-domain averaging), and then sets any time column whose analysis window (± half `nperseg`) overlaps any bad interval to NaN while flagging it in `time_is_masked`. Thus PSD selects windows before computing spectra, whereas the spectrogram computes per-channel power first and masks afterward—and because the masking criterion is full window overlap, boundary columns are dropped cleanly rather than retained partially contaminated.

What you must decide is the referencing scheme. The default `reference: median` with `reference_scope: global` removes common-mode motion and perfusion artifacts, but it also removes genuinely globally synchronous LFP components—this is a trade-off, not a single correct answer, so choose it according to your biological question and state it in Methods. Frequency band boundaries must likewise be declared explicitly and carried alongside all outputs.

## 21.4 Residual Audits and Their Labeling

`enforce_eligibility: false` is the sole switch permitting spectral outputs on ineligible recordings, and its only legitimate use is exploratory auditing: "I want to inspect what the low-frequency residual in this 300 Hz recording looks like." In this mode, the CLI sets `output_class` to `300hz_hpf_residual` (instead of `standard_lfp` on eligible recordings) and writes it **row by row** into every output table—`lfp_channel_band_power`, `lfp_condition_psd`, `lfp_band_power_timecourse`, and `lfp_coherence`—as well as an array of the same name inside `lfp_spectrogram.npz`.

Why stamp every row instead of writing only a sidecar JSON? Consider a realistic failure path: someone runs a residual audit and copies `lfp_channel_band_power.parquet` into a summary folder while leaving `lfp_eligibility.json` behind. Six months later, another analyst loads the table in pandas, sees a `delta_relative` column, and feeds it as standard relative delta power into a disease-axis feature matrix. No step in that workflow raises an error, and the final figure's "elevated delta in the disease group" actually reflects differences in a 300 Hz high-pass residual. Row-level labels travel with the data; sidecars do not.

A hard gate enforces this downstream: as soon as `signatures._aggregate_lfp` detects any `output_class` value other than `standard_lfp`, it raises a `ValueError` stating that 300 Hz-HPF residual audit outputs must not enter phenotypic signatures. This is an exception, not a warning—warnings get buried in logs.

Naming conventions are equally part of the contract. Such outputs must be called `300-Hz-HPF residual`, `spike-band envelope`, or `common-mode residual`—never delta, theta, alpha, beta, or low-gamma. That rule applies uniformly to figure captions, axis labels, and table column descriptions.

## 21.5 Why Coherence Is Disabled by Default

The first reason is purely mathematical: magnitude-squared coherence estimated from a single Welch segment is identically 1.0 for any pair of signals, because |P_xy|²/(P_xx·P_yy) cancels algebraically when there is only one segment. Consequently, the seemingly natural approach—splitting an event into segment-length windows, computing coherence per window, and averaging magnitudes—yields perfect coupling everywhere, and hits hardest on heavily masked recordings with short valid segments, making the worst data look the most strongly coupled.

`compute_lfp_coherence` instead accumulates auto-spectra and cross-spectra across all valid windows of an event weighted by the number of segments contributed by each window, and forms coherence **once** from the pooled spectra. Events whose pooled segment count falls below `min_segments` (default 5) receive `mean_coherence = NaN` and `estimable = False`, while retaining the raw `n_welch_segments` count—letting you distinguish "too few segments to estimate" from "genuinely weak coupling."

The second reason is methodological: coherence is extraordinarily sensitive to the referencing scheme. Global median referencing strips away common-mode signals and underestimates genuine global synchrony, whereas omitting referencing lets common-mode artifacts drive coherence near 1 across nearly every channel pair. Coherence therefore defaults to `enabled: false`, requiring you to validate referencing and artifact policy for your biological question before turning it on.

One implementation detail should be stated candidly: the channel subset is selected at evenly spaced indices along `recording.channel_ids` via `np.linspace` (`channel_count` default 32), and channel ID ordering is not guaranteed to match spatial geometry. If you require a spatially uniform subset, select channels explicitly by `x_um`/`y_um` and verify their layout rather than assuming the default subset is spatially uniform. `max_pairs` defaults to 2000 and raises an error rather than subsampling when exceeded.

If you do report coherence, the minimum requirement is to report `n_welch_segments`, the referencing scheme, and separate estimates per frequency band—collapsing all bands into one number conceals the most informative structure.

---

## 21.6 Phase-Resolved Coupling: PAC and Spike-Field Phase Locking

Both opt-in stages `lfp-pac` and `spike-field` sit behind the exact same eligibility gate: a 300 Hz high-pass recording produces only `lfp_eligibility.json` and computes nothing, because the slow-wave phase they depend on was removed at the amplifier.

**`lfp-pac`** computes the Tort modulation index (MI). It bins the amplitude envelope of the fast band across 18 phase bins of the slow band to construct an "amplitude–phase profile"; MI is the Kullback–Leibler (KL) divergence of that profile from a uniform distribution. The pipeline outputs both the profile itself and the amplitude-weighted preferred phase—looking at MI alone misses cases where coupling strength stays constant while fast activity shifts from peak to trough. The profile accumulates across all unmasked windows of an event before MI is computed once, never bridges masked gaps, and trims `edge_trim_s` from both ends of every filtered window. The null distribution circularly shifts the amplitude envelope inside each window, preserving each signal's own spectrum while destroying their relative alignment.

**`spike-field`** computes phase locking of each manually reviewed unit to each frequency band: PPC (Vinck 2010, unbiased with respect to spike count), mean resultant vector length, preferred phase, Rayleigh screening, phase histograms, and a null distribution generated by circularly shifting field phase relative to the spike train. Two rules are hardcoded into the implementation:

- **Field phase is never taken from the unit's own electrode.** Action potentials bleed into the low-frequency band on the electrode that records them, manufacturing spurious phase locking across every band. Each unit is paired with the nearest valid channel located between `min_field_distance_um` (default `100.0` µm) and `max_field_distance_um` (default `300.0` µm) from its main electrode; units with no qualifying channel in that range are honestly reported as unestimable.
- **Cross-condition comparisons use `ppc_equal_n`.** Drug application alters firing rate; both the variance of PPC and the bias of resultant vector length depend on spike count, so each unit is resampled to its minimum spike count across events prior to comparison.

Keep four interpretive caveats in mind: the phase convention is 0° = peak and 180° = trough of the bandpass-filtered, referenced LFP, meaning referencing and polarity define what counts as a "peak"; non-sinusoidal slow waves carry harmonics that register as PAC, so inspect the phase profile and PSD before drawing conclusions; the Rayleigh test assumes independent spikes—an assumption violated by bursting—so it acts strictly as a screen while surrogate p-values provide the test; and neither channels nor units are biological replicates, so per-channel and per-unit tables are descriptive.

# 22 Spatial Waveform Maps and the Boundaries of Array Geometry

The greatest temptation of an HD-MEA is its coordinate grid. With 26,400 electrodes at 17.5 µm pitch, the array looks like a microscope image. This chapter addresses two topics: how to plot "what was recorded at each site" faithfully, and why coordinates on this map cannot be treated as anatomical coordinates.

> **Why cannot "the left side of the map is more active than the right" be written as "L5 is more active than L2/3"?**  
> Placing a brain slice onto an MEA subjects it to mesh compression, local stretching, rotation, translation, non-linear deformation, and folding along tissue edges. Of these distortions, only rotation and translation are rigid; the rest are not—meaning that even if you photograph the slice, anatomical registration errors caused by compression-induced non-rigid deformation can exceed the disease effect itself. Electrode coordinates are chip coordinates, not cortical coordinates; the mapping between them differs on every slice and is not reproducible.

## 22.1 What Each Electrode Recorded

The `array-waveform-map` figure does not ask "where is firing highest?" (that is a rate map), but "what do the waveforms recorded at each electrode position look like?" It renders a representative waveform glyph at every contributing electrode site across two separate panels.

Data entering this figure must clear four gates: spikes must satisfy `time_is_good` and `channel_is_good`, fall inside the reviewed event window named by `--window-label`, and lie in clean time after subtracting `bad_intervals`; electrodes must have `is_good` true in `channel_qc` and non-null `x_um`/`y_um` coordinates. If the requested window is completely masked, the function raises an error rather than drawing a blank figure.

Two sampling parameters control how much data each glyph represents. Electrodes below `min_spikes_per_channel` (default 100) are excluded from averaging—a dozen crossings cannot define a waveform shape. `max_spikes_per_channel` (default 24) sets the number of snippets drawn per electrode, selected evenly across the full window using `np.linspace` rather than taking the first 24: activity within a pharmacological phase is non-stationary, and taking the head would bias the entire map toward the first few minutes of the phase.

Source tables are written before plotting: `array_waveform_map_sites` (one row per glyph carrying true `peak_to_peak`, coordinates, and snippet count) and `array_waveform_map_waveforms` (a long-format table with one row per sample per glyph and `amplitude_unit`). Figures can therefore be re-rendered, recolored, or cropped elsewhere without re-reading the raw H5 file. One candid note: `random_seed` is logged in provenance, but subsampling above uses deterministic `linspace`, so changing the seed does not alter the result.

## 22.2 Shape Normalization: Amplitude Encoded Solely by Color

Every glyph is rendered at the same visual height (`glyph_height_um` default 86), leaving amplitude entirely to color. The reason is concrete: if glyphs were scaled by true amplitude, an electrode with one-tenth of the peak amplitude would collapse into a flat line, making it impossible to distinguish "weak but normal waveform shape" from "weak and pure noise"—a critical distinction when interpreting the margins of an HD-MEA.

Color uses `viridis`, with `vmin`/`vmax` normalized to the 5th and 95th percentiles of `peak_to_peak` within that view and `clip=True`. Consequently, colors saturate at both tails: the strongest 5% of electrodes share the exact same color, so you cannot read precise amplitudes off the colorbar. Exact values always reside in the `peak_to_peak` column of the sites table—read the table, never measure the plot, whenever quantitative comparisons are required.

Unit rules are equally strict. Only when the raw file header supplies a verified LSB are amplitudes scaled to µV and the colorbar labeled "µV"; otherwise everything stays in native ADC counts, the colorbar reads "ADC counts," and both `amplitude_unit` and `lsb_uv` are stored in metadata. When the CLI cannot read an LSB, it prints a notice and continues in counts. Never report counts as µV: counts are incomparable across gain settings, and once such a mistake enters a cross-batch summary table it is exceedingly difficult to track down later.

| Parameter | Default | Role |
| --- | --- | --- |
| `glyph_width_um` | 125.0 | Horizontal span of each glyph; directly governs visual crowding |
| `glyph_height_um` | 86.0 | Uniform plotted height of every glyph |
| `colormap` | viridis | Mapping from amplitude to color |
| `min_spikes_per_channel` | 100 | Minimum detection count for the MUA view |
| `max_spikes_per_channel` | 24 | Number of snippets extracted per electrode |

## 22.3 Differences Between the MUA View and the SUA View

The two panels differ in data source, spatial meaning, and defensible claims, and must never be interpreted interchangeably.

| | MUA View | SUA View |
| --- | --- | --- |
| Data source | Snippets triggered by vendor threshold crossings | Actual unit templates from postprocessing |
| Meaning of position | Coordinates of the electrode itself | Coordinates of the unit's main channel |
| Alignment | Each snippet realigned to its own trough, then median taken | No realignment (templates already aligned by sorter) |
| Amplitude source | Peak-to-peak of the median snippet | Normalized template shape multiplied back by measured `peak_to_peak_amplitude` |
| What can be claimed | Mixed activity recorded on that electrode | Waveform shape of a curated unit |
| What cannot be claimed | A single neuron | True spatial location of that unit |

Two easily overlooked steps happen on the MUA side. First, each snippet is extracted with `filter_margin_ms` (10 ms) of padding on both ends, passed through the same AP chain declared in `preprocessing`, and trimmed back—preventing filter edge transients from entering the displayed window. Second, each snippet is realigned to its **own** trough within ±`align_search_ms` (0.5 ms) before taking the median. This step is essential: vendor crossings timestamp the threshold crossing rather than the trough, so jitter of one to two samples is routine; averaging unaligned snippets smears out peaks and troughs, defeating the entire purpose of the figure. Taking the median rather than the mean protects against occasional malformed snippets.

The principle on the SUA side is "refit nothing." Templates are loaded from `unit_template_waveforms.parquet`, which stores peak-to-peak-normalized shapes, and multiplied back by `peak_to_peak_amplitude` from the waveform features table to restore measured amplitude; only when that parquet is unavailable does the code fall back to templates in the sorting analyzer. The quality gate is `--quality-tiers` (default `SUA_strict,SUA_lenient`, passing whenever either `quality_tier` or `quality_tier_enhanced` matches), and units with `waveform_metric_valid` false are excluded. All units are interpolated onto a shared time grid defined by the intersection of template time spans so that every glyph spans the exact same duration.

Position uses the main channel's coordinates rather than the estimated unit centroid, while `unit_x_um`/`unit_y_um` are recorded alongside in the sites table for comparison. Disagreement between the two is itself informative: a substantial offset indicates either a multi-electrode spatial footprint or an unstable centroid estimate.

## 22.4 Crowding Audit

`glyph_crowding` turns visual legibility into a reportable metric written to the `crowding` field of `array_waveform_map_summary.json`: `n_sites`, `median_nearest_um`, `min_nearest_um`, `overlap_fraction` (the fraction of sites whose nearest-neighbor distance is smaller than one glyph width), and `glyph_width_um`.

Plugging in the defaults reveals why this audit matters: MaxOne electrode pitch is 17.5 µm, whereas the default `glyph_width_um` is 125 µm. On a contiguously routed patch, the nearest-neighbor distance is 17.5 µm and `overlap_fraction` equals 1.0—meaning under default parameters, glyphs across the entire map draw right on top of one another. Such a map works for assessing coarse spatial distribution, but must never be used to read waveform shape differences at individual electrodes. Remedies include reducing `glyph_width_um`, cropping to a region of interest, or plotting a thinned subset of sites. This is a figure-composition choice that you must make; the pipeline reports the facts rather than deciding for you.

Drops are likewise explicit and counted. Electrodes with detections whose averaged waveform has a non-finite or ≤ 0 peak-to-peak amplitude are listed in `electrodes_dropped_flat_average` and counted in `n_electrodes_dropped_flat_average`; electrodes whose snippets all fall outside recording boundaries are counted in `n_electrodes_dropped_no_usable_snippet`; units with flat templates are recorded in `units_dropped_flat_template`. Keeping an unplottable row in the source table is worse than dropping it, but dropping it **silently** is worst of all—so the difference between `n_electrodes_above_spike_threshold` and `n_active_electrodes` is the exact discrepancy you need to account for.

The figure also plots QC-failed sites (orange ×) and a background layer of QC-passed sites (small gray squares), making it immediately visible from the map itself whether an empty region was unrouted or excluded by QC without having to look up tables.

## 22.5 Why Cortical Layer Assignment Is Not Performed

The physical boundary of ex vivo slice geometry is clear: once placed on an MEA, a slice undergoes mesh compression, local stretching, rotation, translation, non-linear deformation, and tissue-edge folding, making it impossible to map a given electrode stably onto L2/3, L5, or L6 across slices. The following analyses should not serve as core claims: exact layer-to-layer propagation, fixed inter-laminar directions of information flow, cross-slice comparisons of cortical layers assigned to specific electrodes, or any classifier relying on precise anatomical layer coordinates. Even with slice photographs in hand, non-rigid deformation induced by compression can produce anatomical errors larger than the disease effect itself.

What can be retained are spatial metrics invariant to rigid rotation and translation, falling into three main categories:

| Category | Metrics | Why Comparable |
| --- | --- | --- |
| Within-slice relative propagation | initiation-zone stability, recruited area, propagation speed / consistency, wavefront complexity, local-to-global recruitment, burst spatial spread | Compares relative spatiotemporal relationships rather than "propagating from layer X to layer Y" |
| Distance-dependent connectivity Connectivity(d) | short/medium/long-range connectivity, connectivity decay, local/global connectivity ratio | Uses only inter-electrode distances, invariant to global rotation and translation |
| Spatial organization | active area, active electrode density, spatial entropy, spatial autocorrelation, hub dispersion, module number, spatial fragmentation, network burst recruitment fraction | Characterizes whether activity is localized, fragmented, globally synchronous, or dominated by a few regions |

The only spatial partition in the pipeline is `spatial_split.py`, and its scope illustrates what constitutes a defensible spatial operation. `ElectrodeBoundary` defines a straight dividing line from a user-specified first-row electrode and last-row electrode (default array: 220 columns × 120 rows, 17.5 µm pitch) to separate two slices placed side by side on the same chip—a **declared experimental fact**, not an anatomical structure inferred from data. `annotate_channel_sides` outputs `array_row`/`array_column`, `boundary_x_um`, `signed_x_distance_um`, and `slice_side`; `annotate_unit_sides` independently assigns each unit's side from its own coordinates, compares that against its main channel's side assignment, and writes `side_assignment_agrees`. Units near the boundary where the two assignments disagree should be excluded or reported separately—the entire point of that column is to turn "what to do near the boundary" into an auditable decision rather than a hidden assumption. Note that `annotate_unit_sides` raises an error if any unit's main channel is missing from the channel mapping, preventing silent gaps in side assignment.

If you later do require laminar validation, use a combined validation strategy: define overall network phenotypes with the MEA, validate layer-specific cells using whole-cell patch clamp, perform post-recording fixation and immunostaining (NeuN, CUX1, CTIP2, TBR1, etc.) to assist localization, and acquire pre- and post-recording slice images for attempted non-rigid registration. Even after doing all of this, the resulting interpretation is more accurately termed *anatomically informed regional analysis* rather than *precise layer-resolved analysis*. That distinction in wording is not false modesty—it precisely states how far the evidence can reach.
