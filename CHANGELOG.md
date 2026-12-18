# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## 2.0.9

- Support SpikeInterface 0.103 and 0.104 quality metrics with explicit ISI parameters. Permit low cutoffs in the LFP path while retaining acquisition and AP frequency checks.
- Use the known 10-bit MaxWell ADC range for the DANDI 001132 Colab preset. Prevent baseline plateaus from triggering widespread clipping masks. Read dense NWB channels in storage blocks and reuse memory for valid-time noise estimation.
- Add mask-aware waveform review with signed morphology, single-spike examples, stability, neighbor and refractory evidence. Keep manual decisions separate from automated diagnostics.
- Keep subjects intact when small stratified folds lose a class. Report the missing bundle lock consistently during downstream preflight.
- Add a Colab benchmark with native MaxWell checks, manual review by default, explicit bypass reporting and a negative control that checks for a stale bundle hash.

## 2.0.8

- **Publication Plotting Engine & Multi-Panel Recipe Dashboards**:
  - Added `maxone_mea.downstream.plotting` (`OKABE_ITO_PALETTE`, `build_cohort_palette`, `publication_style_context`, `despine_axes`, `place_smart_legend`, `save_publication_figure`, `plot_paired_trajectory_and_shift_panel`, `plot_raster_and_dual_psth`, `plot_waveform_and_array_atlas`, `plot_unified_group_comparison_grid`), delivering 300-DPI PNG + editable SVG figures with deterministic cohort colors, outside legends for >=4 strata, explicit replicate counts (`n=`), and despined Nature/Neuron typography.
  - Upgraded all 4 standard downstream recipes (`washin-washout`, `dose-response`, `blocker-challenge`, `cohort-compare`) in `recipes/standard_recipes.py` from 1-panel line charts to 2-panel trajectory + box-strip publication dashboards.
- **Unified Methodology-Locked Cohort Comparison Engine**:
  - Added `ComparisonSpec` and `run_unified_cohort_comparison` (`maxone_mea.downstream.comparison`) locking one uniform specification (`comparison_methodology_lock.json`: `quality_tiers`, `entity_reducer`, `baseline_transform`, `detrend_method`, cohort-wide uniform statistical test family, Kruskal-Wallis omnibus when >=3 independent strata exist, tiered BH-FDR, and Okabe-Ito color palette) across every group, arm, phase, endpoint, table, and figure.
  - Added `reducer="median" | "mean"` alias validation to `SubjectInferenceEngine.aggregate_to_inference_units`.
- **Preflight Inspector, First-Pass-Valid Custom Sessions & `mea resume` Network Auto-Computation**:
  - Added `inspect_bundle_capabilities` and `format_bundle_inspection_markdown` (`maxone_mea.downstream.preflight`) for sub-second auditing of cohort replicate counts `N`, pairing topology, multi-dose phases, 0-SUA slices, stimulus pulses, LFP eligibility, and pre-filled CLI commands.
  - Added `CustomAnalysisSession` (`maxone_mea.downstream.session`) and explicit `declared_subset_scope` (with mandatory `rationale`) validation in `downstream/_validator_checks.py` so bespoke user/AI scripts pass `validate_custom_analysis_dir` on the first run without weakening silent-drop detection.
  - Upgraded `mea resume` with `--with-network/--no-with-network` (default `True`) to automatically compute per-recording `network` burst and STTC tables before locking `bundle_lock.json`.

## 2.0.7

- **PyPI Packaging, Namespace Identity, Security & CLI Hardening**:
  - Renamed PyPI distribution to `axonflow-mea` (avoiding collision with the unrelated third-party `axonflow` PyPI package), added `axonflow-mea` CLI entrypoint and `import axonflow_mea` alias alongside `axonflow` and `maxone_mea`, added PyPI classifiers/keywords and PEP 561 `py.typed` markers, relaxed `spikeinterface` dependency from `spikeinterface[full]==0.103.0` to `spikeinterface>=0.103.0,<0.105` (eliminating forced `cuda-python` and unused hub/widget extras), added GitHub Actions CI, and updated `README.md` with PyPI install docs and absolute GitHub URLs.
  - Fixed `_AxonFlowAliasFinder` insertion order (`sys.meta_path.insert(0, ...)`) so nested subpackage imports (`axonflow.core.bundle`, `axonflow_mea.downstream.exposure`, `maxone_mea.*`) share exact single-instance module and class identities.
  - Fixed arbitrary directory deletion vulnerability in `cli.py` LFP `cache_processed_recording.folder_name` via `safe_name()` + symlink + `is_relative_to(output_dir)` confinement, escaped integer counts in `cli_human/reports.py`, tightened `_py_env()` repo detection and clean `CalledProcessError` handling in `cli_human/commands.py`, and hardened `cli_human/excel_sheet.py` (`MM:SS` negative/out-of-range validation, formula error `#REF!`/`#DIV/0!` rejection, and `posixpath.normpath` worksheet target normalization).
- **Upstream Electrophysiology, LFP, Waveform & Network Accuracy**:
  - Upgraded `postprocessing.append_valid_time_quality_metrics` to isolate per-unit local `bad_intervals` + `pulse_blank_intervals` and subtract censored `isi_violations_min_ms` dead-time in `n_masked > 0` Hill (2011) recounts.
  - Hardened `lfp_coupling.modulation_index_from_profile` to return `NaN` on unobserved phase bins and upgraded `compute_spike_field` with per-channel local `bad_intervals` grouping + `pulses` masking matching `compute_pac`.
  - Added pre-inversion axonal/compartment metadata (`pre_trough_positive_peak_ratio`, `waveform_compartment_putative`), multi-electrode axonal propagation speed (`footprint_propagation_velocity_m_per_s`, `footprint_propagation_r2`), and optional `exclude_positive_inverted_from_somatic_fit` gating in `celltypes.py`; fixed `bundled_workflows/analyze_sua_detailed.py` waveform inversion parity, per-unit/pulse exposure alignment, and 0-SUA empty-concat guards.
  - Fixed `bundled_workflows/analyze_sua_functional_coupling.py` extended-lag (`±110 ms`) exposure-corrected hollow-Gaussian convolution, `0/0` silenced-source `NaN` handling (preventing fake disinhibition), and estimable-pair filtering in `summarize_disinhibition_motif`.
  - Added optional rate-adaptive intraburst ISI ceiling (`burst_isi_median_factor`) across `features.py`, `activity_clusters.py`, and `ExposureClock`, plus per-pair local channel masking (`unit_channels`) in `network.compute_sttc_edges`.
- **Downstream Primitives, Signatures, Recipes & Exit Validator Fixes**:
  - Fixed deterministic `RuntimeError` in `ExposureClock.measure_spike_trains` on multi-recording `windows` (`len(win_df)`), partial-window `estimable` denominators, and per-channel `estimable` isolation.
  - Fixed `signatures.build_phenotype_matrix` silently dropping `"treatment_arm"` on `inference_unit_level`, enabled split-subject donor baseline aggregation & OOF off-axis distance updates in `fit_disease_signature`.
  - Bounded `baseline_washout_linear`/`loglinear` extrapolation in `downstream/baseline.py`; upgraded `SubjectInferenceEngine.score_drug_rescue_trajectories` with fold-local, group-specific baseline median imputation, continuous neurotoxic silencing penalty (eliminating the `0 -> 0.75` boundary cliff), small-$N$ `healthy_sync_mad` floor (`0.02`), fail-closed explicit `activity_floor_column`, and matched partially-paired DiD summary subsets.
  - Upgraded `EvokedResponseExtractor` & `blocker-challenge` with per-channel masking + `clean_only=True` spikes + `expected_analysis_labels`, and upgraded `dose-response` 3PL Hill fitting to fit subject-level observations with `r_base`-invariant relative responses and `minimum_n_for_test` SE gating.
  - Promoted `classify_semantic_stage` to public API in `downstream/validator.py`, fixed false rejections of `cluster_downstream` (`n_pairs=0`), `blocker-challenge` stage tables, repeated-measures LMM (`n_obs` alongside `n_subjects`), and GMM `posterior_probability`, and closed regex/column bypasses (`p`, `welch_p`, `tost_p`, `causal_inhibitory_p`, `source_unit_id`, `group_first`/`group_second`).
- **Real-Data Large-H5 Performance, Dirty-Protocol Hardening & Full English Internationalization**:
  - Added enlarged 64 MB HDF5 chunk caching (`_open_h5_read`) across `io.py`, `vendor_spikes.py`, and `stim_blanking.py`, plus O(1) header/pulse readers in `cli_human/excel_sheet.py` (`_measure_h5_quick`) and `stim_blanking.py` (`_read_h5_frame_header`), reducing `mea init` + `mea compile` on multi-hour 32–56 GB MaxOne `.raw.h5` recordings from minutes to sub-second execution.
  - Filtered MaxLab Live internal `.swlib` HDF5 files, derived clean `recording_id` values and pre-populated multi-dose phases from assay folder names (`excel_sheet.py`), added leading-zero inline concentration parsing and prefix-safe typo recovery with explicit warnings (`events.py`), and added adaptive long-recording sampling budgets in `drift_audit.py`.
  - Fixed `BaselineAnchor.from_events` condition-level baseline fallback to exclude settle/washout/post-drug rows, excluded `pre_baseline_settle` roles from dose/post contrasts in `recipes/standard_recipes.py`, accelerated `ExposureClock.measure_spike_trains` with shared bad-interval caching and `np.searchsorted`, added single-pass `extract_spike_frames_by_unit` in `sorting.py` (wired into `core/bundle.py` and `features.py`), and cached sliding-window clean-duration & curated-roster checks in `downstream/_validator_checks.py`.
  - Internationalized `README.md`, `qc_report.html`, `summary_report.html`, interactive `spike_waveform_review.html`, stage dependency flowcharts, and the 28-chapter learning manual to English.

## 2.0.6

- **Upstream Electrophysiology, Masking, LFP, Drift & Celltypes Hardening**:
  - Added per-unit local `bad_intervals` isolation (`unit_channels`) and pre-merged overlapping `pulse_bad` macro-gap accounting in `features.py`, `cli.py`, `downstream/exposure.py`, and `recipes/standard_recipes.py` via `CanonicalMEABundle.unit_channel_map()`.
  - Subtracted `pulses` dead-zones cleanly in `activity_clusters.py` (`_baseline_clean_intervals` & `compute_baseline_activity_features`, separating `rate_intervals` vs `isi_intervals`) and wired `--pulses` & sibling `stim_pulses.parquet` resolution into `cluster-baseline-activity` / `cluster-hierarchical-taxonomy`; defaulted `mea network` to exclude `duplicate_candidate_exclude` units (with `--include-duplicate-candidates` opt-out).
  - Passed `filter_margin_ms` to `spre.bandpass_filter`, added chunk-padded linear anchor bridging (`bridge_mode="local_bridge"`) for native Kilosort4 `apply_signal_processing=False` mode in `preprocessing.py`, re-pinned blanked cores after `apply_ap_signal_processing` in `postprocessing.py`, upgraded valid-time ISI violation counting to exact multi-lag pair counting via `np.searchsorted`, preferred `snr_valid_noise` in `unit_score` and `waveform_review.py`, and added secondary axonal-split duplicate gating (`sim >= 0.80 & coinc >= 0.80`) plus `split_drift_candidate` diagnostics.
  - Enabled monotonic `frame_nos` remapping with `bad_intervals` and dropped-frame spike masking in `vendor_spikes.py`, added `pulse_duration_ms` onset+offset blanking & Becquerel offset step auditing + dropped-frame event remapping + trace-scale-adaptive analog flat-top settling tolerances in `stim_blanking.py` and `intervals.py`, fixed multi-H5 `raw_frame_stop_exclusive` span summation and air-gapped/read-only-`$HOME` MaxWell plugin fallback in `io.py`, added unsigned-ADC negative-input guard + `multi_h5_concat_seam` masks + 50 ms local baseline `flat_top_clipping` in `artifacts.py`, and replaced trace hard-splicing with linear span bridging before `sosfiltfilt` in `qc.py`.
  - Added LFP-RMS reference channel screening (`max_lfp_rms_quantile=0.50`) and `hardware_hpf_hz` / `bands_below_hardware_hpf` annotations in `lfp.py`; enforced Aru et al. (2015) PAC sideband bandwidth (`amp_bw >= 2 * phase_high`), independent per-channel / per-unit surrogate shifts, per-channel local `bad_intervals` grouping, and post-Hilbert brief-pulse sample masking in `lfp_coupling.py`.
  - Upgraded `drift_audit.py` (single-pass peak/amplitude detection, evenly strided clean-span sub-chunks, `-5σ` XY CoM weighting, `pharmacology_confound_no_washout` disclosure), `celltypes.py` (parabolic sub-sample trough alignment + duplicate-free PCA/GMM fitting with full assignment projection), `waveform_review.py` (2D spatial footprint mini-SVG, bulk duplicate-marking button, unreviewed-duplicate banner), and `network.py` (Numba-accelerated STTC pair helpers, `max_pairs=1_000_000` default, `continuous_mad` option, `sttc_rate_variance_warning`).
- **Downstream Statistics, Core Validator, Security & Practicality**:
  - Upgraded `signatures.py` to preserve `treatment_arm` and score training-cohort subjects with held-out outer-CV models (`disease_probability_insample` retained as audit column), hardened `cluster_downstream.py` (`aitchison_permanova` 0-candidate NaN handling + `effective_n >= 4`, `p_logit_ttest` companion column), hardened `EvokedResponseExtractor` (all-pulse + neighbor-blank PSTH masking) and `ChallengeKineticsExtractor` (sustained post-peak collapse requirement), added `firing_rate_hz_mean` + Wilcoxon `n_nonzero` gating + full partially-paired DiD metrics + strict `activity_floor_column` & stronger silencing penalty in `SubjectInferenceEngine`, and separated primary vs secondary BH-FDR tiers + baseline `0 nM` + mean-rate Hill fallback + 3-parameter Hill bound checks + `strata_hill_fits` + paired `chemical_challenge` detection in `recipes/standard_recipes.py`.
  - Moved the canonical exit-contract validator into `maxone_mea.downstream.validator` (Zero-Fork single source of truth shared by `mea report` and `AxonFlow-Agent`), expanded inferential column checks (`t_stat`/`z_stat`/`f_stat`/`chi2`/`bf10`/`is_significant`), tightened mask-exact `valid_duration_s` tolerance (`max(0.05, 1e-3 * dur)`) with per-unit channel clock support, converted `maxone_mea.downstream.__init__` to PEP 562 lazy loading (avoiding eager `sklearn` import), and added `validate_custom_analysis_dir` quarantine + recursive `@media`/`@supports` CSS scoping + 100-row table display with truncation notices in `cli_human/reports.py`.
  - Hardened `cli_human/excel_sheet.py` with streaming actual-byte zip-bomb caps, UTF-32 XML `DOCTYPE`/`ENTITY` detection, uncached Excel formula rejection, `pulse_duration_ms` template support, `<donor>_(slice|s|well|rec|chip)<N>` auto-inference, and placeholder `subject_id` warnings/banners with opt-in `--strict-subject-ids` and `--allow-partial-coverage` on `mea precheck`/`upstream`/`resume`; added `axonflow` import alias (`src/axonflow/__init__.py`), recursive `extends:` resolution for `override_path` in `config.py`, string preservation for `group`/`treatment_arm`/`condition`/`phase` in `contracts.py`, and removed unused `pydantic` dependency.

## 2.0.5

- **Upstream Electrophysiology, Multi-H5, Stimulus Blanking & Cache Hardening**:
  - Moved `wrap_stimulus_blanking_recording` ahead of `spre.unsigned_to_signed` and `spre.center` in both `preprocessing.build_ap_recording` and `lfp.build_lfp_recording`, added a native-ADC domain guard (`use_adc_rails` with mid-scale check) plus unified analog flat-top & next-pulse-bounded RC slew-tail recovery scanning in `stim_blanking.apply_stimulus_pulse_blanking`, wired `preprocessing.stim_blank_before_ms`/`stim_blank_after_ms` into `cli.py` and `excel_sheet.py`, filtered MaxLab text notes/markers in `extract_maxwell_h5_pulses`, and wired `split_recording_paths` / `_default_recording_id` across `resolve_stimulus_pulses`, `preprocessing`, `artifacts`, `qc`, `sorting`, `postprocessing`, `drift_audit`, `vendor_spikes`, and `cli`.
  - Fixed `_check_events_binding` for `;`-joined multi-H5 paths by inspecting `manifest["metadata_inputs"]["events"]` first, verified cross-segment `gain` / `lsb_volts` consistency in `io.py`, mapped dropped-frame vendor spikes monotonically via `searchsorted(frame_nos, frames)` with fixed `.intervals.pulse_blank_intervals` exclusion and schema-valid empty DataFrame on 0 in-range spikes, and added `--pulses` forwarding across `qc`, `vendor-mua`, `drift-audit`, `precheck`, `postprocess`, and `run_mea_pipeline`.
  - Hardened `qc.py` (pulse frame exemption in `compute_sampled_qc`) and `artifacts.py` (300-Hz HPF `rms_hpf_count` screening/demotion, plus pulse-clipped tail protection so brief stimulus RC tails never trigger wide hard masks across `>=20 Hz` trains while macro saturations remain masked), added 0-unit `SortingAnalyzer` guard and full preprocessing/postprocessing/pulses cache fingerprinting in `postprocessing.analyze_sorting` (`analyzer_fingerprint.json`), recorded resolved `duration_s` in `sorting.run_sorting`, batched MUA waveform reads on QC-good channels in `array_waveform_map.py`, raised `spike_field.min_field_distance_um` default/fallback to `100.0` µm, appended `-dirty` in `provenance.pipeline_git_commit()`, and hardened `waveform_review.py` HTML/JSON/CSV escaping and `(recording_id, unit_id)` duplicate scoping.
- **Downstream Statistics, Evoked Kinetics, Signatures & Standard Recipes**:
  - Fixed `detrend_rundown` (`baseline_washout_*`) positional indexing on non-`RangeIndex` DataFrames and `ExposureClock` sliding-window baseline resolution (`_resolve_baseline_mask`), upgraded `vehicle_cohort_curve` to 3-stage `recording -> experimental_unit -> subject` rollup; hardened `audit_stationarity` and `verify_terminal_viability` on 0-unit / 100%-masked edge cases; emitted full canonical schemas on 0-entity returns in `exposure.py` and `evoked.py`.
  - Fixed `EvokedResponseExtractor` & `ChallengeKineticsExtractor` for `>=20 Hz` (clipped first-pulse pre-window fallback), `>=125 Hz` (`syn_observable = False` / `NaN`), gap-segmented multi-trial `paired_pulse_ratio`, response-window-scoped `peak_psth_hz`, and honest `NaN` recruitment/depolarization-block fractions on unobservable/masked windows; exported public `bh_adjust`; added exact finite-sample signed-rank p-values with zero-tie pre-filtering (`_wilcoxon_two_sided_exact_ties`) across `inference.py`, `group.py`, `signatures.py`, `cluster_downstream.py`, and `standard_recipes.py`; added split-donor multi-group pairing, block-stratified rank permutation tests for partially-paired `difference_in_differences`, and leave-one-healthy-subject-out (LOO) Mahalanobis calibration in `score_drug_rescue_trajectories`.
  - Hardened `signatures.py` (observable active fractions over `.dropna()`, `>=0` non-negative `floor_clamped_silencing_suspect` TTX guard, `final_sign != 0` `stable_nonzero_feature`, and frozen `healthy_baseline_off_axis_q95` persistence for external disease-only scoring), `network.py` (`channel_is_good` MUA filtering, clipped event bounds, valid-interval filtering, and `auto_baseline_events` threshold calibration), `group.py`, `response_patterns.py` (`ExposureClock` `phase` merge safety), `celltypes.py` (`waveform_valid` PCA outlier guard + optional `subject_id` LORO via `--recordings`), `cluster_downstream.py` (`--paired` longitudinal cross-phase support + zero-variance `ttest` guard + `NaN` CV2 preservation + `--label-column` forwarding), and `recipes/standard_recipes.py` (role-verified `washin-washout` Vehicle arm alignment, positive-control viability BH-FDR isolation, linear-relative 3PL Hill EC50/IC50 with boundary-hit guard in `dose-response`, 0-unit cohort guard + smart `healthy_group` default + `hodges_lehmann_difference` in `cohort-compare`, and SVG title escaping).
- **CLI, Excel Safety, Bundle Security, SVG Whitelist, Manual & Packaging**:
  - Hardened `contracts.read_table` to preserve literal `"NA"` (e.g. Noradrenaline) and leading-zero IDs (`slice_id`, `channel_id`, `train_id`, `pulse_id`) while keeping empty cells `""` as `NaN`, downgraded split-subject multi-group to warning for intentional paired-donor designs, and enforced `safe_name` on `recording_id`.
  - Protected `excel_sheet.py` with `@` text formatting, explicit `datetime.time`/`datetime.datetime` rejection (including stdlib fallback `xl/styles.xml` time-format auditing), unconditional pre-`openpyxl` ZIP-bomb and Expat UTF-8/UTF-16 XML `DOCTYPE`/`ENTITY` preflight auditing, atomic CSV/manifest writes, `hpf_hz` persistence into compiled `recordings.csv`, and `source_sheet_sha256` freshness detection wired into `mea upstream` and `mea resume`; persisted custom `--config` across `mea precheck`/`upstream`/`resume`; fixed `mea clean` / `cache_cleaner.py` unified single-JSON contract (`applied`, `total_gib`, `deleted`), `methods_draft.md` `hpf_hz` fallback and 0-SUA subject disclosure, 0-unit review auto-apply, `--healthy-group`/`--disease-group`/`--treatment-arm`/`--output-dir` on `mea analyze`, full integrity/freshness reporting in `mea status`, and exit-code `1` in `mea doctor`.
  - Enforced unconditional path confinement in `CanonicalMEABundle` (even when `verify_hashes=False`), exposed `CanonicalMEABundle.waveform_features()`, added `os.fsync` on `bundle_lock.json`, added `extends:` cycle detection in `config.py`, hardened XML `ElementTree` SVG sanitizer in `reports.py` (including CSS escape blocking, strict `url(#id)` validation, and `<svg>` root-ID selector scoping), wired `drift-audit` into `run_mea_pipeline.py`, fixed `bundled_workflows/` package imports and `scripts/cleanup_prepared_cache.py` bootstrap, refreshed the 28-chapter Chinese learning manual (`docs/parts/*.md`) to v2.0.5, added MIT `LICENSE`, completed `pyproject.toml` metadata, synced `environment.yml`, and completed `MANIFEST.in` for self-testable sdists.

## 2.0.4

- Rebranded the standalone toolkit and companion AI agent repositories to **AxonFlow** (`axonflow`, providing both `axonflow` and `mea` CLI entry points) and **AxonFlow-Agent** (`axonflow-agent`).
- Added backward window tiling (`anchor="end"`) and explicit `is_partial_window` tagging to `ExposureClock.build_sliding_windows`, and anchored baseline sliding windows backward from `drug_onset_s` in `AxonFlow-Agent/playbooks/sliding_window_pkpd.py` so non-multiple baseline durations (e.g., 100 s, 105 s with 30 s step) preserve exact full-window alignment (`[-90,-60)`, `[-60,-30)`, `[-30,0)`), isolate leading partial remainders with unique span-encoded `bin_rank` labels, and never suffer rounding collisions.
- Hardened `detrend_rundown(..., method="vehicle_cohort_curve")` in `downstream/baseline.py` to verify actual relative window bounds (`epoch_rel_start_s`, `epoch_rel_stop_s`) / duration against the Vehicle reference curve, marking mismatched spans as `unmatched_window_span_mismatch` with `NaN`, and weighting Vehicle reference curves equally by biological subject when `recordings_metadata` is supplied.
- **Upstream Electrophysiology & Closed-Loop QC Hardening**:
  - Reordered `lfp.build_lfp_recording` to apply stimulus blanking and LFP bandpass filtering before cross-channel referencing (preventing CMOS DC offsets from corrupting CMR/annulus references), precomputed `local_annulus` ring indices, clipped out-of-bounds spans in `compute_band_timecourse`, made `identify_off_tissue_reference_channels` honestly report `mua_verified`, and wired `channel_qc_effective.parquet`, sibling MUA/pulses, unreferenced synchrony-cancellation auditing, and optogenetic Becquerel auditing across CLI stages.
  - Hardened `artifacts.py` pulse exemption so long saturations overlapping a stimulus pulse are no longer silently exempt, and included `flat_top_clipping` in default `hard_mask_candidate_reasons`.
  - Upgraded `drift_audit.py` to O(1)-window 2-pass streaming, fixed `vendor_mua_hz` channel filtering, prevented splice-boundary fake peaks, and excluded depolarizing challenge/viability windows from drift verdicts.
  - Added lazy SpikeInterface preprocessor guards (`lfp.py`, `stim_blanking.py`, `preprocessing.py`), exact `frameno`-indexed H5 pulse extraction, outward rail recovery scan during stimulus blanking, `float32` sorting dtype for non-Kilosort sorters, `amplitude_cutoff_reference_span` challenge protection, `recording_id`-filtered `vendor_spikes.py`, 300 Hz HPF MAD estimation & NaN-preserving `robust_z` in `qc.py`, dynamic MaxWell H5 datastore discovery in `io.py`, and exact waveform review time axes.
- **Downstream Statistics, Network, Taxonomy, CLI & Agent Hardening**:
  - Added `macro_bad_intervals` / `isi_clean_spans` and `min_burst_spikes=3` to `ExposureClock`, eliminated post-drug leakage in `BaselineAnchor.normalize_features`, added transient sliding-peak viability detection to `verify_terminal_viability`, and fixed `EvokedResponseExtractor` shared-masking + `blank_before_ms` handling.
  - Hardened `SubjectInferenceEngine` (non-endpoint column exclusion, 3-stage `recording -> experimental_unit -> subject` rollup, `group.py`/`signatures.py` slice-level pseudoreplication guards, stratified `paired_contrasts` with exact Walsh-average `hodges_lehmann_delta` and `minimum_n_for_test` gating, `difference_in_differences` `N >= 4` floor, and `score_drug_rescue_trajectories` OOF `prob_pre` + LOO Ketamine reference + sign-aware worsening).
  - Fixed `network.py` STTC boundary (`+1.0`), `NaN` density on zero estimable pairs, and event-wide burst thresholds; fixed `celltypes.py` trough-first overshoot inversion, single-recording trough-aligned PCA, and noise-thresholded `spatial_spread_um`; added post-QC eligible subject gating in `hierarchical_clusters.py`, exact F-distribution CIs & multi-recording merge safety in `response_patterns.py`, and path-traversal protection + `quality_tier_enhanced` checks + atomic lock writes in `core/bundle.py`.
  - Updated standard recipes (`washin-washout` default `detrend=False` + stratification + Vehicle DiD, `dose-response` optional `concentration_nM` + cohort Wilcoxon + 4PL Hill EC50, `chemical_challenge` blocker stats, `cohort-compare` log2FC + full-table BH), hardened `excel_sheet.py` / `cache_cleaner.py` / `reports.py` (SVG sanitization & ID scoping, actual manifest filter parameters, `__version__`, verified custom-analysis discovery) / `config.py` / `provenance.py` / packaging (`matplotlib>=3.8`), and hardened `AxonFlow-Agent` (`validate_custom_analysis.py` recursive discovery, regex inferential detection, summary pseudoreplication & underpowered p-value checks, firing-rate arithmetic check, and all three playbooks).

## 2.0.3

- Fixed Vehicle cohort rundown alignment in `downstream/baseline.py` (`detrend_rundown(..., method="vehicle_cohort_curve")`) and `maxone-mea-skill/playbooks/sliding_window_pkpd.py` so Vehicle matching enforces stage-aware coordinates (`pkpd_epoch` + phase-anchored `epoch_bin_index`, with baseline anchored backward to `drug_onset_s` and drug/washout anchored forward to each epoch's declared start), preventing cross-stage pairing across unequal baseline lengths, unequal drug durations, or artifact gaps, and reporting explicit `vehicle_match_status` (`matched` vs `unmatched_no_vehicle_window_in_stage`).
- Fixed `cli_human/reports.py` (`build_methods_draft`, `generate_summary_report_html`, `_recipe_binding_status`) to run full `load_canonical_bundle(verify_hashes=True)` verification against every locked metadata file and required recording artifact; if any locked file is modified without re-freezing, reports display `BUNDLE INTEGRITY FAILED`, withdraw dependent statistical tables/figures, and retract `hash-verified` Methods statements.
- Made `recipes/standard_recipes.py` (`run_standard_recipe`) build the complete new recipe directory (including `recipe_summary.json` and `run_manifest.json`) inside a sibling staging folder and commit via atomic directory swap with automatic rollback on failure, ensuring pre-commit or mid-commit I/O errors never destroy previously valid results.

## 2.0.2

- Fixed 0-row `bad_intervals.parquet` schema in `artifacts.py` (`merge_intervals` / `build_bad_intervals`) so clean recordings with zero detected artifacts still materialize canonical columns (`bad_interval_id`, `recording_id`, `channel_id`, `start_s`, `stop_s`, `duration_s`, `reason`, `source`) and pass `freeze_canonical_bundle`.
- Enforced full-recording artifact scan gating in both `freeze_canonical_bundle` and `mea upstream` (`full_recording_scanned is True` and `scan_duration_s` covers `recording_duration_s` and `max(events.stop_s)`), blocking partial scans (`--max-duration-s`) from being locked or skipped as full-length masks.
- Hardened `freeze_canonical_bundle` and `unit-features` so archived bundles without live `sorting/` still verify per-unit spike counts against `features/run_manifest.json` (`output_fingerprints` / `unit_spike_counts`) or curated `quality_metrics.num_spikes`, blocking missing/truncated spike files from being turned into 0 Hz silent units while keeping verified 0-spike units intact.
- Unified baseline phase semantics in `cohort-compare` before group discovery so groups with distinct baseline phase labels (e.g. `baseline_Sham` vs `baseline_SNI`) are never dropped, and raised explicit `ValueError` on nonexistent `treatment_arm`, `healthy_group`, or `disease_group` arguments.
- Cleared stale recipe outputs before re-running `run_standard_recipe`, and bound `methods_draft.md` and `summary_report.html` to the current `bundle_lock.json` SHA-256 so stale pre-refreeze recipes are excluded from past-tense Methods claims and replaced with explicit warnings.
- Fixed `KeyError: 'firing_rate_hz_baseline'` in `BaselineAnchor.normalize_features` and `detrend_rundown(..., method="vehicle_cohort_curve")` when normalizing tables that already carry baseline columns.
- Tightened `maxone-mea-skill/scripts/validate_custom_analysis.py` to check per-subject `(inference_unit_id, analysis_label)` completeness (`MISSING_SUBJECT_STAGE_PAIRS`), catching single-subject/single-stage row deletions.
- Resolved bare bundled config names (`--config maxwell_pharmacology.yaml`) inside `bundled_workflows/run_mea_pipeline.py` and `mea precheck`/`mea upstream` before hashing or spawning child stages.
- Enabled `mea upstream` and `provenance.stale_manifest_config` to reuse compatible `prepared_ap` binaries across sorters (e.g. switching from failed `kilosort4` to `--sorter mountainsort5`) or safely rebuild incompatible/stale `prepared_ap` and aborted incomplete `sorting/` directories without touching other sorters' `spikes/*` results.
- Fixed relative `extends:` resolution precedence in `config.py` (`resolve_config_path`) so a declaring config's own directory always takes precedence over the caller's current working directory.

## 2.0.1

- Fixed `SpikeInterface 0.103.0` preprocessor base imports (`spikeinterface.preprocessing.basepreprocessor`) and promoted `TaperedBlankingRecording`, `StimulusBlankingRecording`, and `CustomLfpReferenceRecording` to top-level multiprocessing-serializable classes (`to_dict()` / parallel `write_binary_recording`).
- Preserved stimulus `--pulses` across `precheck` and `upstream`, cleaned stale `pulses.csv` / `stim_pulses.parquet` when protocols clear pulses to zero, and wired `--events` + event fingerprints into `postprocess` so depolarizing-challenge unit curation protection activates from project drivers.
- Packaged YAML configs (`bundled_configs/`), workflow drivers (`bundled_workflows/`), and cache cleanup inside the `maxone_mea` wheel, and wired `--sorter` overrides across `prepare`, `sort-prepared`, `upstream`, `status`, and `resume`.
- Hardened `freeze_canonical_bundle` and `mea resume` to require `bad_intervals.parquet` + `artifact_scan_summary.json` on every recording and re-extract/reject stale `sorted_unit_spikes.parquet` after manual waveform re-curation.
- Fixed `SubjectInferenceEngine` zero-exposure `active_entity_fraction` (`NaN` instead of `0.0`), fold-local `RobustScaler` fitting during baseline disease-axis cross-validation, multi-arm group-scoped Vehicle DiD in `cohort-compare`, and evidence-gated `methods_draft.md` generation.

## 2.0.0

- Split into standalone human-focused toolkit (`maxone-mea-flow`) and companion AI skill repository (`maxone-mea-skill`).
- Phase 1 P0 upstream scientific hardening: closed-loop two-stage channel QC demotion for chronic local saturation, flat-top clipping detection, cosine-tapered blanking masks, full-duration drift and Z-axis coupling audit (`drift_audit`), pre-filter stimulus pulse interpolation blanking (`stim_blanking`) with depolarizing-challenge curation guards, and off-tissue / local-annulus LFP referencing.

## 1.1.1

- Detailed SUA and summary-figure rates use the union of bad intervals within each recording. Exploratory CCGs count spike pairs within continuous clean segments. The artifact summary reports shared mask time and the additional time lost to channel-local masks.
- Waveform PCA uses eligible units. Waveform models and held-out recordings use bounded training-cohort scaling. The leave-one-recording-out table uses training-only PCA and the main model’s duplicate, confidence and continuum rules.
- The driver passes reviewed unit rosters and quality tiers to both baseline clustering stages, accepts paired SUA contrasts, and includes eligible LFP band power and descriptive hierarchical taxonomy features in signatures.
- Detailed SUA and summary figures record their inputs and verify the shared waveform model before use. The detailed stage consumes the current activity-pattern configuration. Existing 1.1.0 group models need to be regenerated to acquire output fingerprints.

For a fresh waveform analysis, rerun postprocess using the existing sorting in a separate derivatives tree, then apply review to the resulting metrics before regenerating the group model and dependent analyses. Earlier audits dated 2026-12-03 describe version 1.0.1 at commit 0c1224d.

## 1.1.0

- The student workflow validates both metadata tables, preserves identifiers such as `001`, binds partial runs to the current event table and recording, and requires complete browser decisions. Protocol generation accepts multiple YAMLs and protects existing metadata.
- Comparisons are opt-in. Both sorter entry points route job settings to the installed wrapper. The sorting environment includes six and hdbscan.
- Rail detection and time-local RMS review cover every QC-passing electrode. Per-channel MUA and LFP power use shared plus channel-local masks. Joint estimates and sorting use common clean time. The channel QC table reports background MAD relative to peers and physical electrode IDs.
- MUA reports QC namespace coverage, exported detections and entries counted in rates. SUA presence uses full bins and counts only spikes in observable time. The Maxwell reader checks frame length and agreement between H5 branches.

Use a new derivatives root to reanalyze an older project, starting at QC. Reapply human review to the new sorting.

## 1.0.1

Fixes from an external review of 1.0.0. Three of them could let a result
disagree with the current inputs or with the reviewer's decisions.

- **The detailed-SUA and summary stages use the run's events table.** The
  driver now passes `--events` to `sua-detailed` / `summary-figures`, and the
  workflow scripts require it instead of reading
  `derivatives/metadata/events.csv`, where a stale copy would have moved every
  phase boundary. They also refuse a table other than the one `unit-features`
  was computed with, and record the table and its fingerprint in their
  manifests. `run_detailed_analysis.py` takes `--events` too.
- **A changed review makes the shared waveform model stale.** The
  `cluster-waveforms-group` manifest now fingerprints everything the model was
  fitted from: the waveform tables, the pooled template tables, the decisions
  CSV and both quality tables. Previously only the waveform tables were
  recorded, so a rerun of `unit-features` and the taxonomy after a changed
  review reused the old model unnoticed.
- **The decisions CSV itself is verified.** `cluster-waveforms-group` checks
  that the CSV excludes exactly the units the applied (hash-bound) curated
  tables exclude; a CSV from another attempt or an edited copy is refused.
  Before, only the curated table beside the waveform table was checked and any
  CSV was then applied.
- **A changed configuration makes upstream results stale.** Manifests carry a
  per-section fingerprint of the configuration that determines each stage's
  output (`provenance.STAGE_CONFIG_SECTIONS`), and the driver compares it with
  the current configuration for every unselected upstream stage. A manifest
  without that fingerprint — including every manifest written by 1.0.0 — is
  reported as unverifiable: rerun the stage, or pass `--allow-stale-upstream`
  once.
- **Recordings with nothing to review complete the workflow.**
  `export-waveform-review` records every exported recording, including those
  without a reviewable unit, in `waveform_review_recordings.csv`, and writes an
  empty page instead of failing when no recording has one.
  `apply-waveform-curation` binds such recordings through that table and
  accepts no decisions file when the page lists no unit.

### Removed

- `scripts/migrate_output_layout.py`. An earlier-layout derivatives root is
  still refused; rerun into a new, empty output root instead of migrating.
- Names kept only for older inputs: the `MAXONE_NATIVE_THREADS` environment
  variable (use `MEA_NATIVE_THREADS`), the `condition_end_minute` value of
  `events.filename_semantics` (use `initial_condition_transition_minutes`), the
  `--h5` spelling of `--recording`, and the `minimum_coincidence_fraction`
  column of the duplicate-pair table (the two directional fractions and
  `coincidence_fraction_smaller_train` carry the same information).

## 1.0.0

First versioned release. Everything before it was unversioned.

### One output layout (breaking)

- A single `derivatives/` tree resolved exclusively through
  `maxone_mea/paths.py`:
  `recordings/<recording_id>/{qc,artifacts,vendor_mua,lfp,prepared_ap}`,
  `recordings/<recording_id>/spikes/<sorter>/{sorting,sua,features,network,array_waveform_map,sua_detailed,summary_figures}`,
  `recordings/<recording_id>/sorter_comparison` and
  `group/<sorter>/{waveform_review,waveform_clustering,baseline_activity_clustering,hierarchical_taxonomy,cluster_downstream,phenotype_signatures}`.
- The sorter is a directory level. The primary sorter and each comparison
  sorter write the same `spikes/<sorter>/sorting` shape, so changing the
  primary sorter cannot overwrite another sorter's units or analyses. The
  `sorting_comparisons/` vs `sorting_comparison/` pair is gone.
- Recordings live under `recordings/`, so a recording id can no longer collide
  with `metadata/`, `figures/` or a group directory.
- Every stage writes one `run_manifest.json`; the 24 stage-specific manifest
  names are gone. Figures of the summary and array-map stages moved out of the
  three former `figures` locations into their own stage directories.
- A derivatives root written by the earlier flat layout is refused by the
  driver, the review commands and the workflow scripts.

### Manual-review gate enforced where the table is consumed

- The choice between the automatic and the manually curated quality table is
  made by `waveform_review.resolve_quality_metrics` inside `unit-features` and
  `array-waveform-map` when they run. Previously the driver verified the
  curation while building its commands; with `sort-prepared`, `postprocess`
  and `unit-features` in one invocation the check passed, postprocess then
  regenerated the automatic table, and `unit-features` consumed a curated
  table whose unit ids named different neurons.
- `cluster-waveforms-group --manual-decisions` now requires a fresh curated
  table beside every waveform table (`require_bound_manual_decisions`);
  `--allow-unbound-manual-decisions` overrides and is recorded.
- `export-waveform-review` / `apply-waveform-curation` take `--derivatives`,
  `--recording-id` and `--sorter` instead of `--recording-root`.

### Manual SUA review is mandatory

- `export-waveform-review` is a default stage. The driver runs everything up
  to `postprocess`, renders the review page, and stops with exit code 3 and
  `awaiting_manual_review` in `run_provenance.json` until every recording has
  an applied review bound to its current postprocessing run. It prints the
  pending recordings, the `apply-waveform-curation` command and the stage list
  to continue with.
- `unit-features`, `array-waveform-map`, `cluster-waveforms-group`, the
  detailed-SUA scripts and `plot_summary.py` refuse to run without that review.
  Review semantics are unchanged: a unit starts retained and a click excludes
  it.
- A completed review cannot be discarded by accident: selecting
  `sort-prepared` or `postprocess` while one exists is refused unless
  `--discard-manual-review` is passed.
- `--ignore-manual-curation` / `MEA_IGNORE_MANUAL_CURATION` bypass the review
  deliberately and are recorded in the manifests.

### Phase-resolved LFP coupling (new opt-in stages)

Both run the LFP eligibility gate first and compute nothing on a 300 Hz-HPF
recording. Module `maxone_mea/lfp_coupling.py`; configuration blocks `lfp_pac`
and `spike_field`.

- `lfp-pac` → `recordings/<id>/lfp_pac/`: Tort modulation index per event,
  channel and (phase band, amplitude band), the 18-bin amplitude-by-phase
  profile, amplitude-weighted preferred phase with a second-harmonic
  bimodality flag, and a circular-shift surrogate null (z, p).
- `spike-field` → `recordings/<id>/spikes/<sorter>/spike_field/`: pairwise
  phase consistency, mean resultant length, preferred phase, Rayleigh screen,
  phase histograms, a circular-shift surrogate null, and PPC re-estimated at
  equal spike counts across conditions, for manually reviewed units. Each
  unit's field phase is read from the nearest channel away from its own
  electrode, because a spike leaks into the low-pass signal of the electrode
  that recorded it.
- Estimates pool the bad-interval-free windows of each event, never bridge a
  masked gap, and trim both ends of every filtered window.

### Upstream freshness

- Run manifests record a content fingerprint of every input.
- Before executing, the driver verifies every unselected stage a selected
  stage reads, recursively: a changed input, a missing manifest, a curation
  applied after `unit-features`, or an unselected stage sitting between two
  selected ones stops the run. A dry run prints the same findings as
  `# STALE UPSTREAM` lines. `--allow-stale-upstream` overrides and is recorded.

### Detailed SUA workflow joins the driver

- `analyze_sua_detailed.py`, `plot_sua_detailed.py`, `plot_summary.py`, the
  functional-coupling scripts and `split_maxone_slices.py` take
  `--derivatives --recording-id [--sorter]`; the `MEA_PROJECT_ROOT`,
  `MEA_DERIV_DIR` and `MEA_RECORDING_NAME` environment variables are no longer
  read.
- New opt-in driver stages `sua-detailed` and `summary-figures` run them for
  every recording after the cross-recording stages.
  `scripts/run_detailed_analysis.py` remains as a single-recording shortcut
  with the same arguments.

### Provenance and release

- `VERSION`, `CHANGELOG.md`, `README.md`, `.gitignore`; `--version` on the
  driver and the CLI; `pipeline_version` in every manifest.
- `git_commit` is read from the pipeline's own checkout. It used to be read
  from the current working directory, which recorded the data project's commit
  (or nothing) as the code version.
- `derivatives/run_provenance.json` keeps one entry per executed driver run:
  arguments, stages, sorter, recordings, configuration hash, overrides and
  outcome.
