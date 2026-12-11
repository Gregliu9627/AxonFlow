# 26 Decision Sequence for a Rigorous Run

The preceding twenty-five chapters explained what each step measures and why it is designed that way. This chapter flips the perspective: in front of you are a freshly recorded MaxOne chip, an unconfirmed phase schedule, and an idle GPU—in what order should you make decisions? The stage registry already encodes **technical dependencies**, so you cannot run `sort-prepared` before `prepare`; what it cannot encode are **scientific dependencies**—it will not stop you from launching three sorters for twelve hours without reading the QC summary, nor will it stop you from passing `--execute` while the event table still holds timestamps from a previous experiment. Filling that gap is the purpose of this chapter.

> **The only truly irreversible operation in this pipeline is the time you spend.**
> By default, the driver script only **prints** commands and executes them only when `--execute` is added. That design is often mistaken for verbosity, yet what it protects is not your disk—it is your entire afternoon: a full run writes hundreds of gigabytes and occupies a GPU for hours, whereas the three most common accidents—an event table pointing to another experiment, `--output-root` pointing to someone else's directory, or ADC rails still set to `null` in the config file—are immediately obvious in the few dozen lines printed by a dry-run. Reading the printed plan before adding `--execute` always pays for itself.

## 26.1 Ten Questions Before Starting

The ten questions below must have definite answers before you issue the first command. They are not bureaucracy: every single one corresponds to a point in the pipeline that will either silently produce wrong outputs or fail half an hour into execution.

| # | Question | Where the answer comes from | What happens if unanswered |
|---|---|---|---|
| 1 | What are the absolute path to the raw H5 file and the `DERIVATIVES` root? | Yourself | Outputs are written into someone else's directory or mixed with another experiment |
| 2 | How much free disk space remains? `prepared_ap/recording.dat` requires `n_channels × n_frames × 2` bytes | `audit_maxwell_recording.py` | The disk fills up mid-sort, leaving partial artifacts in `sorting` |
| 3 | What are `recording_id`, `subject_id`, and `experimental_unit_id`? | Lab notebook | Wrong statistical unit; *n* is inflated (Chapters 2, 23) |
| 4 | Are the start/end seconds and concentrations of every phase confirmed? | Protocol YAML → `make_protocol_tables.py` | Out-of-bounds event windows yield NaN or outright rejection (Chapter 6) |
| 5 | Is the hardware high-pass filter ~1 Hz or 300 Hz? | H5 header, `audit_maxwell_recording.py` | The LFP branch declines to run and writes only an eligibility report (Chapter 21) |
| 6 | What are the true ADC rail values of this hardware? | Hardware manual; `0` / `1023` for MaxOne | `scan-artifacts` raises an error immediately under the default config (see Section 26.2) |
| 7 | Is this a descriptive single-recording analysis or a group analysis with biological replicates? | Experimental design | A single recording (`n=1`) gets misreported as `n=237 units` (Chapter 23) |
| 8 | Among W/A/P/E, which view is the **prespecified** primary view? | Yourself—and it must be chosen before inspecting results | Circular analysis: picking a view by effect size (Chapters 14, 19) |
| 9 | Will waveforms be inspected manually one by one? | Yourself | Automated tier thresholds become the sole criterion (Chapter 12) |
| 10 | Which config file should be used: `default.yaml` or `maxwell_pharmacology.yaml`? | See Section 26.2 and Appendix B | Transition buffers, ADC rails, and reader settings all differ |

Questions 6 and 10 are often settled together: `maxwell_pharmacology.yaml` already sets `adc_min_count` / `adc_max_count` in both `qc` and `artifact_scan` to `0` / `1023` and widens transition buffers from the default `1 s / 1 s` to `10 s / 60 s`. Do not copy those two numbers blindly for non-MaxOne hardware—ADC rails depend on both hardware and dtype, and copying incorrect rails disguises a non-functional saturation detector as a working one.

## 26.2 Run QC and Artifact Scanning First, Then Decide Whether to Continue

The first execution should include only two stages:

```bash
# Recommended: high-level precheck command (automatically runs Excel compilation, QC, closed-loop artifact scanning, drift audit, and Chinese-language HTML report)
mea precheck ./my_study

# Or invoke the low-level stage driver to run only qc and scan-artifacts
python -m maxone_mea.bundled_workflows.run_mea_pipeline \
  --recordings "$DERIVATIVES/metadata/recordings.csv" \
  --events "$DERIVATIVES/metadata/events.csv" \
  --config maxwell_pharmacology.yaml \
  --output-root "$DERIVATIVES" \
  --stages qc,scan-artifacts
```

After verifying that all printed paths are correct, re-run the same command with `--execute`.

Running these two stages on their own first is essential because their resource cost is orders of magnitude smaller than what follows: QC reads only a dozen distributed sampling windows, and artifact scanning reads the full duration across a spatially distributed channel subset—both finish in minutes, whereas `prepare` + `sort-prepared` take hours and hundreds of gigabytes. Spending a few minutes to make a go/no-go decision is the highest-return pause in the entire pipeline.

Once finished, inspect three numbers in `qc/qc_summary.json` and `artifacts/artifact_scan_summary.json`:

| Field | Meaning | Warning sign |
|---|---|---|
| `n_good_channels` / `n_channels` | Number of channels passing sampling QC | An unusually low good-channel fraction signals routing, adhesion, or contact problems; sorted units will not be any better |
| `bad_fraction` | Fraction of scanned duration covered by the hard mask | If high, inspect `artifact_candidate_bins.parquet` first to confirm that masked intervals are artifacts rather than network bursts |
| `saturation_detection_enabled` | Whether the saturation detector is actually active | `false` means this detection path never triggered a single evaluation throughout the run |

The third field deserves special emphasis. In the default configuration `default.yaml`, `artifact_scan.hard_mask_candidate_reasons` contains `[saturation, flat_top_clipping]`, while both `adc_min_count` and `adc_max_count` are `null`. Together, those settings mean the `saturation` hard-mask reason can never trigger, allowing rail saturation to slip through undetected. Rather than issuing a soft warning, the pipeline **refuses to run**: `scan_artifacts()` raises a `ValueError` under this combination, instructing you either to supply verified native-count rails (for example `0` / `1023`) or to remove `saturation` from the hard-mask reasons. This is the quintessential expression of the fail-loud principle from Section 4.6: a mask table that missed every saturated epoch looks indistinguishable from "this recording is spotless," even though the two carry opposite scientific meanings.

## 26.3 A Complete Invocation of the Core Stages

When running the core chain for the first time, use the same verified input parameters throughout.

```bash
# Option 1 (recommended): high-level workflow (automatically binds the Canonical MEA Bundle)
mea upstream ./my_study
# After opening the spike_waveform_review.html reported in the terminal, completing review, and exporting the CSV:
mea resume ./my_study --review-csv manual_waveform_review.csv

# Option 2: low-level stage driver
RUN=(python -m maxone_mea.bundled_workflows.run_mea_pipeline
  --recordings "$DERIVATIVES/metadata/recordings.csv"
  --events "$DERIVATIVES/metadata/events.csv"
  --config maxwell_pharmacology.yaml
  --output-root "$DERIVATIVES")

# Generate the review page using the default stages. Exit code 3 indicates awaiting manual review.
"${RUN[@]}" --execute

# Inspect the HTML reported in the terminal, review waveforms individually, download the full CSV, and import it.
axonflow apply-waveform-curation --derivatives "$DERIVATIVES" --config maxwell_pharmacology.yaml --browser-csv manual_waveform_review.csv

# Continue using the same sorting output and manual decisions.
"${RUN[@]}" --stages cluster-waveforms-group,unit-features,network,array-waveform-map --execute
```

Cross-recording waveform review takes place after `postprocess` has completed for all recordings. Comparison sorters can be executed separately within the same project:

```bash
"${RUN[@]}" --stages sort-comparisons,compare-sorters --execute
```

**The LFP branch.** It attaches after QC and artifact scanning and is completely independent of spike sorting. On recordings acquired with a 300 Hz hardware high-pass filter, it automatically declines to produce standard LFP and writes only an eligibility report (Chapter 21); this is not a failure, requires no rerun, and must never be misrepresented as "LFP analysis was performed."

## 26.4 Human-in-the-Loop Checkpoints: When to Stop and Inspect

At two points in the pipeline, experimenter judgment cannot be replaced by any default setting.

**The first is manual waveform review, and it is mandatory.** `export-waveform-review` is part of the default stage set: after finishing `postprocess`, the driver renders the review page and exits with code 3, refusing to execute any stage that consumes sorted units until review decisions have been applied. It compiles candidate units across all recordings into a standalone offline `spike_waveform_review.html` sorted "most suspicious first" (duplicate candidates → invalid waveform metrics → quality tier → ascending SNR); clicking a card marks the unit for deletion, and clicking again unmarks it. The default semantics are deliberately fail-open: **unmarked units pass**, so an interrupted review never silently discards data. Once review is complete, export the CSV and invoke manually:

```bash
python -m maxone_mea.cli apply-waveform-curation \
  --derivatives "$DERIVATIVES" \
  --browser-csv ~/Downloads/manual_waveform_review.csv
```

`apply-waveform-curation` **is not in the stage table at all**, and the driver will never invoke it automatically—deleting units is a decision that requires explicit human sign-off, so it is deliberately isolated as a separate manual command. Nor does it ever mutate `unit_quality_metrics.parquet`; instead, it writes a sibling file `unit_quality_metrics_manual_curated.parquet`, and both `unit-features` and `array-waveform-map` decide which table to load at **runtime** through the same hash gate (`resolve_quality_metrics`): a fresh curated table is used, whereas a stale one is rejected. That choice is intentionally deferred from command-generation time to runtime—otherwise, if `postprocess` rewrote the automated table within the same invocation, downstream stages would still receive a curated table bound to obsolete unit IDs. After applying curation, rerun starting from `unit-features` and include `cluster-waveforms-group` in the same invocation—because the latter reads `putative_waveform_classes.parquet` directly and bypasses quality-tier filtering, manual exclusions are reflected in the shared waveform model only when the driver passes `--manual-decisions` to it; that command also requires a fresh curated table alongside every waveform table to bind the decisions to the current `postprocess` outputs.

**The second is selection of the primary view.** Views W, A, P, and E are mutually independent; both `--primary-view` and `--network-cluster-view` in `sua-cluster-downstream` default to `none`, and `auto` is explicitly prohibited. This is not a missing feature: `auto` would allow between-group differences to choose the "primary view," silently swapping the estimand behind your back. The primary view must be prespecified before seeing between-group results—**never pick the view with the largest effect**; unselected views are retained alongside it as secondary results, and withheld units remain in the denominator of compositional analyses as `unassigned_withheld`.

Beyond these two mandatory stops, three additional checkpoints merit inspection: the artifact candidate table (whether any candidate reason should be promoted into the hard mask), the clustering acceptance summary (whether *k* > 1 genuinely passed every gate), and the sorter-agreement summary (whether unit yield hinges on a single algorithm).

## 26.5 Optional Stages and Their Preconditions

Each of the four opt-in stages lacks a single input that only the experimenter can supply; that is the sole reason they are excluded from the default stage list.

| Stage | Missing input | Upstream artifacts | Behavior when unmet |
|---|---|---|---|
| `export-waveform-review` | A human who will actually inspect waveforms | Per-recording `sua/unit_quality_metrics.parquet`, `sua/unit_waveform_features.parquet`, `sua/sorting_analyzer` | Raises `BadParameter` if directories do not match postprocessed recording roots |
| `cluster-baseline-activity` | Exact baseline phase label | Per-recording `features/sorted_unit_spikes.parquet` and `artifacts/bad_intervals.parquet` | Driver exits immediately with `SystemExit` if neither `--baseline-label` nor a signature plan supplies it |
| `sua-cluster-downstream` | Prespecified primary view | Fixed labels under `group/<sorter>/waveform_clustering/` or `group/<sorter>/baseline_activity_clustering/`, plus per-recording `features/unit_condition_features.parquet` | Raises an error listing both checked paths if neither view is selected in this run nor already present on disk |
| `phenotype-signatures` | Reviewed signature plan | Per-recording features, `network/network_condition_summary.parquet`, `vendor_mua/vendor_mua_condition_rates.parquet` | Driver exits immediately with `SystemExit` if `--signature-plan` is not supplied |

One recently fixed reentry behavior deserves special attention: `sua-cluster-downstream` **no longer requires** rerunning the clustering stages in the same invocation. As long as at least one of `global_waveform_cluster_assignments.parquet` or `baseline_activity_cluster_assignments.parquet` already exists on disk, it can run standalone. This is the engineering realization of "once labels are frozen, they are only read and never refitted"—if every downstream analysis forced clustering to rerun, labels could never truly be frozen.

---

# 27 Outputs, Provenance, Failures, and Troubleshooting

A pipeline's trustworthiness rests not on how sophisticated its algorithms are, but on whether three months later you can reconstruct exactly how any given number was produced. This chapter covers how outputs are organized, what provenance records contain (and what they **omit**), which artifacts must be invalidated after a change, and what common errors are actually telling you.

> **A loud failure is never the scary outcome; a quiet wrong success is.**
> The vast majority of faults in this pipeline terminate within seconds with a clear exception—those cost only time. The genuinely dangerous class is the opposite: the command returns exit code 0, tables are written, and figures look polished, yet the denominator is wrong, the mask is empty, or a downstream stage silently dropped an input. The value of the table in Section 27.4 is not just showing how to fix each error, but explaining **what each error caught on your behalf**—every one corresponds to a silent failure mode capable of propagating straight into a manuscript.

## 27.1 Three Categories of Outputs

Artifacts under `DERIVATIVES` fall into three functional categories with completely different retention policies.

**Category 1: Data tables.** Stored primarily as Parquet (with CSV mirrors for selected outputs), these are the sole source of truth for every conclusion: `qc/channel_qc.parquet`, `artifacts/bad_intervals.parquet`, `sua/unit_quality_metrics.parquet`, `features/unit_condition_features.parquet`, `features/sorted_unit_spikes.parquet`, `network/sttc_edges.parquet`, and so forth. Figures can always be redrawn from them; they can never be reconstructed from figures.

**Category 2: Figures and source data.** Exported as PNG / SVG / PDF (`array_waveform_map.formats` defaults to `[png, svg, pdf]`, with TIFF additionally supported in detailed SUA workflows), each figure is paired with its source-data table. Figures are for readers; source-data tables are for reviewers and for your future self three months from now.

**Category 3: Provenance and summaries.** One `run_manifest.json` per stage, plus summary JSON files such as `qc_summary.json`, `artifact_scan_summary.json`, and `sorting_summary.json`. They occupy negligible disk space yet are the only artifacts capable of answering which configuration version, software versions, and inputs produced a given set of results.

Directory layout is governed exclusively by `maxone_mea/paths.py`: per-recording artifacts live under `DERIVATIVES/recordings/RECORDING_ID/` in stage subdirectories, where every stage that depends on spike sorting sits beneath `spikes/<sorter>/` (`sorting/`, `sua/`, `features/`, `network/`, `array_waveform_map/`, `sua_detailed/`, `summary_figures/`); cross-recording global artifacts live under `DERIVATIVES/group/<sorter>/`: `waveform_review/`, `waveform_clustering/`, `baseline_activity_clustering/`, `hierarchical_taxonomy/`, `cluster_downstream/`, and `phenotype_signatures/`. Because the sorter is a directory level rather than a filename suffix, changing the primary sorter or running comparison sorters never overwrites existing outputs. This separation itself encodes an analytical discipline—anything inside `group/` was fitted jointly across multiple recordings and must not be broken apart and reinterpreted per recording. Legacy flat layouts are rejected outright by the driver: rerun into a fresh empty output directory and never mix outputs from the two layouts.

## 27.2 Provenance Records to Preserve at Every Stage

`write_run_manifest()` in `provenance.py` writes one JSON file per stage with a fixed schema:

| Field | Contents |
|---|---|
| `created_at` | UTC ISO timestamp |
| `command` | Stage name, e.g., `qc`, `scan-artifacts`, `unit-features` |
| `pipeline_version` | Pipeline version (`VERSION` / `maxone_mea.__version__`) |
| `inputs` | **Resolved absolute path** of every input |
| `config_fingerprint` | Hash of the configuration sections governing that stage's output, used by the driver to detect config changes |
| `input_fingerprints` | Content fingerprint of every input (SHA-256 for files ≤64 MB, fast hash for larger files, per-file aggregate for directories) |
| `config` | The **complete** configuration dictionary used for the run (full contents, not just the file path) |
| `git_commit` | Commit hash of **the pipeline's own checkout** (`git -C <package_dir>`), or `null` if unavailable |
| `python` / `platform` | Interpreter version and platform string |
| `packages` | Installed versions of `mea-analysis-pipeline`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `h5py`, `spikeinterface`, `neo`, and `kilosort` |
| `extra` | Stage-specific summary dictionary (channel counts, masked fraction, unit counts, etc.) |

Embedding the full configuration contents rather than merely the path to a YAML file is deliberate: file paths get edited, overwritten, or replaced by another file sharing the same name, whereas embedded contents do not. For stochastic steps, `project.random_seed` defaults to `20260715`, and `preprocessing.centering_seed`, `postprocessing.quality_metric_seed`, all three clustering blocks, and `phenotype_signatures` inherit the same `random_seed`, keeping random processes uniformly reproducible across the entire chain.

Input fingerprints are not merely archival—before execution, the driver uses them to perform **upstream freshness checks**: for every unselected upstream stage read by any selected stage, the input fingerprints recorded in its manifest must still match the files on disk, checked recursively up the dependency graph. A modified input (`changed`), a mismatch between the current config and the config sections governing that stage (also reported as `changed`; see `provenance.STAGE_CONFIG_SECTIONS` for the stage-to-section map), a missing manifest or absent input/config fingerprints (`unverifiable`), manual curation applied after `unit-features` already ran, or an unselected intermediate stage sandwiched between two selected stages will all halt the driver and report which step must be rerun; in dry-run mode, the exact same diagnostics appear as `# STALE UPSTREAM` lines. `--allow-stale-upstream` explicitly overrides this gate and records the override in `run_provenance.json`. Cleaned regenerable caches (such as `prepared_ap/recording.dat`) are not counted as "changed."

`DERIVATIVES/run_provenance.json` captures run-level provenance: every driver invocation with `--execute` appends an entry recording CLI arguments, stages, sorter, recording list, configuration hash, any override flags used, and success/failure status.

One known limitation must be stated candidly. It does not affect numerical correctness, but it does affect how strongly provenance hashes guarantee bit-level integrity:

**`hash_mode: fast` is not a full-file checksum.** `fast_file_hash()` computes a blake2b digest over the file size plus **16 chunks × 1 MiB** strided evenly across the full file length (covering head, tail, and interior regions; small files are hashed in full). Although this detects mid-file truncation or corruption far better than hashing only the head and tail, for very large files it is still not a byte-by-byte verification. This mode is used for raw H5 inventories and for `fast_hash_blake2b` written into `recording_metadata.json` by `prepare` (re-verified by `sort-prepared` before loading, which rejects mismatches). Full SHA-256 checksums cover the entire manual-review and Canonical Bundle chain: `export-waveform-review` records `*_sha256` for the HTML page, index, and `units.json`; `apply-waveform-curation` records `*_sha256` for the decision file and index; and `bundle_lock.json` performs full SHA-256 verification across all metadata tables and frozen downstream artifacts. Whenever strict byte-for-byte verification of raw H5 files is required, set `project.hash_mode` to `full`.

## 27.3 Reentry Rules: What Must Be Recomputed After Each Change

Deciding "which outputs remain valid after changing X" is one of the easiest places to make mistakes in this pipeline, because **stale artifacts look identical to fresh ones**. In the table below, the left column lists the change, the middle column lists everything that must be recomputed, and the right column lists what may safely be kept.

| What changed | Must recompute | Safe to keep |
|---|---|---|
| `events.csv` (phase boundaries, labels, transition buffers) | `unit-features`, `network`, `vendor-mua`, `lfp`, downstream composition/signatures, all figures | `sorting` (provided raw data and preprocessing did not change), `qc`, non-transition portions of `artifacts` |
| Masking policy (ADC rails, `hard_mask_candidate_reasons`, manually reviewed artifact intervals) | Everything from `scan-artifacts` onward: `prepare`, `sorting`, `sua`, `features`, `network`, figures | Raw H5, `events.csv`, `qc` |
| Preprocessing (`freq_min_hz`/`freq_max_hz`, `common_reference`, native preprocessing toggles) | Everything from `prepare` onward | `qc`, `artifacts` |
| Sorter version or `sorter_params` | Everything from `sort-prepared` onward | `prepare` (if preprocessing is unchanged), `qc`, `artifacts` |
| Curation thresholds (`curation.strict/lenient/enhanced_strict`) | `postprocess` (where quality tiers are assigned), `unit-features`, group W model, `network`, downstream | `sorting`, `prepared_ap` |
| Only `--quality-tiers` (which tiers enter analysis) | Everything from `unit-features` onward | All `postprocess` outputs |
| Manual curation decisions (`apply-waveform-curation`) | `unit-features`, `cluster-waveforms-group` (must pass `--manual-decisions`), `network`, downstream | `sorting`, `postprocess` (automated table is never modified) |
| Waveform feature set or model grid (`waveform_clustering.*`) | W-view assignments, dependent figures, downstream composition | Sorting outputs, `postprocess`, `features` |
| Baseline label, A feature blocks, or A model grid | A-view assignments, fixed-label downstream results, any signatures using A-derived endpoints | Sorting, `postprocess`, `features` |
| Activity-pattern thresholds / rate floor (`activity_patterns.*`) | P-view assignments and sensitivity tables, P-dependent downstream | Sorting, `features` |
| Phenotype features, healthy/disease or baseline/intervention labels, inference-unit policy | Reversible feature screening, disease axis, all candidate scores | Everything upstream; frozen models should be **applied as-is** to external cohorts without refitting |

One overriding rule stands above the table: **never silently merge outputs produced with different event tables, masks, sorter versions, or curation policies.** Such merges leave no trace on the filesystem—concatenating two Parquet files will happily produce a *p*-value. The only safeguard is the manifest: compare `config` and `packages` on both sides before merging.

## 27.4 Common Failures and What They Actually Mean

| Symptom / error message | Actual meaning | Resolution |
|---|---|---|
| `TypeError: type 'Choice' is not subscriptable` when importing `maxone_mea.cli` | Incompatible typer/click version combination in the host environment; unrelated to pipeline code | Use the pipeline's pinned environment (`environment.yml` / `pyproject.toml`, SpikeInterface 0.103.0, Kilosort 4.1.1), where this error does not occur |
| `hard_mask_candidate_reasons includes 'saturation' but adc_min_count/adc_max_count are not configured` | The primary hard-mask reason can never fire, leaving the hard mask silently empty | Supply verified native-count rails, or remove `saturation` from `hard_mask_candidate_reasons` (Section 26.2) |
| `channel_qc channel_ids share no ids with the H5 vendor spike channels` | The two sides use mismatched ID namespaces; without this guard, every firing rate would silently become 0 Hz | Verify that `--channel-qc` came from the same recording |
| `dropped frames shift the vendor frame-number timeline ... ms away` | Dropped frames misaligned the vendor frame timeline relative to the stored-sample timeline used by masks, so masks cannot be aligned | Follow the error guidance to export unmasked MUA without `--bad-intervals` and document this explicitly in the report |
| `Prepared binary size mismatch` / `content fingerprint does not match its metadata` | The former means the prior `prepare` stopped mid-write (disk full or interrupted); the latter means `.dat` and its metadata came from different `prepare` runs | Delete the incomplete cache and rerun `prepare`; never stitch cache files manually |
| `Prepared binary was written with signal_preprocessing=... but sorter ... expects to run its own` | Data were already externally bandpass-filtered and common-referenced, so feeding them to a sorter with native preprocessing would double-filter and square the filter roll-off | Use a matching sorter; pass `--allow-filtered-input-for-native-sorter` only with explicit justification |
| `The recording has no channel geometry; attach a Probe before spike sorting` | Channel coordinates are missing, rendering template widths and spatial footprints meaningless | Fix the channel map; do not disable `require_channel_geometry` |
| `... entity/event grid is incomplete ...; zero-firing rows must be explicit` | Units with zero spikes in a phase have no corresponding row; "export active rows only" systematically inflates mean firing rates | Restore explicit zero-firing rows; never treat omitted rows as missing values |
| `none of the configured burst_reference_phases are present` | Configured burst-threshold reference phase names do not match the event table | Fix the phase names in the config; do not set an empty list as a workaround (which silently switches calibration to all events) |
| `Event ... has N node pairs, exceeding network.max_pairs` | Pair count under the fixed node universe exceeds the safety limit | Raise `max_pairs` or tighten `sttc_min_spikes`, and document either choice in the Methods |
| `No sorting units match quality tiers: ...` | Zero units passed the requested quality tier | Inspect the tier distribution in `unit_quality_metrics.parquet` first—that itself is a finding |
| `--signature-plan is required when phenotype-signatures is selected` | Study-specific group and phase labels were not declared | Copy and review `signature_plan.example.yaml` |
| Downstream prints `# input ...: absent (stage '...' not selected and no artifact at ...); flag omitted` | That optional input genuinely does not exist, so its view will not be plotted | Normal explicit degradation; if you expected it to exist, check your paths or previous stage selection |

## 27.5 Safety Boundaries for Large-Cache Cleanup

Only one file is genuinely worth deleting to reclaim space: `prepared_ap/recording.dat`. It stores uncompressed `channels × frames × int16`, routinely occupies hundreds of gigabytes, and can be reconstructed bit-for-bit from the raw H5 file, channel QC, bad intervals, preprocessing config, and preparation code.

`cleanup_prepared_cache.py` enforces this boundary in code: it matches only regular files whose parent directory is named exactly `prepared_ap`, whose filename is exactly `recording.dat`, and whose size exceeds `--minimum-gib` (default 1 GiB); it skips symlinks and re-verifies the path pattern immediately prior to deletion, raising `RuntimeError` if anything fails to match. By default, a dry-run merely prints a JSON inventory; actual deletion requires both `--apply` and `--confirm-root`, and the resolved `--confirm-root` must match the target root **exactly**:

```bash
# Recommended high-level entry point (verifies bundle_lock.json integrity before previewing/cleaning)
mea clean ./my_study
mea clean ./my_study --apply

# Or invoke the low-level cleanup script directly (preview / delete after review)
python scripts/cleanup_prepared_cache.py "$DERIVATIVES"
python scripts/cleanup_prepared_cache.py "$DERIVATIVES" \
  --apply --confirm-root /absolute/resolved/path/to/derivatives
```

Files that must be retained and never deleted "because they are large": raw H5 files, `recordings.csv` and `events.csv`, QC and artifact outputs, `sorting/`, the `sorting_analyzer` required for waveform work, SUA/MUA/network tables, phenotype matrices and frozen signature models, source data and figures, and **every manifest**. The script itself will never touch any of these—it deletes neither directories nor any other filename.

One final reporting discipline applies. Every entry in the cleanup inventory reports `inode` and `hardlink_count`, and only files with `hardlink_count == 1` contribute to `reclaimable_bytes_estimate`: when `hardlink_count > 1`, unlinking that path does not free the underlying data blocks. Re-run `du` after cleanup and report the actual delta; **never** claim to have reclaimed the full file size when hardlink counts exceed 1.

---

# 28 Result Interpretation Templates and Pre-Submission Checklist

Pipeline outputs are not conclusions by themselves; turning them into defensible prose is. This chapter provides three tools: an adaptable Methods template, a lookup table of mandatory figure-legend qualifiers, and a pre-submission checklist paired with the six questions reviewers are most likely to ask.

> **Every qualifier maps to a concrete failure mode.**
> "Putative waveform class," "descriptive, n=1 slice," "amplitudes in ADC counts," "exploratory compound score"—these phrases may read like academic modesty, but they are not. Each pinpoints exactly where the chain of evidence stops: extracellular waveform shape lacks molecular validation, a single slice provides no biological replication, amplifier gain has not been verified, and viability/toxicity have not been assayed. Stripping away qualifiers does not strengthen evidence; it merely pushes claims beyond what the evidence supports.

## 28.1 Methods Section Template

The template below mirrors the pipeline's actual behavior. Fill bracketed fields from your own manifests and summary JSONs, and delete entire paragraphs for any step you did not perform rather than copying them blindly.

```text
Recordings. Extracellular activity was acquired on a MaxWell MaxOne HD-MEA
([N] routed channels, [FS] kHz, hardware high-pass [HPF] Hz). Each recording
covered a [baseline / drug / washout] protocol with half-open phase intervals
defined in seconds from recording onset ([table source: events.csv]).

Quality control and artifact handling. Channel quality was assessed on
[n_sampled_chunks] distributed [chunk_duration_s]-s windows using robust
log-RMS z-scores; [n_excluded_channels] of [n_channels] channels were excluded
as dead, noisy, or flat. A full-duration common-mode artifact scan on a spatially
distributed [channel_count]-channel subset produced diagnostic candidate bins;
only [list actually used hard_mask_candidate_reasons] and reviewed condition
transition buffers (-[transition_exclude_before_s] s to
+[transition_exclude_after_s] s) entered the hard mask. Masked time was
excluded from every rate denominator. Synchronous non-saturating events were
retained as candidates rather than blanked, because they may be biological
network bursts.

MUA. Vendor threshold detections were exported as electrode-level multi-unit
activity with good-time denominators. They are not single units.

Spike sorting. One whole-recording AP stream was prepared from QC-passing
channels and sorted across all phases with Kilosort [4.1.1] via SpikeInterface
[0.103.0], so unit identity is preserved across conditions; conditions were not
sorted separately. [If comparison sorting was performed: Agreement with
MountainSort5 / SpykingCircus2 is reported as sensitivity evidence, not ground
truth.]

SUA curation. Units were labelled SUA_strict (≥[500] spikes, SNR ≥[5], ISI
violation ratio ≤[0.1], amplitude cutoff ≤[0.15]) or SUA_lenient (≥[100]
spikes, SNR ≥[3], ISI violation ratio ≤[0.5]); all other units remained
multi_unit_or_noise. An orthogonal high-confidence sensitivity tier using
presence ratio, drift, isolation distance, L-ratio and nearest-neighbour
metrics is reported separately. [If manual review was performed: Every candidate
waveform was reviewed manually; unmarked units passed and [K] units were
deleted. Automatic tiers are preserved as automated_quality_tier.]

Phenotype views. [views actually used among W/A/P/E] labels were fitted
group-blind. A multi-cluster solution was accepted only after beating an
explicit k=1 null fit across covariance families and passing cluster-size,
assignment-confidence, silhouette, subsample-ARI, leave-one-group-out and
independent-method agreement gates; otherwise a single continuum is reported.
The primary view was prespecified as [view]; the remaining views are reported as
secondary.

Network. Spike-time tiling coefficients (dt = [0.01] s) were computed on a
fixed recording-level node universe so the density denominator does not change
between conditions; pairs below [sttc_min_spikes] spikes are reported as NaN.
Network bursts required [burst_threshold_mad] MAD above the recording-level
threshold, ≥[burst_min_duration_s] s and ≥[burst_min_participants]
participating nodes.

Statistics. All endpoints were aggregated to the inference unit
([subject_id / experimental_unit_id]) before any test; units, electrodes and
time windows were not treated as independent replicates (n = [N] per group).
[If phenotype signatures were run: FDR was controlled at q = [0.10]; the disease
axis was trained on baseline rows only with subject-grouped nested
cross-validation and is reported with permutation testing.]

Reproducibility. All random processes used seed [20260715]. Every stage wrote a
run manifest recording the full configuration, resolved input paths and
package versions; these are provided with the source data.
```

## 28.2 Qualifiers Required in Figure Legends

| Figure type | Required legend qualifier | Rationale |
|---|---|---|
| Waveform classes (W) | "putative waveform class"—never cell-type names | Extracellular morphology lacks molecular/transcriptomic validation (Chapter 16) |
| Clustering accepting *k* > 1 | Accepted *k*, feature set used, and that it beat the *k* = 1 null model | Otherwise readers cannot tell structure apart from a sliced continuum |
| Clustering reporting *k* = 1 | "one continuum" stated as a conclusion, not a failure | A stable *k* = 1 is a valid scientific finding (Chapter 15) |
| Any amplitude axis | `adc_counts` when LSB gain is unverified—never µV | Unit honesty (Section 4.3, Chapter 22) |
| Spatial waveform maps | Glyphs are **shape-normalized**, with amplitude encoded solely by color; true values reside in `array_waveform_map_sites.parquet` | Equal-height plotting makes weak electrodes legible, not equal in amplitude (Chapter 22) |
| Normalized PSTH | Name of the normalization statistic and baseline window | raw / scaled / baseline-normalized are three distinct estimands |
| Any firing rate | Denominator is good time after subtracting masked intervals | Mask-aware rates (Section 4.2) |
| STTC / network plots | Value of *dt* and fixed recording-level node universe | Comparability requires a condition-invariant density denominator (Chapter 20) |
| Single-slice results | "descriptive; n = 1 slice" | Unit count does not create biological replication (Chapters 2, 23) |
| LFP | `output_class` (`standard_lfp` vs. `300hz_hpf_residual`) and hardware HPF | Low-frequency power from a 300 Hz HPF recording is not LFP (Chapter 21) |
| Compound scores | "exploratory; viability/toxicity not assessed" | The pipeline measures only network-level reversal (Chapter 24) |
| Compositional analyses | Withheld units remain in the denominator as `unassigned_withheld` | Otherwise compositional denominators shift across conditions (Chapter 19) |

## 28.3 Pre-Submission Self-Check List

Work through these four groups in order; every single item has a corresponding file among the pipeline outputs.

**Inputs and protocol**: Absolute raw H5 paths match the protocol endpoints; phase intervals are half-open, non-overlapping, and cover the full duration; the definitions of `subject_id` and `experimental_unit_id` are stated in the manuscript; LFP eligibility status is stated explicitly (even when the conclusion is "LFP was not analyzed").

**Signal quality**: QC summaries and good-channel counts are reported; hard-mask intervals have been reviewed; `saturation_detection_enabled` is `true` (or the reason it was disabled is stated explicitly); masked time fractions are reported per phase.

**Measurement and phenotyping**: Sorting summary and unit counts are present; strict/lenient composition and the high-confidence sensitivity tier are reported; duplicate-unit candidates have been inspected; the waveform-clustering feature inventory, PCA variance table, full model grid, and acceptance/null-model summaries are all in the source data; view A used only declared baseline intervals with stationarity audits reported separately; view P threshold/rate-floor sensitivity tables exist; fixed-label downstream view catalogs and explicit `unassigned` compositions exist; when comparison sorting was performed, sorter-agreement summaries are included.

**Statistics and presentation**: All endpoints were aggregated to the inference unit prior to testing; cross-validation was grouped by subject, the disease axis was trained strictly on baseline rows, and the frozen model is marked as requiring external validation; candidate rescue and off-axis scores are not overstated as confirmed hits; raster row-order tables and PSTH source data are saved; representative waveforms are real templates tagged with their source unit IDs; every figure format opens cleanly and is non-zero in size; visual QA confirms no clipped labels or blank panels; all manifests accompany the source data.

## 28.4 Six Questions Reviewers Are Most Likely to Ask

**1. What is your *n*?** The only acceptable form of answer is "*N* animals/donors per group (*M* slices, *K* units in total)." If *N* = 1, label the study descriptive. That is precisely what `group.py` enforces: when any subject contributes multiple slices, aggregation automatically promotes to `subject_id`, and `minimum_n_for_test` defaults to 6.

**2. How do you know these are single neurons?** The answer is not "we used Kilosort," but rather an explicit statement of quality-tier **definitions and composition**: how many units entered strict, how many entered lenient, how conclusions hold in the high-confidence sensitivity tier, how many duplicate candidates existed, and whether manual review was performed. Thresholds are policy starting points rather than universal truths; stating them transparently is far more convincing than claiming infallibility.

**3. Are waveform classes cell types?** No. Explain clearly how *k* was selected: it outperformed the *k* = 1 null model across covariance families and passed every gate—cluster size, assignment confidence, silhouette, 80% subsample ARI, leave-one-group-out ARI, and same-*k* agreement with an independent clustering method; multi-recording fits additionally require leave-one-recording/subject reproducibility and class coverage. If those gates were not met, reporting a single continuum is equally a valid result.

**4. Did masked intervals enter the denominator?** Yes—and report the masked fraction for each phase. Note as well that synchronous non-saturating events were retained as candidates rather than blanked, because they may represent the very network bursts under investigation.

**5. Is washout "recovery" genuine recovery?** This is the most realistic confound in pharmacology MEA experiments: slow rundown, perfusion handling, and transition-window contamination can all mimic recovery. Defensible evidence includes visible transition masks on plots, a baseline-referenced recovery criterion with explicit tolerance (`recovery_tolerance_abs_log2fc`, default 0.5), rate-floor and threshold sensitivity tables, and—where included in the design—a vehicle-only control arm.

**6. Was the primary view picked post hoc, and was the disease axis externally validated?** The answer to the first half must be "prespecified," accompanied by results for all four views; the pipeline's explicit rejection of `auto` view selection exists specifically to make that claim verifiable. The honest answer to the second half is typically "internal nested cross-validation has been completed; external validation remains to be performed"—the frozen `disease_signature_model.json` exists precisely so that another cohort can be scored as-is with `score-phenotype-signature` without refitting.

---

# Appendix A: Stage and CLI Command Quick Reference

`STAGE_ORDER` in the driver module `maxone_mea.bundled_workflows.run_mea_pipeline` (legacy compatibility entry point `workflows/run_mea_pipeline.py`) defines twenty-three stages. The "Scope" column distinguishes `per-recording` (one command emitted per recording), `global` (a single command emitted after per-recording stages), and `late` (per-recording, but consuming cross-recording models and therefore scheduled after `global`). In output paths, `R` denotes `recordings/RECORDING_ID` and `S` denotes the primary sorter name; fully frozen artifacts are locked in `derivatives/bundle_lock.json`, and standardized pharmacology paradigm outputs are written to `derivatives/recipes/<recipe>/`.

| # | Stage | Scope | Default | Underlying command | Primary outputs (relative to `DERIVATIVES`) |
|---|---|---|---|---|---|
| 1 | `qc` | per-recording | ✓ | `qc` | `R/qc/` |
| 2 | `scan-artifacts` | per-recording | ✓ | `scan-artifacts` | `R/artifacts/` |
| 3 | `vendor-mua` | per-recording | ✓ | `vendor-mua` | `R/vendor_mua/` |
| 3a | `drift-audit` | per-recording | ✓ | `drift-audit` | `R/drift_audit/` |
| 4 | `lfp` | per-recording | ✓ | `lfp` | `R/lfp/` |
| 4a | `lfp-pac` | per-recording | opt-in | `lfp-pac` | `R/lfp_pac/` (only for recordings passing the LFP eligibility gate) |
| 5 | `prepare` | per-recording | ✓ | `prepare` | `R/prepared_ap/` |
| 6 | `sort-prepared` | per-recording | ✓ | `sort-prepared` | `R/spikes/S/sorting/` |
| 7 | `sort-comparisons` | per-recording | optional | `sort-prepared --sorter <name>` | `R/spikes/<name>/sorting/` |
| 8 | `compare-sorters` | per-recording | optional | `compare-sorters` | `R/sorter_comparison/` |
| 9 | `postprocess` | per-recording | ✓ | `postprocess` | `R/spikes/S/sua/` |
| 10 | `export-waveform-review` | global | ✓ (manual review, required) | `export-waveform-review` | `group/S/waveform_review/` |
| 11 | `cluster-waveforms-group` | global | ✓ | `cluster-waveforms-group` | `group/S/waveform_clustering/` |
| 12 | `unit-features` | per-recording | ✓ | `unit-features` | `R/spikes/S/features/` |
| 13 | `cluster-baseline-activity` | global | opt-in | `cluster-baseline-activity` | `group/S/baseline_activity_clustering/` |
| 14 | `cluster-hierarchical-taxonomy` | global | opt-in | `cluster-hierarchical-taxonomy` | `group/S/hierarchical_taxonomy/` |
| 15 | `network` | per-recording | ✓ | `network` | `R/spikes/S/network/` |
| 15a | `spike-field` | per-recording | opt-in | `spike-field` | `R/spikes/S/spike_field/` (only for recordings passing the LFP eligibility gate) |
| 16 | `array-waveform-map` | per-recording | ✓ | `array-waveform-map` | `R/spikes/S/array_waveform_map/` |
| 17 | `sua-cluster-downstream` | global | opt-in | `sua-cluster-downstream` | `group/S/cluster_downstream/` |
| 18 | `phenotype-signatures` | global | opt-in | `phenotype-signatures` | `group/S/phenotype_signatures/` |
| 19 | `sua-detailed` | late | opt-in | `analyze_sua_detailed.py` + `plot_sua_detailed.py` | `R/spikes/S/sua_detailed/` |
| 20 | `summary-figures` | late | opt-in | `plot_summary.py` | `R/spikes/S/summary_figures/` |

Every stage directory contains a file named `run_manifest.json`.

Driver-level arguments:

| Argument | Default | Description |
|---|---|---|
| `--recordings` / `--events` | required | Validated metadata tables |
| `--config` | `configs/default.yaml` | Production runs should point explicitly to a reviewed configuration |
| `--output-root` | `derivatives` | Root directory for all derived outputs |
| `--stages` | `DEFAULT_STAGES` | Comma-separated list; unknown stage names raise an error listing all valid stages |
| `--quality-tiers` | `SUA_strict,SUA_lenient` | Forwarded to `unit-features` and `array-waveform-map` |
| `--baseline-label` | none | If omitted, may be supplied by `baseline_label` in the signature plan |
| `--label-column` | `phase` | Label column name in the event table |
| `--primary-cluster-view` / `--network-cluster-view` | `none` | Downstream views; must be specified explicitly |
| `--signature-plan` | none | Required when `phenotype-signatures` is selected |
| `--python` | current interpreter | Python interpreter used when generating commands |
| `--pulses` | none | Optional stimulation-pulse table (forwarded to `scan-artifacts`, `vendor-mua`, `drift-audit`, `prepare`, `postprocess`, and related stages) |
| `--sorter` | configured value | Overrides the primary sorter name (e.g., `mountainsort5`) |
| `--skip-completed` | off | Skips per-recording stages that are already complete with fresh inputs and config |
| `--clean-prepared-on-the-fly` | off | Immediately deletes a recording's `prepared_ap/recording.dat` cache once its `postprocess` finishes |
| `--ignore-manual-curation` | off | Explicitly bypasses mandatory manual review and uses automated quality tiers; logged in each stage manifest |
| `--discard-manual-review` | off | Allows rerunning `sort-prepared` / `postprocess` when a completed review already exists (review must be redone) |
| `--allow-stale-upstream` | off | Overrides upstream freshness checks; logged in `run_provenance.json` |
| `--version` | — | Prints the pipeline version |
| `--execute` | off | If omitted, only prints commands without running them |

The CLI (`axonflow <command>` / `mea <command>` / `python -m maxone_mea.cli <command>`) provides **9 high-level project commands** (`init`, `doctor`, `precheck`, `upstream`, `resume`, `analyze`, `status`, `report`, `clean`) and **24 low-level stage/utility commands** (33 subcommands in total). Beyond the commands registered in the stage table, the following low-level commands are intended for explicit manual invocation:

| Command | Purpose | Key arguments |
|---|---|---|
| `validate` | Validates recording/event contracts and biological-replicate identifiers | `--recordings` `--events` `--output-dir` |
| `inventory` | Audits H5 structure and generates filename-derived perfusion intervals | `--input-glob` `--output-dir` `--hash-mode` |
| `sort` | Sorts directly from H5 (includes `--duration-s` / `--max-channels` strictly for smoke tests) | `--recording` `--channel-qc` `--bad-intervals` `--sorter` |
| `group-summary` | Aggregates endpoints to the declared experimental/inference unit | `--features` `--mua-rates` `--network-summary` `--analysis-plan` |
| `apply-waveform-curation` | Applies manual curation decisions; **never called by the driver** | `--derivatives` `--browser-csv` or `--numbers-file` (the latter requires `--review-fingerprint`); optional `--recording-id` `--sorter` `--review-dir` |
| `score-phenotype-signature` | Applies a frozen disease axis to an independent validation cohort | `--phenotype-matrix` `--model` `--signature-plan` |

Almost every command accepts `--config` / `-c`, defaulting to the packaged `bundled_configs/default.yaml` (corresponding to `configs/default.yaml` at the repository root).

---

# Appendix B: Key Default Values

The values below are taken from `configs/default.yaml` (byte-for-byte identical to the packaged `src/maxone_mea/bundled_configs/default.yaml`). `maxwell_pharmacology.yaml` inherits from it via `extends: default.yaml` and overrides a small set of entries listed separately in the final table. **These are policy starting points, not universal biological truths**; any change must be documented in the Methods.

| Config section | Key | Default |
|---|---|---|
| `project` | `random_seed` / `hash_mode` | `20260715` / `fast` |
| `input` | `reader` / `reader_kwargs` | `auto` / `{}` |
| `events` | `transition_exclude_before_s` / `after_s` | `1.0` / `1.0` |
| `qc` | `chunk_duration_s` / `n_uniform_chunks` | `0.5` / `12` |
| `qc` | `adc_min_count` / `adc_max_count` | `null` / `null` |
| `qc` | `noisy` / `dead_log_rms_robust_z`, `flat_fraction_max`, `saturation_fraction_max` | `6.0` / `-6.0`, `0.98`, `0.0001` |
| `artifact_scan` | `scan_chunk_duration_s` / `metric_bin_s` / `channel_count` | `5.0` / `0.01` / `96` |
| `artifact_scan` | `voltage_threshold_sigma` / `channel_occupancy_threshold` | `10.0` / `0.25` |
| `artifact_scan` | `common_median_threshold_sigma` / `saturation_occupancy_threshold` | `12.0` / `0.10` |
| `artifact_scan` | `hard_mask_candidate_reasons`; `merge_gap_s` / `pad_before_s` / `pad_after_s` | `[saturation, flat_top_clipping]`; `0.05` / `0.01` / `0.02` |
| `preprocessing` | `freq_min_hz` / `freq_max_hz`; `common_reference` / `_scope` | `300.0` / `6000.0`; `median` / `global` |
| `preprocessing` | `silence_artifacts` / `silence_mode`; `kilosort_native_preprocessing` / `center_before_native_sorter` | `true` / `zeros`; `true` / `true` |
| `sorting` | `primary_sorter` / `comparison_sorters` | `kilosort4` / `[mountainsort5, spykingcircus2]` |
| `sorting` | `n_jobs` / `chunk_duration` (low-level math threads are controlled by the environment variable `MEA_NATIVE_THREADS`) | `8` / `5s` |
| `sorting.kilosort4` | `nblocks` / `do_correction` / `do_CAR` / `highpass_cutoff` / `nearest_chans` / `whitening_range` / `max_channel_distance` | `1` / `false` / `true` / `300` / `16` / `64` / `70` |
| `postprocessing` | `sparsity_radius_um` / `sparsity_spikes_per_unit` / `random_spikes_per_unit` | `70.0` / `100` / `500` |
| `postprocessing` | `waveform_ms_before` / `_after`; `principal_components_n_components` / `mode` | `1.0` / `2.0`; `3` / `by_channel_local` |
| `postprocessing.duplicate_detection` | `template_similarity_min` / `coincidence_fraction_min` / `coincidence_tolerance_ms` | `0.95` / `0.50` / `0.2` |

Three curation tiers (`_rule_failures` evaluates only rules present in the configuration; missing enhanced metrics never pass silently):

| Rule | `lenient` | `strict` | `enhanced_strict` |
|---|---|---|---|
| `num_spikes_min` | 100 | 500 | 500 |
| `snr_min` | 3.0 | 5.0 | 5.0 |
| `isi_violations_ratio_max` | 0.5 | 0.1 | 0.1 |
| `amplitude_cutoff_max` | — | 0.15 | 0.15 |
| `amplitude_cv_range_max` | — | — | 0.50 |
| `presence_ratio_min` | — | — | 0.80 |
| `drift_ptp_max` | — | — | 50.0 |
| `isolation_distance_min` | — | — | 20.0 |
| `l_ratio_max` | — | — | 0.20 |
| `nn_hit_rate_min` / `nn_miss_rate_max` | — | — | 0.90 / 0.10 |

The corresponding tier labels are `SUA_strict`, `SUA_lenient`, and `multi_unit_or_noise`; the enhanced tier is written separately into `quality_tier_enhanced` with values `SUA_high_confidence_sensitivity` or `not_high_confidence`.

| Config section | Key | Default |
|---|---|---|
| `features` | `burst_isi_s` / `min_spikes_for_isi` | `0.1` / `5` |
| `array_waveform_map` | `min_spikes_per_channel` / `max_spikes_per_channel` | `100` / `24` |
| `array_waveform_map` | `glyph_width_um` / `glyph_height_um` / `colormap` / `dpi` | `125.0` / `86.0` / `viridis` / `300` |
| `waveform_clustering` | `waveform_upsample_factor` / `primary_feature_set` | `10` / `shape_plus_waveform_pca` |
| `waveform_clustering` | `max_clusters` / `min_units_per_candidate_cluster` / `min_cluster_fraction` | `6` / `10` / `0.05` |
| `waveform_clustering` | `minimum_assignment_probability` / `minimum_silhouette` / `minimum_bic_improvement_vs_k1` | `0.80` / `0.25` / `10.0` |
| `waveform_clustering` | `minimum_subsample_ari` / `leave_one_group_out_ari` / `method_agreement_ari` | `0.80` / `0.75` / `0.75` |
| `waveform_clustering` | `minimum_groups_per_cluster` / `maximum_single_group_fraction` / `minimum_assigned_fraction` | `2` / `0.80` / `0.80` |
| `waveform_clustering` | `scaler` / `bootstrap_repeats` / `run_hdbscan` / `hdbscan_min_samples` | `robust` / `100` / `true` / `5` |
| `baseline_activity_clustering` | `min_baseline_spikes` / `min_gap_safe_isi_pairs` / `min_burst_spikes` | `100` / `50` / `3` |
| `baseline_activity_clustering` | `baseline_stationarity_windows` / `max_clusters`; remaining gating thresholds | `4` / `5`; identical to the identically named keys in `waveform_clustering` |
| `activity_patterns` | `rate_floor_hz` / `response_threshold_abs_log2fc` / `recovery_tolerance_abs_log2fc` | `0.001` / `0.5` / `0.5` |
| `activity_patterns` | `baseline_silent_spike_max` / `minimum_total_phase_spikes` / `credible_interval_level` | `4` / `15` / `0.95` |
| `cluster_downstream` | `permutations` / `minimum_trajectory_bin_coverage` / `network_view` | `2000` / `0.80` / `none` |
| `group` | `inference_unit` / `minimum_n_for_test` | `auto` / `6` |
| `phenotype_signatures` | `feature_missing_fraction_max` / `fdr_alpha` | `0.20` / `0.10` |
| `phenotype_signatures` | `minimum_inference_units_per_group` / `training_units_per_group` | `4` / `6` |
| `phenotype_signatures` | `maximum_healthy_effect_fraction` / `minimum_reversal_fraction` | `0.50` / `0.50` |
| `phenotype_signatures` | `outer_cv_folds` / `inner_cv_folds` / `off_axis_weight` | `5` / `4` / `0.25` |
| `network` | `bin_s` / `burst_threshold_scope` / `burst_threshold_mad` | `0.05` / `recording` / `6.0` |
| `network` | `burst_min_duration_s` / `burst_merge_gap_s` / `burst_min_participants` | `0.1` / `0.1` / `3` |
| `network` | `sttc_node_scope` / `sttc_dt_s` / `sttc_min_spikes` | `recording` / `0.01` / `20` |
| `network` | `max_pairs` / `descriptive_edge_threshold` | `500000` / `0.05` |
| `lfp` | `enforce_eligibility` / `max_hardware_hpf_hz` | `true` / `5.0` |
| `lfp` | `freq_min_hz` / `freq_max_hz` / `target_fs_hz` | `0.5` / `300.0` / `1000.0` |
| `lfp` | `filter_margin_ms` / `psd_chunk_s` / `welch_segment_s` / `welch_overlap` | `2000.0` / `60.0` / `4.0` / `0.5` |
| `lfp.coherence` | `enabled` / `min_segments`; `waveform_review.primary_tiers` / `max_spikes_per_unit` | `false` / `5`; `[SUA_strict, SUA_lenient]` / `500` |

Overrides in `maxwell_pharmacology.yaml` relative to defaults:

| Key | Override value | Rationale |
|---|---|---|
| `input.reader` | `maxwell` | Removes reliance on auto-detection |
| `qc.adc_min_count` / `adc_max_count` | `0` / `1023` | Verified native-count rails for MaxOne; without them `scan-artifacts` refuses to run |
| `artifact_scan.adc_min_count` / `adc_max_count` | `0` / `1023` | Same as above |
| `events.transition_exclude_before_s` / `after_s` | `10.0` / `60.0` | Physical perfusion-switch transients last far longer than 1 s |
| `events.duration_tolerance_s` | `90.0` | Allowed tolerance between phase-table duration and H5 duration |
| `sorting.kilosort4.do_correction` | `false` | Stationary ex vivo tissue does not require probe-motion correction |

---

# Appendix C: Core Terminology and Formulas

| Term | Definition | See |
|---|---|---|
| **MUA** | Multi-unit activity. Here specifically refers to MaxLab online threshold-crossing detections summarized per electrode using good-time denominators after subtracting masks. It measures "how much spiking occurs near this electrode" and may never be relabeled as SUA. | Chapter 9 |
| **SUA** | Single-unit activity. Units labeled `SUA_strict` or `SUA_lenient` after whole-recording spike sorting, waveform postprocessing, and quality tiering. Tier labels are policy classifications, not ground truth. | Chapters 10–11 |
| **Three quality tiers** | `SUA_strict` (passes all strict rules), `SUA_lenient` (fails strict but passes lenient rules), and `multi_unit_or_noise` (fails lenient rules). An orthogonal high-confidence sensitivity tier `SUA_high_confidence_sensitivity` is stored separately in `quality_tier_enhanced` to confirm that conclusions do not depend on tier thresholds, **never** to replace primary tiering—otherwise pharmacologically silenced units would be silently filtered out. | Chapter 11 |
| **hard mask and candidate** | Artifact scanning produces two outputs: candidate bins (`artifact_candidate_bins.parquet`, full diagnostic record) and the hard mask (`bad_intervals.parquet`, time actually excluded). Only reasons configured in `hard_mask_candidate_reasons` plus reviewed condition transition buffers enter the hard mask. Synchronous non-saturating events remain candidates by default because they may be genuine network bursts. | Chapter 8 |
| **good time** | Total duration remaining in an event window after subtracting intersecting hard-mask intervals, typically stored as `valid_duration_s`. It is the denominator of **every** rate: MUA rate, condition firing rate, every PSTH bin, *T* in STTC, and network-burst duration. | Section 4.2, Chapter 13 |
| **STTC** | Spike Time Tiling Coefficient. Defining *T*_A as the fraction of total good time covered by the union of ±*dt* windows around all spikes of unit A, and *P*_A as the fraction of A's spikes falling within ±*dt* of any spike of unit B, `STTC = 0.5·[(P_A−T_B)/(1−P_A·T_B) + (P_B−T_A)/(1−P_B·T_A)]`. The pipeline accumulates numerators independently across each mask-delimited good segment and divides by total good time. | Chapter 20 |
| **burst (within-unit burst)** | An ISI-defined unit-level metric: `burst_isi_fraction` is the proportion of a unit's ISIs that do not exceed `features.burst_isi_s` (default 0.1 s). It is a continuous feature rather than discrete event detection. | Chapters 13, 17 |
| **network burst** | A population-level event: spikes are binned at `bin_s` (0.05 s) to obtain population counts, with threshold `median + burst_threshold_mad × max(1.4826·MAD, 1)`; any contiguous excursion exceeding this threshold for at least `burst_min_duration_s` with at least `burst_min_participants` participating nodes counts as a network burst. Threshold scope is fixed at the recording level so conditions remain comparable. | Chapter 20 |
| **W / A / P / E four views** | Four independent lenses describing the same unit: W = waveform morphology (`waveform_cluster`, phase-agnostic), A = baseline activity dynamics (`baseline_activity_cluster`, declared baseline only), P = pharmacodynamic response pattern (`activity_pattern`, baseline/drug/recovery trajectory), and E = evoked response (`evoked_response_cluster`, requiring declared stimulus windows). View P is tagged `post_treatment_response_descriptor` and barred from disease-axis training. | Chapters 14, 19 |
| **inference unit** | The actual row entering statistical tests. `group.inference_unit: auto` automatically aggregates to `subject_id` whenever any `subject_id` contributes multiple experimental units, and otherwise keeps `experimental_unit_id`. Both `inference_unit_id` and `inference_unit_type` are recorded explicitly in the output tables. Units, electrodes, and time windows are never inference units. | Chapters 2, 23 |
| **disease axis** | An elastic-net logistic regression direction trained exclusively on healthy/disease **baseline rows**. It uses nested stratified cross-validation grouped by `subject_id`, within-fold median imputation and robust scaling, cluster-bootstrap AUC confidence intervals, label permutation testing, and outer-fold coefficient stability. The model is frozen to `disease_signature_model.json`, and intervention rows are projected only—never refitted. | Chapter 24 |
| **rescue score** | Given predicted disease probability *S* from the frozen model, `rescue = (median disease-baseline S − intervention S) / (median disease-baseline S − median healthy-baseline S)`. Near 0 indicates no rescue; near 1 indicates movement to the healthy baseline level. | Chapter 24 |
| **off-axis distance** | Root-mean-square magnitude of the component of a sample's displacement from the healthy centroid perpendicular to the disease axis. It asks whether an intervention moved the phenotype back toward health or pushed it into an unrelated abnormal region. Exploratory ranking uses `rescue − off_axis_weight × off_axis_excess` (default weight 0.25), which still does not constitute hit confirmation. | Chapter 24 |
| **output_class** | Label attached to every row produced by the LFP branch: `standard_lfp` when the eligibility gate passes, and `300hz_hpf_residual` when forced on a 300 Hz hardware high-pass recording by disabling `enforce_eligibility`. Residual outputs must never be relabeled as delta/theta. | Chapter 21 |
| **review fingerprint** | First 12 hexadecimal characters of the SHA-256 hash of a waveform-review export. Because unit IDs change meaning whenever sorting changes, browser storage namespaces, exported CSVs, and `apply-waveform-curation` validation are all keyed on this fingerprint to prevent applying decisions from one review page to units from a different sort. When using `--numbers-file`, it must be provided explicitly. | Chapter 12 |

---

# Appendix D: Decision Quick-Reference Table

| If you encounter | Where to look first and what to do |
|---|---|
| Uncertainty about whether a recording supports LFP | Chapter 21. Run `audit_maxwell_recording.py` first to inspect hardware HPF; compute standard LFP only at ≈1 Hz. On 300 Hz recordings, running `lfp` writes only an eligibility report—that is the correct output |
| `scan-artifacts` immediately errors on unconfigured ADC rails | Section 26.2. Supply verified native-count rails (`0`/`1023` for MaxOne) or remove `saturation` from `hard_mask_candidate_reasons`—choose one explicitly; do not bypass |
| Importing the CLI raises `Choice is not subscriptable` | Section 27.4. This is a host typer/click version incompatibility; switch to the pipeline's pinned environment |
| Far fewer good channels than expected | Chapter 7. Inspect the distribution of exclusion reasons (`dead` / `noisy` / `flat`) in `channel_qc.parquet` before deciding whether to re-route or accept; do not "rescue" bad channels by loosening thresholds |
| Very high masked fraction | Chapter 8. Inspect the reason column in `artifact_candidate_bins.parquet`: if dominated by synchronous non-saturating events, they are likely network bursts and do not belong in the hard mask |
| Disk nearly full | Section 27.5. Delete only `prepared_ap/recording.dat`; preview with dry-run first, delete only with `--apply` plus `--confirm-root`, and never claim full reclaimed space when `hardlink_count > 1` |
| Sorting succeeded but `postprocess` failed | Section 27.3. Keep `sorting/` and rerun only `postprocess`; do not rerun upstream QC |
| `prepared_ap/recording.dat` was deleted, yet waveform extraction is still needed | Section 27.3. Rebuild it with `prepare`; as long as inputs and config are unchanged, no downstream stages need to be rerun |
| `events.csv` changed | Section 27.3. Invalidate event-aligned features, network summaries, downstream analyses, and all figures; `sorting` may be kept if raw data and preprocessing did not change |
| Curation thresholds changed | Section 27.3. Quality tiers are assigned in `postprocess`, so rerun from `postprocess`; if only `--quality-tiers` changed, rerunning from `unit-features` suffices |
| Units were manually deleted, yet the group waveform model did not change | Chapter 12, Section 26.4. `cluster-waveforms-group` reads `putative_waveform_classes.parquet` directly and must receive `--manual-decisions` from the driver; include it in the same invocation as `unit-features` |
| Waveform clustering reported *k* = 1 | Chapters 15, 16. This is a valid conclusion—report it as "one continuum"; never swap feature sets or loosen gates to manufacture *k* > 1 |
| Running only downstream stages in a second pass and unsure whether upstream artifacts will be picked up | Sections 3.4, 26.5. Downstream inputs resolve against artifacts on disk; read the `# input ...` lines printed in dry-run mode (`freshly produced` / `picked up existing` / `absent`) |
| Temptation to select the primary view by between-group differences | Chapters 14, 19, Section 28.4. Do not do this. The primary view must be prespecified and all remaining views reported as secondary; `auto` is explicitly rejected in code |
| Network density "dropped" after drug administration | Chapter 20. Verify first that `sttc_node_scope` is `recording`: only a fixed node universe keeps the density denominator invariant across conditions |
| Washout looks like recovery | Chapter 18, Section 28.4. Check whether transition masks are visible, what recovery tolerance was used, and what sensitivity tables show; slow rundown and genuine recovery cannot be separated in a single-arm design |
| A reviewer asks what *n* is | Chapters 2, 23, Section 28.4. Answer with the number of animals/donors, placing slice and unit counts in parentheses; label single-recording studies "descriptive" |
| Validating the disease axis on an independent cohort | Chapter 24. Load the frozen `disease_signature_model.json` via `score-phenotype-signature` **without refitting**, and declare success criteria beforehand |
| Preparing to declare an analysis complete | Sections 27.1, 28.3. Walk through the completion checklist item by item, verify all manifests, source-data tables, and figures are present, and state LFP eligibility status explicitly |
| Combining two batches of results | Section 27.3. Compare `config` and `packages` in manifests from both sides before merging; outputs generated under different event tables, masks, sorter versions, or curation policies must never be silently merged |
