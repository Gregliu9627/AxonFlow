<div class="part-title">
  <div class="part-no">PART I</div>
  <div class="part-name">Understanding the Full Chain of Evidence</div>
  <div class="part-desc">Understand what qualifies as evidence first, before studying each algorithm.</div>
</div>

# 1. Pipeline Objectives and Boundaries

## 1.1 What It Solves Is Not a Single Algorithmic Problem

In an HD-MEA pharmacology experiment, the path from adding a drug to the bath perfusate to writing a manuscript simultaneously confronts at least five distinct classes of problems:

- **Data engineering**: A single MaxOne H5 file contains nearly a thousand routed channels and hundreds of millions of frames, easily reaching hundreds of gigabytes in raw size—requiring clear decisions on what to cache, what to discard, and what must never be lost.
- **Signal quality**: Which electrodes are dead, which time segments are contaminated by perfusion switches, and which synchronous events are artifacts versus genuine network bursts.
- **Measurement modeling**: Threshold crossings, sorted single units, and local field potentials measure completely different physical objects, and each supports a different class of conclusions.
- **Phenotyping**: Whether hundreds of units truly form reproducible subpopulations, or merely represent an artificially partitioned continuum.
- **Statistics**: When hundreds of units come from three to five animals, what is the true biological N?

The core architectural design of this pipeline is to separate these five problem classes, leaving auditable tables, status flags, and provenance records at every layer. Thus, when a downstream result reports "firing rate decreased after drug application," you can trace upward layer by layer: is this a pharmacological effect, or did the masking policy change, did sorting parameters change, did a single slice contribute an excessive number of units, or was there simply no usable data in the final phase?

## 1.2 What Conclusions the Pipeline Can Support

It is well suited to answer:

- Whether firing, bursting, or synchrony in MUA or SUA changes before versus after drug administration;
- Whether the composition or internal state of an anonymous extracellular phenotype (waveform morphology, baseline activity dynamics, or pharmacodynamic response pattern) changes;
- Whether temporal network coupling (STTC edges, network bursts) changes;
- Whether LFP band power changes, when hardware conditions permit;
- Whether an intervention pulls a disease-state network phenotype back toward a healthy reference position.

It cannot by itself prove:

- That an extracellular waveform class corresponds to a specific molecularly, transcriptionally, or neurotransmitter-defined cell type;
- That a functional coupling peak represents a direct synaptic connection;
- That a larger number of units equates to stronger independent biological evidence;
- That a cluster appearing separated in a two-dimensional projection represents a genuine biological cell class;
- That a candidate compound has therapeutic value—the pipeline quantifies only network-level reversal; viability and toxicity require orthogonal experiments.

## 1.3 Boundary Between Automation and Experimenter Responsibility

The automated workflow is suited for deterministic work: stage ordering, mask propagation, time-axis conversion, feature computation, pre-declared validation gates, FDR correction, provenance logging, and artifact export. Because the rules for these tasks are unambiguous, doing them manually is only slower and more error-prone.

The experimenter must personally take responsibility for the following:

- The true experimental design and the meaning of `subject_id` and `experimental_unit_id`;
- The physical semantics, start/end times, and concentrations of each phase;
- Whether the hardware high-pass filter is set to 1 Hz or 300 Hz, and the resulting feasibility of LFP analysis;
- The true numeric values of the ADC rails, and which artifact reasons are permitted to enter the hard mask;
- Which of the four phenotype views is the **pre-specified** primary view;
- The rationale for every unit excluded during manual waveform review;
- Whether the conclusions exceed what the data can support.

> **Why not let the pipeline make these decisions automatically?**
> Because they are not purely numerical optimization problems. Choosing the sorting parameters that yield the most units, selecting the phenotype view that maximizes between-group separation, or picking the most significant time window quietly turns the research question into a search for the best-looking result, creating circular analysis. The pipeline can refuse to execute a downstream analysis that lacks a declared primary view—and it does (Chapter 19)—but it cannot judge for you which view is biologically primary.

---

# 2. From a Single Recording to Animal-Level Conclusions

## 2.1 The Four-Level Hierarchy

Data from an MEA pharmacology study naturally fall into four levels, and every table in the pipeline explicitly belongs to one of them:

```text
subject / animal          ← true independent biological sample
  └── experimental_unit   ← slice or well; may serve as a sample under specific designs
        └── recording     ← a single continuous acquisition (one H5 file)
              └── event   ← phase: baseline / drug / washout
                    └── unit / electrode / window   ← measurement objects, not samples
```

The bottom level is the most numerous and the most tempting: hundreds of units, thousands of electrodes, dozens of time windows. None of them are biological replicates. Treating them as independent samples is the most common—and most fatal—error in studies of this kind.

## 2.2 "Aggregate First, Test Second"

The pipeline's statistical discipline can be condensed into a single sentence: **for any between-group inference, data must first be aggregated to the unit of inference before statistical testing is performed.**

Specifically, features are computed at the recording level, then aggregated to `experimental_unit_id`, and—if multiple slices from the same animal are detected—automatically escalated and aggregated to `subject_id`. Only after aggregation is complete are Welch's tests, bootstraps, permutation tests, and cross-validation permitted to run.

This discipline is enforced in code, not merely recommended. `contracts.py` rejects tables lacking an experimental unit; the aggregation functions in `group.py` and `signatures.py` reject inputs with an incomplete unit × event grid (Chapter 24); and cross-validation is grouped by subject so that the same animal can never appear in both the training and test sets.

## 2.3 Time Windows Are Not Replicates

Long-duration recordings make it tempting to treat every time window as a sample—after all, a two-hour recording can be partitioned into more than a hundred windows, suddenly making the sample size look ample. However, adjacent windows from the same slice are strongly correlated and provide far less independent information than the window count implies.

The pipeline's approach is to use windows to describe **temporal dynamics** (onset, plateau, recovery), not to increase statistical power. Trajectory testing uses a paired permutation test with a single sign flip applied to the entire trajectory precisely because individual bins within a trajectory are not exchangeable (Chapter 19).

## 2.4 Two Time Axes

Two time axes coexist inside the pipeline, and confusing them introduces subtle, hard-to-detect errors:

| Time Axis | Meaning | Where It Is Used |
|---|---|---|
| Acquisition time | Absolute seconds from the start of the recording | events tables, mask intervals, spike timestamps, all denominators |
| Clean time | Continuous coordinate formed by splicing unmasked segments after removing masks | Equal-exposure sub-window partitioning for baseline stationarity audits |

Except where clean time is explicitly declared, all computations are performed on the acquisition time axis. This is particularly important for ISIs: consecutive spikes straddling a masked gap are far apart on the acquisition time axis, yet no observation took place between them—treating that interval as a genuine ISI is invalid (Chapter 13).

---

# 3. Stage Registry, Dependencies, and Re-Entry

## 3.1 Stage Inventory and the High-Level `mea` Entry Point

For routine wet-lab analysis, it is recommended to drive the full workflow directly through the 9 commands of the high-level CLI `mea` (equivalent to `axonflow`: `mea init / doctor / precheck / upstream / resume / analyze / status / report / clean`). Underneath, the driver module `maxone_mea.bundled_workflows.run_mea_pipeline` (and its compatibility wrapper `workflows/run_mea_pipeline.py`) maintains an ordered stage registry. Its ordering is not decorative; it encodes real data dependencies:

```text
qc → scan-artifacts → vendor-mua / drift-audit / lfp / lfp-pac
   → prepare → sort-prepared → sort-comparisons → compare-sorters
   → postprocess → export-waveform-review → cluster-waveforms-group
   → unit-features → cluster-baseline-activity → cluster-hierarchical-taxonomy
   → network / spike-field → array-waveform-map
   → sua-cluster-downstream → phenotype-signatures
   → sua-detailed / summary-figures
```

Here, `lfp` and `lfp-pac` form a parallel branch: they attach after QC and artifact scanning and are completely independent of spike sorting, because local field potentials do not require spikes. `drift-audit` also runs during `mea precheck` to diagnose the causes of MUA decline prior to GPU spike sorting.

## 3.2 Default Stages vs. Opt-In Stages

By default, the pipeline runs a single primary spike sorter and pauses for a human decision after `export-waveform-review` writes out the review pages.

| Opt-In Stage | Purpose |
|---|---|
| `sort-comparisons`, `compare-sorters` | Compute agreement across multiple spike sorters |
| `lfp-pac`, `spike-field` | Coupling analyses for recordings with a low hardware high-pass filter |
| `cluster-baseline-activity`, `cluster-hierarchical-taxonomy` | Stratification using confirmed baseline labels |
| `sua-cluster-downstream`, `phenotype-signatures` | Test group phenotypes according to the experimental design |
| `sua-detailed`, `summary-figures` | Detailed analysis of baseline, treatment, and recovery phases |

`apply-waveform-curation` goes one step further: it is not in the stage registry at all, and the driver will never invoke it automatically. Deleting units is a decision that requires human accountability.

## 3.3 Dry-Run Is the Default Behavior

By default, the driver only **prints** the commands to be executed; actual execution requires passing `--execute`. This may seem verbose, but a full run writes hundreds of gigabytes and occupies a GPU for hours. Verifying paths, event tables, artifact policies, and spike sorters beforehand is far cheaper than discovering after the run finishes that the event table pointed to a different experiment.

## 3.4 Downstream Inputs Are Resolved from Disk

Earlier versions had a subtle issue: a downstream stage could receive an upstream artifact only if the producing stage was **selected in the same invocation**. As a result, when a second pass ran only `--stages phenotype-signatures`, even when waveform clustering outputs already existed on disk, the signature stage did not receive `--waveform-classes` and silently produced signatures missing waveform stratification.

Now, every such input is resolved as an on-disk artifact, and its source is printed explicitly:

```text
# input array-waveform-map SUA features: picked up existing on-disk artifact -> .../unit_waveform_features.parquet
# input array-waveform-map SUA templates: absent (stage 'postprocess' not selected and no artifact at ...); flag omitted
```

All three states—produced in this run, existing on disk, or genuinely absent—are reported explicitly, and missing inputs are explicitly omitted rather than silently ignored.

---

# 4. Seven Scientific Principles Across the Entire Workflow

These seven principles are not slogans; each has a corresponding enforcement point in the codebase. Once you understand them, most of the pipeline's design decisions no longer need to be memorized.

## 4.1 QC-First: Decide What Remains Observable First

Before computing any biological quantity, first determine which electrodes are trustworthy and which time segments are trustworthy. Reversing this order (computing features first and excluding data afterward) allows exclusion criteria to be influenced by the results, creating circularity.

## 4.2 Mask-Aware: Masks Must Enter the Denominator

Masked time is not merely "unused"—it must be subtracted from the denominator of every rate calculation. If 20 seconds of a 60-second phase are masked, the rate denominator is 40 seconds rather than 60 seconds. This principle runs through MUA rates, condition firing rates, every PSTH bin, the T value in STTC, and network burst durations.

## 4.3 Unit Honesty: Counts Are Not µV

QC and artifact scanning operate entirely in the native ADC counts domain. Conversion to microvolts—and labeling axes in µV—is permitted only when a verified LSB is read from the H5 header. When gain is unavailable, figures and tables are uniformly labeled `adc_counts`. Amplitudes provided by the vendor are labeled `vendor_native_unverified`, because their calibration has not been independently verified.

## 4.4 Biological N: Animals Are the Samples

See Chapters 2 and 23. Units, electrodes, and time windows are not replicates.

## 4.5 Group-Blind: Group Labels Enter Only at the End

Phenotype clustering is completely blind to experimental group membership. Fitting of waveform classes and baseline activity classes never sees healthy/disease labels, and the disease axis is trained solely on baseline data with intervention labels explicitly rejected. Group information enters only at the final statistical layer.

## 4.6 Fail-Loud: Silent Degradation Is the Most Dangerous Failure

An explicit error is noticed and corrected; a silent degradation propagates all the way into a manuscript. Accordingly, the pipeline deliberately chooses to fail loudly in multiple places:

| Situation | Legacy Behavior | Current Behavior |
|---|---|---|
| Mask reasons include saturation, but ADC rails are not configured | Silently produced an empty mask | Fails immediately with an error |
| Spike channel IDs and QC channel IDs have mismatched namespaces | All rates silently became 0 Hz | Raises an error and lists sample IDs from both sides |
| Event window falls completely outside the recording | Reported 0 Hz (appearing like complete silencing) | Reports NaN and sets a flag |
| Unit × event grid is missing zero-firing rows | Silently inflated mean firing rates | Raises an error requiring explicit zero rows |
| Already-filtered data paired with a sorter with native preprocessing | Silently double-filtered | Raises an error and provides an escape-hatch flag |

## 4.7 Reproducibility: Seeds, Manifests, and Freezing

All stochastic procedures are driven by a unified configured seed; every stage writes a run manifest recording configuration, software versions, input paths, and hashes; manual review decisions are archived together with page fingerprints; and disease-axis models are frozen as JSON for verbatim application to external validation cohorts without refitting.

> **Which of these seven principles is easiest to bypass?**
> It is 4.5 (group-blind). Bypassing it has no technical barrier—it is violated simply by "peeking at which view shows the largest between-group difference and then designating it as the primary view," and nothing in the output artifacts will reveal that it occurred. All the pipeline can do is reject `auto` view selection, require an explicit declaration, and preserve the unselected views as secondary results; upholding the rest is up to the researcher.
