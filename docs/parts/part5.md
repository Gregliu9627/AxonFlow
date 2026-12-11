<div class="part-title">
  <div class="part-no">PART V</div>
  <div class="part-name">Phenotyping: Four Independent Views</div>
  <div class="part-desc">How to group sorted units without slicing a continuum into spurious cell types.</div>
</div>

# 14 Why Four Independent Views (W/A/P/E)

## 14.1 Four Distinct Ways to Describe a Single Unit

The same sorted unit can be characterized from four distinct perspectives:

| View | Code | Feature Source | Question Answered |
|---|---|---|---|
| Waveform morphology | W | Interpolated shape of the primary-channel template | What does its extracellular action potential look like? |
| Baseline activity dynamics | A | Firing rate, ISI, burst, and ACG metrics within the declared baseline window | How does it fire before drug application? |
| Pharmacodynamic response | P | Phase-wise rate changes relative to baseline | How does it respond to the drug? |
| Evoked response | E | Responses within declared stimulation windows | How does it respond to stimulation (optional)? |

The essential point is this: **these four views are not four measurements of the same thing, but four distinct biological questions.** A narrow-waveform unit does not necessarily fire at high frequency; a pharmacologically inhibited unit need not belong to any single waveform class. The pipeline therefore fits, names, and stores all four views completely independently, prohibiting merged interpretation unless the data themselves demonstrate a correspondence.

## 14.2 What Goes Wrong with Conventional Practice

A widespread convention is to first split units into narrow and broad bins by trough-to-peak duration, label them FS/RS (fast-spiking interneurons / regular-spiking pyramidal cells), and perform all subsequent analyses inside those two strata. This practice suffers from three flaws:

First, extracellular waveform duration is a continuous variable. In many preparations its distribution is not bimodal at all, so the cut point is dictated by histogram bin width rather than biology.

Second, even when the distribution is genuinely bimodal, "narrow waveform = inhibitory interneuron" is only a statistical tendency in most brain regions, not a strict equivalence. Treating it as a cell-type annotation causes every downstream claim built on that label to inherit an unverified assumption.

Third, once the FS/RS frame is imposed, View A and View P collapse into sub-analyses "within FS" and "within RS," forfeiting their ability to discover structure independently.

Instead, the pipeline names waveform clusters neutrally—`waveform_class_0`, `waveform_class_1`—rather than FS/RS, and includes a
`waveform_phenotype_interpretation` column in every output table explicitly stating that these labels reflect extracellular morphology only, not intrinsic firing phenotype, neurotransmitter identity, or excitatory/inhibitory class.

## 14.3 Discipline in Naming and Retention

Every view's taxonomy defines three categories of "non-cluster" labels that must be preserved rather than dropped or force-assigned:

- `*_continuum`: the data do not support multiple clusters; all units form a single continuum. This is a **valid scientific outcome**, not a failure.
- `*_ambiguous`: a multi-cluster solution is supported, but this particular unit lacks sufficient assignment confidence.
- `*_invalid` / `insufficient`: the unit lacks the prerequisite features for this view (e.g., a template truncated at the extraction window boundary, or too few baseline spikes).

Downstream analyses must retain these units as an explicit component (`unassigned_withheld`) rather than silently removing them from the denominator—otherwise an apparently higher proportion of a given class in one group may simply reflect more units in that group being withheld as uncertain.

> **Why is k=1 a scientific result rather than a failure?**
> Because reporting that "the waveforms in this dataset form a continuum" is itself informative and falsifiable biology. Conversely, forcing a two-way split and labeling it FS/RS grounds every subsequent group comparison on an untested partition. The pipeline would rather output `single_waveform_continuum` than fabricate a false dichotomy that merely looks more like a textbook figure.

---

# 15 The Shared Clustering Engine: Gating Chain and the k=1 Null Model

This is the single most important chapter in the manual. View W and View A share the same clustering engine (`src/maxone_mea/clustering.py`) and are therefore governed by an identical scientific contract; `celltypes.py` and `activity_clusters.py` are responsible solely for their respective feature construction and output tables.

## 15.1 The Fundamental Difficulty of Unsupervised Clustering

Feed isotropic Gaussian noise into any clustering algorithm and it will still hand back "clusters." The algorithm itself cannot tell you whether those clusters are real. The real question is therefore never "which clustering algorithm should we use?" but rather "**what evidence justifies accepting a multi-cluster solution?**"

The pipeline answers this with a sequential gating chain: a candidate model must pass every gate below; failure at any single gate falls back to k=1.

## 15.2 The Gating Chain

| Gate | What It Checks | Default Threshold |
|---|---|---|
| Model evidence | ΔBIC relative to the best k=1 null model across covariance families | ≥ 10 |
| Effective cluster size | Number of units in the smallest cluster | ≥ max(10, 5% of total) |
| High-confidence cluster size | Number of units in the smallest cluster under method-adapted confidence threshold | Same as above |
| Separation | Silhouette score | ≥ 0.25 |
| Perturbation stability | Mean ARI across 80% subsampling refits | ≥ 0.80 |
| Stability coverage | Fraction of subsampling folds that successfully refit | ≥ 80% |
| Cross-subject stability | Leave-one-subject/recording-out refit ARI | ≥ 0.75 |
| Group coverage | Minimum subjects/recordings per cluster; maximum share from any single subject/recording | ≥ 2; ≤ 80% |
| Assignment rate | Fraction of units assigned (non-noise) | ≥ 0.80 |
| Cross-method consensus | ARI against an independent clustering method at the **same k** | ≥ 0.75 |

These gates are not redundant ornaments; each guards against a distinct failure mode. BIC guards against overfitting; cluster size prevents "three outliers forming their own class"; silhouette guards against poorly separated overlap; subsampling and leave-one-out stability guard against partitions that collapse on slightly different data; group coverage prevents a cluster from simply being "that one slice"; and cross-method consensus guards against artifacts of GMM's parametric assumptions.

## 15.3 The k=1 Null Model Must Span Covariance Families

This is the subtlest—and most easily bungled—link in the entire chain, and it warrants dedicated explanation.

In a Gaussian mixture model (GMM), the covariance family dictates what cluster geometries can be represented: `diag` assumes features are uncorrelated within each cluster, whereas `full` allows arbitrary correlations. Suppose your data form **a single correlated Gaussian cloud**—as naturally occurs in View A across strongly correlated features such as log firing rate, burst rate, and fraction of spikes in bursts. Then:

- a `full`-covariance k=1 model describes the cloud cleanly;
- a `diag`-covariance k=1 model **cannot**, because it assumes zero correlation;
- yet two `diag` Gaussians placed end-to-end along the correlation axis approximate that tilted distribution remarkably well.

Consequently, if ΔBIC is computed only within the same covariance family (`diag` k=2 versus `diag` k=1), the multi-cluster model wins effortlessly—not because two clusters exist, but because the null model was artificially handicapped.

This failure mode was reproduced numerically during auditing: on a single 2D correlated Gaussian cloud with ρ=0.9 (ground-truth k=1, n=300), `diag` k=2 achieved ΔBIC = 187.6 over `diag` k=1 (threshold 10), silhouette = 0.52, 80% subsampling ARI = 0.919, and cross-method consensus ARI = 0.834 against independent K-means—**passing every single gate in the table above**. Because K-means also slices stably right down the major axis, neither stability nor consensus gates can catch this mistake. Meanwhile, the true best model, `full` k=1, had a BIC of 1226.7—vastly better than `diag` k=2 (1540.5)—yet it was never fit and never entered the comparison.

The current implementation **unconditionally fits a `full`-covariance k=1 model** in the model grid (even if `full` is omitted from the configured candidate families), computes ΔBIC strictly against the **best single-component null model across all families**, and records the winning null family in `null_bic_covariance_type` in the diagnostics table. This applies identically to both View W and View A.

> **Why is this gate more critical than all the others?**
> Because it is the only gate capable of recognizing that "the entire cloud is actually a single cluster." Every other gate tests "given that we make a cut, is the cut stable and clean?"—and slicing straight across the middle of a continuum is often remarkably stable and clean. Only comparison against a proper null model asks "should we cut at all?"—and once the null model is handicapped, that question always receives an affirmative answer.

## 15.4 Confidence Thresholds Must Be Adapted to Each Method

GMM returns posterior probabilities and HDBSCAN returns density-based membership probabilities; both are genuine probabilities directly comparable to `minimum_assignment_probability` (default 0.80).

K-means and Ward clustering produce no probabilistic outputs. The pipeline maps per-sample silhouette scores onto [0, 1] as a pseudo-confidence via `(silhouette+1)/2`. Comparing that score directly against 0.80 is equivalent to requiring per-sample silhouette ≥ 0.6—a far harsher bar than the silhouette gate itself (0.25). In benchmark tests on two genuine clusters separated by 3σ, only 32.5% of K-means samples reached 0.8 under this mapping, compared with 91.5% under GMM posteriors on the exact same data.

The consequence is not merely "being stricter": K-means and Ward candidates routinely fail the high-confidence cluster-size gate, leaving valid GMM multi-cluster solutions without a consensus partner and forcing fallback to k=1 for "lack of independent method support." Although conservative in direction, this is artificial conservatism caused by conflating two incommensurable scales.

The engine now resolves this through `confidence_threshold_for_method()`: probabilistic methods use the posterior probability threshold, whereas silhouette-based methods use the exact remapped equivalent of the silhouette gate (0.25 → 0.625). Each candidate records the effective threshold in `confidence_threshold_applied`.

## 15.5 Cross-Method Consensus Requires the Same k

Cross-method consensus means that "a different, independent algorithm recovered essentially the same partition on the same data." Allowing a GMM k=3 solution to match against a K-means k=2 solution via ARI cannot establish substantive agreement—a high ARI only indicates concordance at a coarser split and provides no support for k=3.

The engine now requires a consensus partner to satisfy three conditions: a distinct algorithm, the exact same fitted row set, and **the exact same effective number of clusters**.

## 15.6 Rescaling Must Be Refit Inside Every Stability Fold

Subsampling and leave-one-out stability audits ask: "Had this subset of data been absent, would we still obtain the same partition?" If a fold reuses a scaler fit on the full dataset (the global median and IQR of `RobustScaler`), held-out rows still leak into the retained rows' coordinates through the scaling parameters—the exact leakage a leave-one-out audit is meant to prevent.

The engine therefore refits scaling inside every fold: `_fold_values()` takes raw feature values and the fold transform rather than a pre-scaled matrix. Furthermore, if a fold refit collapses into a single cluster, it is scored as ARI = 0 rather than discarded: collapse is direct evidence of instability, and dropping collapsed folds would allow a partition that almost never reproduces to report a near-perfect mean ARI.

## 15.7 Selection Order: Robustness First, Aesthetics Second

When multiple candidates pass every gate, selection proceeds in strict priority order:

1. Highest **minimum** across the three robustness scores (subsampling ARI, leave-one-out ARI, and cross-method consensus ARI);
2. Higher silhouette score;
3. Lower Davies-Bouldin index;
4. Smaller k;
5. Better BIC.

Maximizing the weakest link first prevents selecting a model that excels on one metric while barely scraping past another. Preferring smaller k directly implements Occam's razor.

## 15.8 Every Diagnostic Must Be Written to Disk

Every candidate model's pass/fail status on every gate is written as Boolean columns in `*_model_diagnostics.parquet`; the chosen model is marked `selected_primary`; and the rationale for accepting a multi-cluster solution or falling back to k=1 is recorded in the single-row `*_selection_summary.parquet`. This enables reviewers to independently test questions such as "would the conclusion change if the silhouette gate were lowered to 0.2?"

---

# 16 View W: Waveform Morphology and the Group-Level PCA Basis

## 16.1 Features Must Be Invariant to Gain and Electrode Distance

Extracellular waveform amplitude depends simultaneously on the neuron itself, its distance from the recording electrode, and hardware gain. Including raw amplitude in clustering features turns "this unit sits close to an electrode" into a spurious phenotypic dimension.

View W therefore uses only two classes of features:

- **Interpolated morphological scalars**: trough-to-peak duration, negative half-width, peak-to-trough ratio, and amplitude-normalized repolarization slope measured on a 10× cubic-spline upsampled grid. Measuring on an interpolated grid rather than native sample points ensures comparability across recordings acquired at different sampling rates.
- **Gain-normalized template PCA**: the primary-channel template is baseline-subtracted and divided by its peak-to-peak amplitude prior to PCA, retaining the top three principal components.

Native-grid durations and raw amplitudes are still computed and saved, but strictly as audit columns excluded from clustering.

## 16.2 Group-Level Models: One Shared Basis

Pooling multiple recordings introduces a classic trap: per-recording `waveform_pc1` scores come from independently fit PCA bases whose axes—and even signs—can differ across recordings. Concatenating them as though they inhabited a single feature space can make an identical population of waveforms appear as a "bimodal distribution separated by recording."

`cluster-waveforms-group` avoids this by reading the **templates themselves** exported from each recording (`unit_template_waveforms.parquet`), fitting **one** shared PCA basis across the pooled templates, and projecting all units onto that common basis. When templates are unavailable, the entire PCA feature block is dropped and clustering falls back to scalar morphological features—preferring less information over clustering incommensurable coordinates.

## 16.3 Trough Alignment Is Mandatory Before Regridding

Templates are extracted around spike timestamps, and extraction windows (how much time precedes the trough) can vary across recordings. Regridding directly from `t=0` allows a mere 0.5 ms horizontal shift in one recording to make PC1 encode timing offset rather than waveform shape—reintroducing the exact recording-driven separation that the shared basis was meant to eliminate.

In implementation, each template is first aligned to its interpolated trough before regridding onto the common time span shared by all aligned units, and the diagnostics table records `waveform_pca_alignment=trough_aligned`.

## 16.4 Proportional Handling of Missing Templates

If an entire recording in a cohort lacks a template file, the PCA block gracefully degrades to scalar morphology rather than flagging all of that recording's units as morphologically invalid. If only isolated units lack templates, they receive the dedicated status `waveform_missing_template_pca`, distinct from genuinely invalid morphology (`waveform_invalid`). The logic is simple: their scalar morphological measurements remain completely valid; only the template waveform file is absent.

## 16.5 Polarity and Triphasic Waveforms

Before feature extraction, templates undergo polarity normalization: if the absolute magnitude of the positive peak exceeds that of the negative trough, the entire waveform is inverted. While appropriate for the vast majority of extracellular somatic spikes, this flips rare axonal waveforms whose positive repolarization peak exceeds their negative trough. This is a known limitation; when interpreting unusual extreme morphologies, inspect the raw unflipped templates.

---

# 17 View A: Baseline Activity Dynamics

## 17.1 Hard Gating on the Declared Baseline

View A answers the question "how does this unit fire before drug administration?" Its features may come **exclusively** from the phase explicitly declared via `--baseline-label`, enforced by exact string equality. Activity during drug, washout, or delayed phases is excluded before feature computation even starts.

This is not about computational efficiency, but about circularity: if drug-phase activity leaks into View A features, then a claim like "class A2 increases after drug application" becomes a tautology—class A2 was defined using post-drug behavior in the first place.

## 17.2 Four Equal-Weight Feature Blocks

Features are organized into four blocks; within each block, features are robustly scaled and then multiplied by 1/√(number of features in block) so that all four blocks carry equal total weight:

| Block | Features |
|---|---|
| Activity level | log1p firing rate |
| ISI dynamics | ISI CV, CV2, LV, pause fraction (ISIs longer than 3× median ISI) |
| Burst dynamics | log1p burst rate, fraction of spikes in bursts, log1p mean burst duration, log1p mean spikes per burst |
| Autocorrelation | Short/long density ratio of the positive-lag ACG, short-lag pair fraction |

Without block balancing, the four-feature burst block would automatically exert four times the influence of the single-feature activity-level block—turning domain weighting into an accidental function of "how many metrics I happened to invent for each block" rather than scientific judgment.

## 17.3 Gap-Safe Computation: ISIs Spanning Masks Are Spurious

All ISI, CV2, LV, burst, and ACG statistics are computed strictly **within** each contiguous clean interval and then aggregated across intervals. Adjacent spikes separated by a masked gap were not continuously observed, so their time difference is not a true ISI. Without interval splitting, a fragmented baseline systematically injects spurious long ISIs, pushing units artificially toward the "irregular firing" end of feature space.

## 17.4 Silent Units Must Not Report a Constant ACG

The short/long ACG density ratio uses Jeffreys half-count smoothing to prevent division by zero on sparse spike trains. However, a unit with **zero spikes** during baseline has no autocorrelation whatsoever; returning the smoothing constant would assign it a spurious value resembling a "bursting tendency." Such units now report NaN.

## 17.5 Stationarity Is an Audit Metric, Not a Clustering Feature

The baseline is partitioned into four sub-windows of equal clean exposure to compute the firing-rate coefficient of variation and the first-to-last log rate ratio. These quantities are tagged `audited_not_used_for_clustering` and are **excluded** from clustering.

The reason is straightforward: feeding drift into clustering risks discovering a "dying-slice" cluster. That reflects preparation health rather than neuronal phenotype and should be handled separately as an exclusion criterion or covariate rather than folded into biological subtypes.

> **What is the easiest way to corrupt View A?**
> Pointing `--baseline-label` at an overly broad label (such as a generic "no-drug" label spanning both the pre-drug 5 minutes and the post-drug washout). The pipeline checks only exact string equality—it cannot verify semantic purity. Once washout leaks into baseline, View A classes simultaneously encode pre-drug state and post-drug residual effects, while every downstream interpretation assumes they represent only the former.

---

# 18 View P: Pharmacodynamic Response Patterns

## 18.1 Baseline-Referenced Recovery Semantics

View P does not perform clustering; instead, it assigns every unit to a predefined response pattern using rule-based classification grounded in two log rate ratios: treatment relative to baseline, and recovery relative to baseline.

The taxonomy consists of a fixed list of thirteen classes, covering inhibition and activation each subdivided into "returned near baseline," "partial or overshoot recovery," and "sustained/non-recovering," alongside units recruited or suppressed only during recovery, baseline-silent units, and two explicit "indeterminate" categories.

## 18.2 Count Uncertainty Must Enter the Classification

A unit firing 3 spikes during baseline and 1 spike during treatment shows an apparently large negative log ratio, yet carries enormous statistical uncertainty. The pipeline uses a Gamma-Poisson approximation with a Jeffreys prior to compute the posterior mean and variance of the log rate ratio, requiring directional calls to be backed by the credible interval (`require_credible_direction: true`, 95% level).

Units whose point estimate crosses the fold-change threshold but whose credible interval still spans "no change" are labeled `uncertain_response` rather than assigned a direction; units with fewer total spikes across phases than `minimum_total_phase_spikes` (default 15) are labeled `insufficient_data`.

| Parameter | Default | Meaning |
|---|---|---|
| `response_threshold_abs_log2fc` | 0.5 | Log2 fold-change threshold for calling a response |
| `recovery_tolerance_abs_log2fc` | 0.5 | Tolerance band for calling "returned near baseline" |
| `baseline_silent_spike_max` | 4 | Maximum baseline spike count treated as baseline-silent |
| `minimum_total_phase_spikes` | 15 | Minimum total spikes required; below this, labeled `insufficient_data` |

## 18.3 Sensitivity Tables Are Part of the Standard Output

Response classifications are sensitive to the chosen fold-change threshold and rate floor. By default, the pipeline therefore recomputes classifications across a grid of three rate floors (1e-4, 1e-3, 1e-2 Hz) and three thresholds (0.32, 0.5, 1.0), emitting a sensitivity summary table. Conclusions should always be qualified as "under the declared thresholds" and accompanied by this table.

## 18.4 A Known Asymmetry

Directional calls during treatment require credible-interval support, whereas "returned near baseline" currently checks only whether the point estimate falls within the tolerance band—it is not a formal equivalence test. For low-count units, "recovered" is therefore a weaker evidentiary claim than "inhibited." Keep this asymmetry in mind during interpretation.

---

# 19 Fixed-Label Downstream Analysis

## 19.1 Labels Are Read-Only Here—Never Refit

`sua-cluster-downstream` consumes frozen W/A/P/E labels to address four tiers of questions: whether composition changes, whether physiology shifts within a given phenotype, whether cross-view organization reorganizes, and whether diversity changes. It **never** refits any labels, and outputs explicitly record `labels_refit_for_cross_view_analysis=False`.

If downstream refitting were allowed, a finding that "class A2 makes up a larger fraction in the disease group" could simply mean that refitting on disease-group data shifted the definition of A2 itself.

## 19.2 Views Must Be Explicitly Declared

Both the primary view and the network-stratification view must be specified explicitly; `auto` is rejected outright. As explained in Chapter 1, automatic selection silently changes the estimand in ways invisible in the final output files.

## 19.3 Compositional Analysis Uses Aitchison Geometry

Class proportions are compositional data constrained to sum to one, where Euclidean distance on the simplex is invalid. The pipeline applies a centered log-ratio (CLR) transformation followed by PERMANOVA, permuting at the **inference-unit** level (automatically escalating to `subject` whenever an animal contributes multiple slices) rather than at the recording level.

Zero proportions require a pseudocount, currently fixed at 1e-6. Because this is an arbitrary constant, sparse compositions containing many zeros are sensitive to its choice—a caveat worth keeping in mind during interpretation.

## 19.4 Withheld Units Must Remain in the Denominator

Units labeled `waveform_ambiguous`, `activity_invalid`, and similar are explicitly retained in compositional tables as `unassigned_withheld`. Dropping them from the denominator could make "higher W1 proportion in the disease group" reflect nothing more than more units in the disease group being marked uncertain, rather than a genuine enrichment of W1.

## 19.5 Paired Trajectories Use Whole-Trajectory Sign Flips

Within a single slice's pre- versus post-drug trajectory, consecutive time bins are strongly autocorrelated, so permuting bins independently would severely inflate statistical power. The pipeline's paired trajectory test instead applies a single whole-trajectory sign flip to **each pair**, preserving the proper unit of exchangeability for autocorrelated curves.

Incompletely paired samples are held fixed during permutation—a statistically proper restricted permutation, though one that shrinks the effective permutation space; when many unpaired observations are present, pay close attention to the reported number of complete pairs.
