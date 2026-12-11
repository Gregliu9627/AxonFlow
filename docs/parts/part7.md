# 23 Why the Statistical Unit Must Be the Animal

The preceding chapters repeatedly subdivided a single recording into finer parts: channels, units, event windows, waveform classes, and network endpoints. In this chapter, the direction reverses—all of these elements must be collapsed back down into a small set of numbers before they are permitted to enter between-group testing. This step measures not "how clean the signal is," but rather "how many mutually independent biological individuals this study actually observed." Most of what `group.py` does here is deliberately discard information—compressing thousands of units on a slice into a single mean, and collapsing three slices from one animal into a single row—because failing to discard it narrows confidence intervals out of thin air, and every bit of that narrowing is spurious.

> Under no circumstances are the number of electrodes, units, or time windows equal to *n*. The only *n* eligible to be reported in the Methods is the count of distinct `inference_unit_id` values in the `inference_unit_level` table; the hierarchical level to which it belongs is self-attested by the `inference_unit_type` column in the same table, without requiring readers to take the authors' word for it.

## 23.1 Three Sources of Pseudoreplication

The temptation of MEA data lies in sheer volume: a single recording from a MaxOne chip can yield thousands of channels, hundreds of units, and dozens of time windows. Treating these as the sample size allows any subtle between-group difference to produce an arbitrarily small *p*-value. Pseudoreplication arises from three sources that appear quite different on the surface, yet share the exact same underlying flaw: observations treated as independent actually share an unobserved random effect.

| Source | Typical phrasing | What is shared | Consequence |
|---|---|---|---|
| Electrodes / units | "SNI group n = 1842 units, Welch's t-test p < 1e-20" | Perfusion, temperature, slicing injury, tissue adhesion quality, and sorting parameters of the same slice | Between-group differences are confounded by slice effects; p-values can become arbitrarily small |
| Time windows | "Twelve 5-min windows per slice, n = 12 × 8 = 96" | All experimental conditions of the same recording; strong autocorrelation across windows | Effective sample size approaches the number of recordings rather than the number of windows |
| Multiple slices from the same animal | "n = 24 slices (8 animals)" | Animal genotype, injury severity, surgical-day status, and tissue harvest timing | Between-animal variance is mistaken for between-slice variance |

`contracts.py` places the first line of defense in the data contract rather than in the analysis code. `RECORDING_REQUIRED` enforces that `recordings.csv` must include `experimental_unit_id`, raising an immediate error for missing values; mapping the same `experimental_unit_id` to multiple `subject_id` values, or the same `subject_id` to multiple `group` labels, likewise raises an error. Whenever an animal contributes multiple experimental units, validation issues a warning and explicitly records `n_subjects_with_multiple_experimental_units` in the report, while unconditionally attaching `replicate_warning: "Inferential replication uses experimental_unit_id, never electrodes or sorted units."` to the report fields. Because these checks execute before any statistical analysis, a metadata table that treats each electrode as a "sample" row cannot even reach the aggregation stage.

Only one decision rests with the experimenter, yet it governs everything that follows: what `experimental_unit_id` and `subject_id` each represent. If two slices are prepared from the same animal and each slice is recorded three times, then `subject_id` is the animal, `experimental_unit_id` is the slice, and `recording_id` is the recording. For primary cultures or organoids, an "animal" level may not exist at all; in such designs, setting `subject_id` to the culture batch is usually more honest than setting it to the well, because the batch is the level that shares culture medium, passage number, and handling day.

## 23.2 Aggregate First, Test Second

`summarize_experiment()` is structured as a three-tier ladder in which every tier computes unweighted means and hypothesis testing occurs only at the final tier.

| Level | Output table | Aggregation method | Purpose |
|---|---|---|---|
| Recording × event | `recording_level` | Computes `mean_unit_rate_hz`, `median_unit_rate_hz`, `active_unit_fraction`, and `n_units` across all units in the window, merged with network and MUA endpoints | QC, plotting, tracing anomalous recordings |
| Experimental unit | `experimental_unit_level` | Averages across recordings belonging to the same `experimental_unit_id` | Slice-level description |
| Inference unit | `inference_unit_level` | If promoted to subject, averages across experimental units belonging to the same `subject_id` | The only level that enters inferential testing |

Only `inference_unit_level` is melted into long format, from which `group_descriptive` reports `n_inference_units`, mean, standard deviation, median, and quartiles. Paired contrasts are evaluated within each `group` across two `analysis_label` values using a Wilcoxon signed-rank test, keyed on `inference_unit_id`.

Two details are essential to understand. First, `active_unit_fraction` is defined as `mean(n_spikes > 0)`, which is meaningful only when the unit × event grid is complete—this point is expanded in Section 24.2 because it was a central focus of the current round of fixes. Second, every tier uses unweighted means: a slice with 300 units and a slice with only 30 units carry identical weight at the experimental-unit level. This is intentional, because unit count is itself driven by sorting yield, and weighting by it would let high-yield slices dominate the conclusions; the trade-off is that unequal measurement precision across inference units is invisible to the model. If an animal contributes only a single marginally passing slice, the right remedy is to exclude it at the QC stage rather than hoping statistical weighting will handle it for you.

The power boundary of paired testing is written explicitly into the output. Because the Wilcoxon test discards zero-difference pairs, its resolution is governed by the number of non-zero pairs *k*, giving a lower bound on the two-sided *p*-value of `2 / 2^k`: for *k* = 4 the minimum achievable *p* is 0.125, for *k* = 5 it is 0.0625, and only at *k* = 6 does it first drop below 0.05 to 0.03125. That is the exact origin of `minimum_n_for_test: 6`. Every contrast row carries `n_nonzero_differences`, `min_achievable_two_sided_p`, and `underpowered_by_design` (true whenever the lower bound exceeds 0.05), alongside `inferential_test_run` indicating whether the test was actually executed for that row. Rows where no test was executed have `wilcoxon_p` set to NaN and are excluded from the Benjamini–Hochberg (BH) family.

Contrasts themselves are defined in a pre-written `analysis_plan.yaml`, where `reference` and `comparison` must be values actually present in `label_column`. Misspelled labels do not vanish silently: `contrast_diagnostics` reports `label_not_in_data` together with the list of labels actually observed; if the labels exist but no inference unit has measurements for both labels, the status is `no_paired_experimental_units`. These two statuses are semantically distinct—the former indicates a typographical or vocabulary error, whereas the latter reflects a study-design defect (for example, the drug-treated and baseline measurements came from different sets of slices)—so they are deliberately not collapsed into a single generic "no result."

```bash
axonflow group-summary \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --features DERIVATIVES/recordings/REC1/spikes/kilosort4/features/unit_condition_features.parquet \
  --features DERIVATIVES/recordings/REC2/spikes/kilosort4/features/unit_condition_features.parquet \
  --analysis-plan PROJECT/analysis_plan.yaml \
  --output-dir DERIVATIVES/group
```

`group-summary` is not part of the stage list in `run_pipeline.py` and can only be invoked directly in this manner, repeating `--features` once per recording.

## 23.3 Conditions for Automatic Promotion to Subject

The decision rule for `inference_unit: auto` carries the information content of a single line of code, yet has far-reaching consequences: if **any single** animal in `recordings.csv` contributes more than one `experimental_unit_id`, the inference level for the entire dataset is promoted to `subject_id`; otherwise, it remains at `experimental_unit_id`.

| Setting | Behavior | Appropriate scenario |
|---|---|---|
| `auto` (default) | Promotes the entire dataset to subject if any animal contributes multiple slices; otherwise uses experimental unit | The vast majority of ex vivo tissue-harvest designs |
| `subject_id` | Unconditionally aggregates by animal | Nested designs where the current batch happens to contain only one slice per animal |
| `experimental_unit_id` | Unconditionally aggregates by experimental unit | Designs where each "unit" is itself an independent individual (independent donors, independent culture batches) |

Three implications must be understood clearly. First, this is a global switch rather than a per-animal switch: as soon as one animal contributes two slices, all single-slice animals also take the subject branch (for them, that aggregation is an identity transformation that leaves values unchanged and merely unifies the level label). Second, promotion operates on means of means—first averaging within each slice and then averaging across slices—so an animal with three slices does not receive extra weight in the group mean merely for having more slices. Third, and most dangerously: if `recordings.csv` lacks a `subject_id` column altogether, `validate_analysis_contracts()` copies `experimental_unit_id` into it and logs a warning—at which point every animal appears to have "only one experimental unit," `auto` never promotes, and 24 slices from 8 animals are treated as 24 independent samples. Because this warning is recorded inside `contract_issues` rather than printed prominently at the top of the terminal, it is the single easiest diagnostic to miss and the one with the gravest consequences in the entire pipeline.

What the experimenter must determine is what constitutes "the same animal." Two slices from the left and right hemispheres of the same animal are two experimental units belonging to one subject; tissue harvested from the same animal at two time points should likewise usually count as one subject. Assigning two distinct `subject_id` strings to left and right hemispheres doubles the apparent *n*, and contract validation will not raise an error—it has no way of knowing that two different strings refer to the same animal.

## 23.4 When Unit-Level *p*-Values Are Meaningful

Forbidding units from being treated as animals does not render unit-level statistics useless. The criterion is what sampling unit the scientific question actually concerns.

Three uses are legitimate. The first is treating the distribution across units as a feature rather than as a sample: `_distribution_summary()` computes `mean`, `median`, `sd`, `q10`, and `q90` of configured columns for each recording × event, plus `gini` for firing rate. `sua_firing_rate_hz_sd` quantifies "how heterogeneous unit firing rates are within this slice" as a scalar property of that inference unit, allowing heterogeneity to enter the model in full without masquerading as *n*. The second is strictly technical questions—such as "what fraction of sorted units passed curation"—where the natural denominator is the unit and the claim pertains solely to spike sorting. The third is descriptive statements explicitly scoped to a single slice—for example, whether the unit firing-rate distribution within a given slice is bimodal—where the conclusion holds only for that slice and is not extrapolated to the group.

Only one use is invalid, yet it is the most prevalent in the literature: running a between-group *t*-test or Mann–Whitney test across thousands of units and reporting *p* < 1e-20. Mathematically, that *p*-value is not wrong—it tests whether those two pools of units were drawn from the same distribution. What is wrong is citing it as evidence that "SNI and Sham animals differ," because neither animal-level nor slice-level random effects entered the model. In an experiment with eight animals, no matter how many units are sorted, the upper bound on information about group differences is still set by eight.

The pipeline is internally consistent on this point: when `cluster_downstream` performs compositional comparisons of waveform or activity classes, it likewise constructs `inference_unit_id` first and executes Aitchison PERMANOVA permutations at the inference-unit level (default 2,000 permutations), never at the unit level. Nowhere in the entire pipeline is any between-group *p*-value computed at the unit level.

---

# 24 Reversible Phenotype Signatures and the Disease Axis

## 24.1 The Scientific Questions Answered by This Stage

`phenotype-signatures` is an optional stage because it requires a researcher-authored, researcher-reviewed `signature_plan.yaml`—the names of the healthy group, disease group, baseline label, and intervention labels are study-specific and cannot have sensible defaults. It decomposes the vague question "can the drug rescue the phenotype?" into three independently falsifiable questions:

1. Which electrophysiological endpoints distinguish healthy from diseased tissue at **baseline**?
2. Which endpoints shift **in the opposite direction toward healthy levels** under a reference intervention (typically ketamine), and do so more strongly in the disease group than in the healthy group?
3. Under a candidate compound, does a multivariate disease axis trained **solely on baseline data** move toward the healthy direction without straying substantially off that axis?

> Authority to define the disease axis belongs exclusively to baseline data. Any attempt to "increase *n*" by folding ketamine or candidate-drug rows into the training set turns the rescue score into circular self-validation: the model learns the direction of drug action and then uses that same direction to prove the drug works.

Questions 1 and 2 are answered at the single-feature level by `screen_reversible_features()`, whereas Question 3 is answered at the multivariate level by `fit_disease_signature()`. Keeping these three questions separate is vital: an intervention-induced change does not by itself constitute a disease feature. A compound that depresses firing rates equally in healthy and diseased slices can satisfy the "opposite direction" criterion of Question 2 while having nothing to do with disease biology.

## 24.2 The Feature Matrix: From Recordings to Inference Units

`build_phenotype_matrix()` first joins all feature sources horizontally into a fixed-width table with one row per recording × event, and then aggregates up to the inference unit using the exact same three-tier ladder introduced in Chapter 23. The eligible blocks and prefixes are fixed:

| Source | Prefix | Contents |
|---|---|---|
| SUA unit features | `sua_` | `mean`/`median`/`sd`/`q10`/`q90` of configured columns, firing-rate `gini`, `sua_n_units`, `sua_active_unit_fraction` |
| Shared waveform classes | `sua_class_` | Class proportions, within-class median firing rates, within-class active fractions, `sua_class_assignment_coverage` |
| Baseline activity classes | `sua_baseline_activity_class_` | Same as above, with `phase_scope = declared_baseline_only` |
| Pharmacodynamic response patterns | `sua_pharmacodynamic_pattern_` | Same as above, but with `phase_scope = post_treatment_response` |
| Network endpoints | `network_` | Medians of recording-level numeric columns |
| Vendor MUA | `mua_` | Channel firing-rate distribution, `mua_active_channel_fraction` |
| Eligible LFP | `lfp_` | Absolute and relative band-power distributions |
| Custom endpoint tables | `endpoint_<filename>_` | Evoked responses, propagation velocities, and other custom endpoints |

`phenotype_feature_catalog` annotates every column with `role` and `recommended_for_model`. Count columns (`sua_n_units`) are labeled `yield_qc`, duration columns `duration_qc`, assignment coverage `assignment_coverage_qc`, and endpoint columns containing `n_`, `duration`, `threshold`, or `estimable` are labeled `technical_qc`; none of these enter the model by default. Active-fraction features are labeled `biological_endpoint_with_yield_sensitivity`—they are biological endpoints, but they also drift with sorting yield, so the tag serves as a caution rather than an exclusion.

**Grid completeness** is a key fix in this release. `require_complete_event_grid()` is now shared by `group.py` and both signature aggregators (`_aggregate_unit_features` and `_aggregate_mua`): for every recording, the row count must equal "number of entities × number of events" exactly, or else an error is raised explicitly stating that `"zero-firing rows must be explicit"`. This guards against a common habit of filtering out silent units or channels during export. Doing so turns `sua_firing_rate_hz_mean` into a conditional mean over active units only and forces `sua_active_unit_fraction` identically to 1. Worse still, the bias differs systematically between groups: a hypoactive disease group loses more zero rows, inflating its conditional mean and potentially inverting a genuine decrease into an apparent increase. Exports produced by this pipeline are compliant by construction—`unit_condition_features()` writes a row for every unit × event, and vendor MUA enforces explicit zero-filling via `MultiIndex.from_product`—so this gate primarily intercepts external tables, manually filtered tables, and third-party outputs that "export active units only." When events are `None`, the check degrades to self-consistency against the number of `event_id` values present in the table, which still rejects ragged grids.

The **residual LFP guard** is a second explicit rejection gate. `_aggregate_lfp()` inspects the `output_class` column and raises an error if any value differs from `standard_lfp`. Low-frequency components in recordings acquired with a 300 Hz hardware high-pass filter were already attenuated and phase-shifted during acquisition and cannot be recovered by digital filtering; such outputs may exist only as clearly labeled residual audits, because mixing them into phenotypic features would endow columns named delta or theta with physical meanings they do not possess. Note that the LFP block does not enforce grid completeness, only duplicate-row checks—missing LFP channels typically arise from QC masking rather than "exporting active channels only."

Finally, `phenotype_diagnostics` reports per-feature missingness and status (`all_missing` / `high_missingness` / `ok`, with threshold `feature_missing_fraction_max: 0.20`), together with a `scope = replication` row recording the resolved inference level.

## 24.3 Disease-Associated and Disease-Specific Reversal

`screen_reversible_features()` outputs one row per (feature × intervention) pair. The exact definitions of the core quantities must be read verbatim:

```text
disease_effect                 = mean(disease baseline [paired subset]) - mean(healthy baseline)
drug_effect_in_disease         = mean(post-drug - pre-drug)              # paired within disease group
drug_effect_in_healthy         = mean(post-drug - pre-drug)              # paired within healthy group
interaction_effect             = mean(disease group change) - mean(healthy group change)
reversal_fraction              = 1 - |mean(disease post-drug) - mean(healthy baseline)| / |disease_effect|
healthy_effect_fraction        = |drug_effect_in_healthy| / (|drug_effect_in_disease| + eps)
```

`selected_reversible_feature` is the logical conjunction of six gates, every one of which must pass:

| Gate | Criterion | Default threshold |
|---|---|---|
| Sample size | Number of inference units in healthy baseline, disease baseline, and paired disease subsets | `minimum_inference_units_per_group: 4` |
| Disease association | `disease_effect_welch_p_bh` | `≤ fdr_alpha = 0.10` |
| Direction | `disease_effect × drug_effect_in_disease < 0` | Negative sign product |
| Magnitude | `reversal_fraction` | `≥ 0.50` |
| Directional stability | `bootstrap_reversal_probability` | `≥ 0.80` |
| Disease specificity | Interaction BH *p* `≤ 0.10` and `healthy_effect_fraction ≤ 0.50` | `require_disease_specificity: true` |

`reversal_fraction` penalizes both under-correction and overshoot simultaneously, because its numerator is the **absolute** distance between the post-drug disease mean and the healthy baseline mean: an exact return to the healthy level scores 1, no movement scores 0, and overshooting past healthy lowers the score further, even into negative territory. `bootstrap_reversal_probability` is the proportion of 500 bootstrap resamples yielding a negative sign product; it measures whether the direction of movement holds up under resampling, which is distinct from magnitude. TOST equivalence (detailed below in Section 25.2) is reported by default without acting as a selection gate.

**Paired-set consistency** is another fix in this release that merits close attention, because the older implementation produced a glaring diagnostic anomaly: point estimates falling outside their own confidence intervals. Previously, the denominator of `reversal_fraction` used the disease effect computed across **all** disease baseline samples, whereas the bootstrap resampled only the **paired** subset. Whenever some diseased animals had baseline recordings without post-drug recordings, the two sets diverged, centering the point estimate and the bootstrap distribution on different values so that the point estimate could fall outside the CI. The denominator now uses the exact same paired subset as the bootstrap, while the all-baseline figure is retained in a new column `disease_effect_all_baseline` for reference; `reversal_fraction_clipped` and `bootstrap_reversal_fraction_ci_low_clipped` / `_high_clipped` are clipped to `[-1, 1]` under the same rule so point estimates and intervals can be plotted side by side directly. When the denominator is near zero, instead of emitting an explosive spurious ratio, the code outputs `reversal_fraction = NaN` and sets `reversal_fraction_denominator_near_zero = True`—when the disease effect itself is near zero, the question "what fraction was reversed?" is undefined.

## 24.4 Fitting the Disease Axis on Baseline Data Only

The first thing `fit_disease_signature()` does is restrict the training set exclusively to rows with `analysis_label == baseline_label` and `group ∈ {healthy_group, disease_group}`, and verify that `inference_unit_id` has no duplicates among those rows. Ketamine rows, washout rows, candidate-drug rows, and drug-treated healthy rows are all excluded from training; they are projected only after the model has been frozen.

The second line of defense sits on the feature side via dual default-deny gating on `role` and `phase_scope`. `_resolve_model_features()` rejects any column with `role == post_treatment_response_descriptor` as well as any column with `phase_scope == post_treatment_response`—the latter additionally catches count and assignment-coverage columns derived from post-treatment labels, which carry post-treatment information even though their `role` is not "descriptor." Any column absent from the catalog is unconditionally rejected because an undeclared provenance cannot be audited for leakage. If a user explicitly names a forbidden column in `model_features`, the command raises an error reporting both `role` and `phase_scope` rather than silently skipping it, because an explicit name implies intent and silent omission would mislead the user into believing the feature had been included.

Why not include ketamine rows in the training set? Doing so forces the model to learn both "disease vs. healthy" and "treated vs. untreated" simultaneously—two directions that are heavily entangled in such datasets. When the resulting model subsequently scores ketamine rows, part of the low predicted disease probability merely reflects recognition of a sample class it saw during training, turning the rescue score into circular self-confirmation. That is why `signature_plan.example.yaml` marks ketamine with `reference_signature: true` rather than as any kind of "training label": the reference intervention defines the single-feature reversible panel and provides a positive-control readout, and never participates in fitting the disease axis.

## 24.5 Nested Cross-Validation, Subject Grouping, and Permutation Testing

The disease axis is an elastic-net logistic regression fitted inside an outer `StratifiedGroupKFold` (default 5 folds, `groups = subject_id`), with an inner `StratifiedGroupKFold` (default 4 folds) inside each outer training fold to select hyperparameters over the `c_values × l1_ratios` grid by AUC. Three leakage pathways are sealed simultaneously:

- **Tuning leakage**: The inner loop sees only the outer training set; the outer test fold does not exist during hyperparameter selection.
- **Preprocessing leakage**: Median imputation and `RobustScaler` are encapsulated inside a per-fold `Pipeline`, so medians and scale factors are estimated strictly from the training fold.
- **Subject leakage**: Grouping is keyed on `subject_id`, so distinct slices from the same animal can never be split across training and test folds.

Fold counts automatically shrink to match the data: `min(configured folds, smallest number of subjects in any class)`. Fewer than 2 outer folds raises an immediate error; fewer than 2 inner folds silently falls back to the grid midpoint (`C = 1.0`, `l1_ratio = 0.1`). Because this fallback is not currently logged to any output column, whenever each group contains only three or four animals, it is safest to assume by default that inner tuning may not have genuinely taken place.

**Replaying nested tuning inside the permutation test** is the third fix in this release and the easiest one to overlook. The older implementation computed the null distribution using fixed hyperparameters selected on the real labels, whereas the observed statistic benefited from fold-wise adaptive tuning; this asymmetry in "tuning degrees of freedom" biased the null distribution downward and made *p*-values anti-conservatively small. Every permutation now re-runs inner hyperparameter tuning within each outer fold on the permuted labels, and both the model artifact and `signature_model_performance` carry `permutation_null_replays_nested_tuning = True` for reviewer verification. Permutation itself operates at the subject level: `_permute_labels_by_subject()` first verifies that each animal carries only a single label (raising an error otherwise) and then shuffles labels across animals, never within an animal—because true labels are constant within each animal, row-level shuffling would manufacture label patterns that the experimental design could never generate.

The permutation *p*-value is `(1 + #{null ≥ obs}) / (1 + N)`. With the default `permutation_repeats: 100`, the minimum achievable *p*-value is `1/101 ≈ 0.0099`; reporting "*p* < 0.01" is all this setting can support, whereas claiming "*p* < 0.001" requires raising the repeat count to at least 1,000. The computational cost is concrete:

| Step | Elastic-net fits (default settings) |
|---|---|
| Observed statistic (5 outer folds × 4 inner folds × 12 hyperparameter sets + 1 final fit per fold) | ~245 |
| Tuning and fitting the final full-data model | ~49 |
| 100-permutation null distribution | ~24,500 |

Confidence intervals for AUC are computed via a subject-level cluster bootstrap (default 1,000 replicates, resampling subjects within classes to preserve class balance), because row-level resampling would treat sister slices from the same animal as independent observations and produce overly narrow intervals. Coefficient stability is determined jointly by `outer_fold_nonzero_fraction ≥ 0.60` and `outer_fold_sign_agreement_with_final ≥ 0.80`, recorded in the `stable_nonzero_feature` column. Note that AUC is computed once after pooling out-of-fold probabilities across folds rather than by averaging per-fold AUCs, which implicitly assumes that probability scales are comparable across fold models.

## 24.6 Rescue Score, Off-Axis Distance, and the Frozen Model

Once the model is frozen, `_score_with_artifact()` projects **all** rows (including every intervention label and drug-treated healthy rows) into the same space and outputs four columns: `disease_axis_logit`, `disease_probability`, `disease_axis_projection` (signed projection relative to the healthy centroid along the coefficient vector), and `off_axis_distance` (root-mean-square residual after removing the on-axis component). The rescue score is:

```text
phenotypic_rescue_score = (disease_baseline_probability_median - S)
                          / (disease_baseline_probability_median
                             - healthy_baseline_probability_median)
```

A value near 0 indicates no movement, whereas a value near 1 indicates movement to the healthy baseline level. Building on this, `compound_screen_scores` simultaneously penalizes off-axis excursion and excessive suppression past the healthy centroid (`axis_overshoot_past_healthy`), working alongside the floor-clamped silencing guard in `screen_reversible_features` (`floor_clamped_silencing_suspect`) to prevent nonspecific network silencing (such as TTX-like shutdown) from being misclassified as genuine reversal.

Three limitations must be stated explicitly in any interpretation of results. First, **baseline anchors come from out-of-fold cross-validation (OOF CV) predictions**: both the healthy and disease baseline probability medians are constructed from OOF predictions (avoiding in-sample resubstitution overfitting that would artificially stretch the anchors), yet this scale remains an exploratory coordinate system relative to the discovery cohort and cannot be interpreted as "percent clinical efficacy restored." Second, `score_external_signature()` **does not recompute the anchors** when applying a frozen model, so an external cohort is scored on the discovery cohort's scale; external validation should therefore also compute and compare the external cohort's own healthy and disease baseline probability medians. Third, the off-axis penalty in `signatures.py` is a geometric proxy rather than a full toxicological assessment (explicit activity-floor silencing and hyper-synchrony penalties can be enabled jointly in `SubjectInferenceEngine.score_drug_rescue_trajectories()` and in the `AxonFlow-Agent` drug-screening template). Accordingly, every output row hard-codes `toxicity_or_viability_assessed = False` and `screening_status = "efficacy_profile_only_requires_orthogonal_safety_assay"`, while the model artifact records `external_validation_required = True`. These are not polite disclaimers; they are machine-readable declarations of the pipeline's evidentiary boundaries.

---

# 25 Multiple Comparisons, Equivalence Testing, and Reporting Boundaries

## 25.1 How FDR Families Are Defined

Saying "BH correction was performed" conveys no information by itself; what matters is **how many tests belong to the family**. This pipeline contains more than one BH family, each with a different denominator, and confusing them causes readers to overestimate or underestimate the stringency of correction.

| Output column | Scope of the family | What grows the denominator *m* |
|---|---|---|
| `paired_contrasts.wilcoxon_p_bh` | All **actually executed** contrast rows in a run (contrasts × groups × metrics) | Adding contrasts, groups, or metrics |
| `feature_reversal_statistics.disease_effect_welch_p_bh` | Unique feature set deduplicated by `feature` | Grows only with the number of features |
| `drug_effect_in_disease_wilcoxon_p_bh` | All features within a single `intervention_label` | Each intervention forms its own family |
| `model_by_intervention_interaction_welch_p_bh` | All features within a single `intervention_label` | Each intervention forms its own family |

Several practical consequences follow immediately. Because the disease-effect family is deduplicated by feature, `disease_effect_welch_p_bh` for a given feature is identical across rows for different interventions—it is the same underlying test and should not be penalized repeatedly for the number of interventions tested. Drug effects and interactions each form a separate family per intervention, so adding another candidate compound does not make the ketamine family harder to pass, though it creates a new family of its own. Adding more features, however, inflates every family simultaneously. Thus "computing every endpoint imaginable" is never free: a 200-column phenotype matrix sets *m* = 200 in every family.

Two technical details are worth remembering. `_bh_adjust()` drops NaN entries before ranking, so unexecuted tests (`inferential_test_run = False`, *p* = NaN) do not enter the family and do not artificially dilute the FDR; this is sound because they never had an opportunity to generate a false positive. In addition, the `multiplicity_method` column in `paired_contrasts` records the family definition directly inside the table (`"Benjamini-Hochberg across executed contrasts"`), sparing reviewers from having to inspect the source code.

The default `fdr_alpha: 0.10` rather than 0.05 is a conventional choice for the discovery phase—where the goal is to prioritize candidates for confirmation rather than issue final verdicts—but it must be stated explicitly in the text alongside the declaration that internal cross-validation is not external validation.

## 25.2 Equivalence Testing Answers a Different Question

Observing `disease_effect_welch_p > 0.05` does not justify concluding that "the disease and healthy groups are the same"; doing so mistakes absence of evidence for evidence of absence. Claiming similarity requires an equivalence test. The pipeline implements two one-sided tests (TOST):

```text
margin = equivalence_margin_sd × pooled_sd(disease baseline, healthy baseline)  # default 0.50 × SD
comparison = disease post-drug values vs. healthy baseline values               # independent two-sample, unpaired
tost_p = max(lower one-sided p, upper one-sided p), using Welch–Satterthwaite degrees of freedom
equivalent_to_healthy_within_margin = (tost_p < 0.05)
```

This asks whether the post-drug diseased slices fall within an interval centered on the healthy baseline with half-width 0.5 pooled standard deviations. That is distinct from `reversal_fraction ≥ 0.5`: the latter measures how far the endpoint moved, whereas TOST measures whether the final state is close enough. A feature starting from an extreme deviation and moving 80% of the way back may still fail equivalence; conversely, a feature with a tiny initial deviation may appear equivalent even without moving at all.

Four caveats must be kept in mind. Because `margin` is scaled by the pooled standard deviation, noisier features automatically receive wider equivalence bounds and pass equivalence more easily—an inherent cost of relative margins; whenever an endpoint has an established biological minimally important difference, that value should replace 0.5 SD directly. The TOST decision threshold is hard-coded at 0.05: it neither tracks `fdr_alpha` nor **undergoes multiple-comparison correction**. By default `require_equivalence: false`, so equivalence is reported without gating `selected_reversible_feature`; setting it to `true` tightens selection sharply and almost invariably produces an empty set at small sample sizes. Finally, when both groups have zero variance, the code falls back to checking directly whether the absolute difference is smaller than the margin, which yields formal "equivalence" on constant features—though such features are normally already excluded by the disease-effect gate.

## 25.3 Honest Degradation at Small Sample Sizes

Three to six animals per group is the realistic operating regime of this pipeline—and also the regime most prone to misinterpretation. The table below summarizes the hard boundaries:

| Step | Hard requirement | Outcome at *n* = 4 per group |
|---|---|---|
| Single-feature screening | `minimum_inference_units_per_group: 4` | Barely satisfies `minimum_n_met` |
| Disease-axis training | `minimum_training_units_per_group: 6` | Raises an error; model is not fitted |
| Outer CV | At least 2 subject groups per class | Fold count shrinks to 4 |
| Paired Wilcoxon | Two-sided *p* lower bound `2 / 2^k` | At *k* = 4, minimum *p* = 0.125 |
| Interaction Welch + BH ≤ 0.10 | Two-sample *t*-test of 4 vs. 4 | Virtually impossible to pass within a family of dozens of features |

A typical outcome is therefore a `feature_reversal_statistics` table containing hundreds of rows in which every `selected_reversible_feature` is False, or a run that writes the screening table and then terminates during disease-axis fitting with `signature_model_status.json` (`status: not_fitted`, with reason attached). **This is honest degradation, not evidence that "no reversible phenotype exists."** The proper reading is that at the current sample size, the pre-declared thresholds cannot separate any feature from noise. The proper reporting practice is to present effect sizes, directions, point estimates and bootstrap intervals of `reversal_fraction`, and the `underpowered_by_design` flag, while explicitly noting that pre-specified gates were not met; the improper practice is adjusting `fdr_alpha` post hoc to 0.2 and lowering `minimum_bootstrap_reversal_probability` to 0.6 until something gets selected.

One failure mode warrants an explicit warning because it forces the screening output to be **guaranteed** empty in a way that mimics a biological null result: omitting a healthy + intervention arm. In that case `paired_healthy` is empty, `drug_effect_in_healthy` is NaN, `healthy_effect_fraction_of_disease_effect` is NaN, and both the interaction effect and interaction *p*-value are NaN; because every comparison against NaN evaluates to False, `disease_specific_intervention_effect` is identically False, and since `require_disease_specificity` defaults to true, `selected_reversible_feature` can never become True. That is precisely why a complete disease-specificity design must include a `Sham + positive-control drug` arm: without it, the concept of "disease specificity" is mathematically undefined in the data. One must either acquire that arm or explicitly set `require_disease_specificity` to false and state in the text that conclusions extend only to "drug-associated" rather than "disease-specific" effects.

Small sample sizes also produce a counterintuitive artifact: inflated AUCs. Complete separation of four versus four occurs regularly even in random data, making `roc_auc = 1.0` accompanied by an uninformatively wide bootstrap interval a routine occurrence. Judgment must rest on the permutation *p*-value and the lower bound of the confidence interval, never on the AUC point estimate alone.

## 25.4 What Can and Cannot Be Claimed

| Result | Permitted claim | Prohibited claim |
|---|---|---|
| `disease_effect_welch_p_bh ≤ 0.10` | The endpoint is associated with disease state at baseline (10% FDR, discovery phase) | The endpoint is caused by the disease, or serves as a diagnostic biomarker |
| `selected_reversible_feature = True` | Meets the pre-specified direction, magnitude, stability, and specificity gates in this cohort | Validated reversible biomarker; guaranteed to replicate in another cohort of animals |
| `roc_auc` and its bootstrap interval | Internal subject-grouped nested cross-validation performance | Diagnostic accuracy; external generalizability |
| `permutation_p ≈ 0.0099` | Reached the minimum achievable *p*-value under 100 permutations | *p* < 0.001; large effect size |
| `phenotypic_rescue_score` | Exploratory reversal scale relative to this cohort's out-of-fold (OOF) baseline anchors | Percentage of therapeutic efficacy restored; clinical potency ratio |
| High rank on `exploratory_rescue_minus_off_axis_score` | Candidate prioritization on the efficacy side | Confirmed hit compound; safe or non-toxic |

Current boundaries that are known and must be listed in any Limitations section:

- **No batch hierarchy above subject.** Although metadata tables may record columns such as `operator` or `chip_id`, `signatures.py` does not yet perform automatic leave-one-batch-out cross-validation across experimental dates, operators, chips, medium lots, or drug-preparation batches. If recording dates are imbalanced between disease and healthy groups, determining how much of the AUC stems from batch effects requires a separate audit.
- **Probability calibration is not assessed.** `signature_model_performance` reports `roc_auc` (with a subject-level cluster bootstrap interval), `accuracy`, `balanced_accuracy`, `brier_score`, and permutation *p*-value; it does not currently include reliability calibration curves or post-hoc recalibration, though an animal-level confusion matrix can be constructed from `signature_cv_predictions`.
- **Permutation resolution is bounded by repeat count.** The default of 100 permutations imposes a floor of *p* ≥ 0.0099.
- **Division of responsibility with `SubjectInferenceEngine.score_drug_rescue_trajectories()`.** `compound_screen_scores` in `signatures.py` focuses on exploratory rescue with off-axis and overshoot penalties; if you also need directional alignment `R_ket` against a reference-drug vector (such as ketamine, using a leave-one-out LOO reference vector) together with log-octave silencing and hyper-synchrony abnormality penalties `P_abnormal`, invoke `maxone_mea.downstream.SubjectInferenceEngine.score_drug_rescue_trajectories()` directly or run the `AxonFlow-Agent` drug-reversal screening template.

The final reporting discipline is both the simplest and the most important: every *n* written into the Results must explicitly state its hierarchical level. The pipeline already encodes this in machine-readable form—`inference_unit_type`, `n_inference_units`, `n_paired_inference_units`, and the `inference_unit_level` table itself—so the manuscript need only report it faithfully. Writing "n = 8 animals (24 slices, 1842 units)" will always pass peer review more smoothly than writing "n = 24," and stays far closer to what the data genuinely support.
