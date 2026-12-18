<div class="cover">
  <div class="cover-kicker">AXONFLOW · MAXONE HD-MEA LEARNING MANUAL</div>
  <h1>AxonFlow (maxone-mea-analysis)<br>From Raw HD-MEA Recordings to Defensible Pharmacological Conclusions</h1>
  <div class="subtitle">An English Learning Manual Organized by Data Flow, Scientific Reasoning, and Decision Points</div>
  <div class="rule"></div>
  <div class="meta">Applicable Version: AxonFlow v2.0.9 (PyPI: `axonflow-mea` · Canonical MEA Bundle + 23-stage registry + Human CLI `mea`)<br>
Core Entry Points: `mea` (`init / precheck / upstream / resume / analyze / report`) and `maxone_mea.bundled_workflows.run_mea_pipeline`<br>
Artifact Layout: `derivatives/recordings/&lt;recording_id&gt;/...`, `derivatives/group/&lt;sorter&gt;/...`, `derivatives/bundle_lock.json`, and `derivatives/recipes/`<br>
Coverage: Excel protocol contracts, closed-loop QC and long-duration drift auditing, artifact and stimulation blanking, vendor MUA, Kilosort4 SUA, manual waveform review, Canonical Bundle, standard pharmacology paradigms, and reversible-phenotype drug screening<br>
Date: 2026-12-09</div>
</div>

# How to Use This Manual

This is not a "copy-and-paste" command guide. The pipeline's bundled `SKILL.md` and `references/` already answer "what to run" and "what to check"; this manual answers three different questions:

1. **What is each step of the pipeline actually measuring?**
2. **Why is it processed this way rather than via seemingly easier alternatives?**
3. **When facing real data, which choices must be made by the experimenter, and which can be delegated to the automated workflow?**

Throughout this manual, the actual code defaults in the repository serve as the source of truth. Wherever the code diverges from older documentation, the code takes precedence, and the discrepancy is explicitly noted in the corresponding chapter.

> **The Most Important Reading Principle**
> Do not treat the pipeline as an "H5 in, significance out" machine. It is a chain of evidence: the input contract defines the experimental unit, QC determines which data remain observable, sorting and feature extraction define the objects being measured, phenotype views govern how units are grouped, and only at the final step is statistical testing permitted to see the experimental group labels. If any link in this chain is skipped, every subsequent number will still be generated as usual—it will simply no longer represent what you think it does.

## A Special Context Behind This Manual

This manual was drafted following a comprehensive audit of the pipeline. Across roughly 26,000 lines of code, that audit confirmed two critical defects and twenty-two major defects, all of which were subsequently fixed, accompanied by an engine-level refactoring of the clustering subsystem. Consequently, this manual does not merely describe "what the pipeline does"; it also explains "what happens if it is not done this way"—behind the vast majority of cautions lies a failure scenario that was actually reproduced in practice, rather than textbook generalities. Wherever that is the case, the text states so explicitly.

## Suggested Reading Paths

| Your Situation | Recommended Chapters |
|---|---|
| Using this pipeline for the first time | Chapters 1–4, 6, 7, 10, 14, 23, 26 |
| Focusing primarily on SUA and phenotypes | Chapters 9–19 |
| Focusing primarily on networks or LFP | Chapters 20–22 (start with the eligibility gate in Chapter 21) |
| Preparing a manuscript or submission | Chapters 23–25, 28 |
| Unexpected results / troubleshooting | Chapter 27 and Appendix D |
| Modifying code or adding analyses | Chapters 3, 15 and Appendix A |

## Table of Contents

**Part I: Understanding the Full Chain of Evidence**

1. Pipeline Objectives and Boundaries
2. From a Single Recording to Animal-Level Conclusions
3. Stage Registry, Dependencies, and Re-Entry
4. Seven Scientific Principles Across the Entire Workflow

**Part II: Input Contracts and Protocol Semantics**

5. MaxOne H5: Routing, Sampling, and Hardware High-Pass Filtering
6. Protocol Tables, Half-Open Intervals, and Experimental Units

**Part III: QC and Artifacts: Deciding What Remains Observable First**

7. Channel QC: Deciding What Remains Observable First
8. Full-Recording Artifact Scanning and Hard Masking

**Part IV: MUA and SUA**

9. Vendor MUA: Electrode-Level Activity
10. AP Preparation and Kilosort4: Single-Pass Full-Recording Sorting
11. Waveform Postprocessing, Quality Tiers, and Duplicate Units
12. Manual Waveform Review: Fail-Open Semantics and Page Fingerprints
13. Condition Firing Rates, ISIs, and Masked Denominators

**Part V: Phenotypes: Four Independent Views**

14. Why Four Independent Views: W/A/P/E
15. Shared Clustering Engine: Gating Chain and the k=1 Null Model
16. W View: Waveform Morphology and Group-Level PCA Basis
17. A View: Baseline Activity Dynamics
18. P View: Pharmacodynamic Response Patterns
19. Downstream Analysis with Fixed Labels

**Part VI: Networks, LFP, and Spatial Organization**

20. STTC, Network Bursts, and Fixed Node Universes
21. The LFP Eligibility Gate: Why 300 Hz Recordings Cannot Support LFP
22. Spatial Waveform Maps and the Boundaries of Array Geometry

**Part VII: From Phenotypes to Between-Group Conclusions**

23. Why the Statistical Unit Must Be the Animal
24. Reversible Phenotype Signatures and the Disease Axis
25. Multiple Comparisons, Equivalence Testing, and Reporting Boundaries

**Part VIII: Execution and Auditing in Practice**

26. Decision Order for a Standard Run
27. Outputs, Provenance, Failures, and Troubleshooting
28. Result Interpretation Templates and Pre-Submission Checklist

**Appendices**

A. Stage Registry and CLI Command Quick Reference
B. Key Default Values
C. Core Terminology and Formulas
D. Decision Quick-Reference Table
