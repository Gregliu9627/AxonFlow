"""Primitive 5 (`SubjectInferenceEngine`): pseudoreplication-proof inference, Vehicle DiD, and Drug Rescue scoring.

Enforces animal/donor (`subject_id`) or independent slice (`experimental_unit_id`)
as the sole unit of statistical replication. Any attempt to pass neuron-level
(`unit_id`) or electrode-level (`channel_id`) rows directly into hypothesis
testing or disease-axis cross-validation raises a loud ``ValueError``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..group import _bh_adjust

bh_adjust = _bh_adjust

_ENTITY_LEVEL_FORBIDDEN_COLUMNS = frozenset(
    {"unit_id", "unit_key", "channel_id", "electrode_id", "spike_index"}
)

_NON_ENDPOINT_NUMERIC_COLS = frozenset(
    {
        "inference_unit_id",
        "inference_unit_type",
        "group",
        "analysis_label",
        "treatment_arm",
        "n_recordings_in_unit",
        "n_entities",
        "n_entities_aggregated",
        "n_observable_entities",
        "start_s",
        "stop_s",
        "center_s",
        "declared_start_s",
        "declared_stop_s",
        "declared_duration_s",
        "in_recording_duration_s",
        "valid_duration_s",
        "excluded_duration_s",
        "n_valid_intervals",
        "n_spikes",
        "n_bursts",
        "n_clean_pulses",
        "n_scheduled_pulses",
        "concentration_nM",
        "valid_fraction",
        "epoch_time_offset_s",
        "epoch_rel_start_s",
        "epoch_rel_stop_s",
        "epoch_bin_index",
        "time_bin_index",
        "vehicle_match_n_obs",
        "firing_rate_hz_mean",
    }
)
_NON_ENDPOINT_SUFFIXES = (
    "_baseline",
    "_expected_rundown",
    "_within_entity_scaled",
)


def _is_default_endpoint_column(df: pd.DataFrame, col: str, extra_exclude: set[str] | None = None) -> bool:
    if col in _NON_ENDPOINT_NUMERIC_COLS or (extra_exclude and col in extra_exclude):
        return False
    if any(col.endswith(sfx) for sfx in _NON_ENDPOINT_SUFFIXES):
        return False
    return bool(pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]))


def _wilcoxon_two_sided_exact_ties(
    deltas: np.ndarray,
    *,
    zero_tol: float | None = None,
) -> float:
    """Exact two-sided signed-rank p-value with zero-tie pre-filtering & small-N tie exactness.

    Pre-filters zero differences so SciPy never abandons the exact distribution on a single
    zero tie, and enumerates all 2^k sign combinations for k <= 16 so rank ties at small N
    remain mathematically exact rather than falling back to an anti-conservative normal approx.
    """
    arr = np.asarray(deltas, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    eff_tol = (
        float(zero_tol)
        if zero_tol is not None
        else 1e-12 * max(float(np.max(np.abs(arr))), 1e-30)
    )
    nz = arr[np.abs(arr) > eff_tol]
    k = len(nz)
    if k == 0:
        return 1.0
    if k <= 16:
        ranks = stats.rankdata(np.abs(nz), method="average")
        w_obs = abs(float(np.sum(np.sign(nz) * ranks)))
        masks = np.arange(1 << k, dtype=np.uint32)[:, None]
        bits = (masks >> np.arange(k, dtype=np.uint32)) & np.uint32(1)
        signs = np.where(bits == 1, 1.0, -1.0)
        w_all = np.abs(signs @ ranks)
        return float(np.mean(w_all >= w_obs - 1e-12))
    return float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)


def _stratified_partially_paired_permutation_p(
    d_veh_p: np.ndarray,
    d_trt_p: np.ndarray,
    d_veh_u: np.ndarray,
    d_trt_u: np.ndarray,
    *,
    n_perm: int = 9999,
    seed: int = 0,
) -> float:
    """Block-stratified rank permutation test for partially-paired two-arm contrasts.

    Independently flips arm signs within each paired biological subject (P) and
    permutes arm labels across the disjoint unpaired biological subjects (U_V, U_T),
    never pooling the same subject into both arms of an independent-samples test.
    """
    n_p = len(d_veh_p)
    n_uv = len(d_veh_u)
    n_ut = len(d_trt_u)
    pooled = np.concatenate([d_veh_p, d_trt_p, d_veh_u, d_trt_u]).astype(float)
    if len(pooled) == 0 or float(np.ptp(pooled)) <= 1e-12 * max(float(np.max(np.abs(pooled))), 1e-30):
        return 1.0
    ranks = stats.rankdata(pooled, method="average")
    r_veh_p = ranks[:n_p]
    r_trt_p = ranks[n_p : 2 * n_p]
    r_u = ranks[2 * n_p :]
    r_p_diff = r_trt_p - r_veh_p
    w_u = (2.0 * n_uv * n_ut) / float(n_uv + n_ut)
    n_u = n_uv + n_ut
    sum_r_u = float(np.sum(r_u))
    scale_u = w_u * (float(n_u) / float(n_ut * n_uv))
    offset_u = w_u * (sum_r_u / float(n_uv))
    t_obs = abs(float(np.sum(r_p_diff)) + float(np.sum(r_u[n_uv:])) * scale_u - offset_u)

    rng = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_p))
    t_p_perm = signs @ r_p_diff
    keys = rng.random((n_perm, n_u))
    trt_idx = np.argpartition(keys, n_ut - 1, axis=1)[:, :n_ut]
    sum_trt_u_perm = np.sum(r_u[trt_idx], axis=1)
    t_u_perm = sum_trt_u_perm * scale_u - offset_u
    t_perm = np.abs(t_p_perm + t_u_perm)
    return float((1 + int(np.count_nonzero(t_perm >= t_obs - 1e-12))) / float(n_perm + 1))


def _hodges_lehmann(values: np.ndarray) -> float:
    """True Hodges-Lehmann location estimator (median of all pairwise Walsh averages)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(arr[0])
    i_idx, j_idx = np.triu_indices(n)
    walsh = 0.5 * (arr[i_idx] + arr[j_idx])
    return float(np.median(walsh))


def assert_inference_unit_table(
    table: pd.DataFrame,
    *,
    unit_column: str = "inference_unit_id",
    label_column: str = "analysis_label",
    stratum_columns: Sequence[str] = ("treatment_arm", "group"),
    extra_stratum_columns: Sequence[str] = (),
) -> None:
    """Refuse tables at neuron/electrode granularity or with unaggregated repeated slices."""
    if table is None or table.empty:
        raise ValueError("Inference table is empty")
    leaked_cols = sorted(_ENTITY_LEVEL_FORBIDDEN_COLUMNS & set(table.columns))
    if leaked_cols:
        raise ValueError(
            f"Pseudoreplication violation: table still contains sub-slice entity column(s) {leaked_cols}. "
            "Electrodes and sorted units are NOT biological replicates; aggregate to subject_id / "
            "experimental_unit_id via SubjectInferenceEngine.aggregate_to_inference_units() first."
        )
    for req in (unit_column, label_column):
        if req not in table.columns:
            raise ValueError(f"Inference table is missing required column {req!r}")
    all_strata = list(dict.fromkeys([*stratum_columns, *extra_stratum_columns]))
    dedup_cols = [unit_column, label_column] + [
        c for c in all_strata if c in table.columns and c not in {unit_column, label_column}
    ]
    dups = table.duplicated(dedup_cols, keep=False)
    if dups.any():
        offending = table.loc[dups, dedup_cols].drop_duplicates().to_dict(orient="records")
        raise ValueError(
            f"Pseudoreplication violation: multiple rows share the same {tuple(dedup_cols)}: "
            f"{offending[:5]}. Roll multiple slices/recordings per animal up to one row per subject first."
        )


def _hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return float("nan")
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    denom_df = nx + ny - 2
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / denom_df) if denom_df > 0 else 0.0
    if pooled <= 0 or not np.isfinite(pooled):
        mx, my = float(np.mean(x)), float(np.mean(y))
        return 0.0 if abs(mx - my) <= 1e-12 * max(abs(mx), abs(my), 1e-30) else float("nan")
    d = (np.mean(x) - np.mean(y)) / pooled
    correction = 1.0 - 3.0 / (4.0 * denom_df - 1.0) if denom_df > 1 else 1.0
    return float(d * correction)


class SubjectInferenceEngine:
    """Hierarchical subject-level statistical and rescue-scoring engine."""

    def __init__(
        self,
        recordings: pd.DataFrame,
        *,
        inference_unit: str = "auto",
        minimum_n_for_test: int = 6,
        random_seed: int = 20260715,
    ) -> None:
        if recordings is None or recordings.empty:
            raise ValueError("recordings metadata table is required")
        rec = recordings.copy()
        for req in ("recording_id", "experimental_unit_id"):
            if req not in rec.columns:
                raise ValueError(f"recordings table missing required column {req!r}")
        if "subject_id" not in rec.columns:
            rec["subject_id"] = rec["experimental_unit_id"]
        if "group" not in rec.columns:
            rec["group"] = "all"
        for col in ("recording_id", "experimental_unit_id", "subject_id", "group"):
            rec[col] = rec[col].astype(str).str.strip()

        if inference_unit == "auto":
            # Upgrade automatically to subject_id whenever any subject contributes >1 slice/recording
            slices_per_subj = rec.groupby("subject_id")["experimental_unit_id"].nunique()
            recs_per_subj = rec.groupby("subject_id")["recording_id"].nunique()
            use_subject = bool((slices_per_subj > 1).any() or (recs_per_subj > 1).any())
            self.unit_source_column = "subject_id" if use_subject else "experimental_unit_id"
            self.inference_unit_type = "subject" if use_subject else "experimental_unit"
        elif inference_unit in {"subject", "subject_id"}:
            self.unit_source_column = "subject_id"
            self.inference_unit_type = "subject"
        elif inference_unit in {"experimental_unit", "experimental_unit_id", "slice"}:
            # Refuse if one subject contributed multiple slices and caller tries to force slice-level N!
            slices_per_subj = rec.groupby("subject_id")["experimental_unit_id"].nunique()
            if (slices_per_subj > 1).any():
                raise ValueError(
                    "Pseudoreplication violation: multiple slices belong to the same subject_id, "
                    "so forcing slice-level inference inflates biological sample size N. Use inference_unit='auto' or 'subject_id'."
                )
            self.unit_source_column = "experimental_unit_id"
            self.inference_unit_type = "experimental_unit"
        else:
            raise ValueError(f"Unsupported inference_unit={inference_unit!r}")

        self.recordings = rec
        self.minimum_n_for_test = int(minimum_n_for_test)
        self.random_seed = int(random_seed)

    def aggregate_to_inference_units(
        self,
        entity_or_recording_table: pd.DataFrame,
        *,
        label_column: str = "phase",
        entity_agg: str = "median",
        reducer: str | None = None,
        passthrough_recording_cols: Sequence[str] = ("treatment_arm",),
    ) -> pd.DataFrame:
        """Two-stage aggregation: (entity -> recording) then (recording -> animal/inference_unit)."""
        if entity_or_recording_table is None or entity_or_recording_table.empty:
            raise ValueError("Input table is empty")
        eff_entity_agg = str(reducer if reducer is not None else entity_agg).strip().lower()
        if eff_entity_agg not in {"median", "mean"}:
            raise ValueError(
                f"Unsupported entity aggregation reducer {eff_entity_agg!r}; expected 'median' or 'mean'."
            )
        entity_agg = eff_entity_agg
        df = entity_or_recording_table.copy()
        if "recording_id" not in df.columns:
            raise ValueError("Input table must carry 'recording_id'")
        if label_column not in df.columns:
            raise ValueError(f"label_column {label_column!r} not in table (columns: {list(df.columns)})")

        df["recording_id"] = df["recording_id"].astype(str)
        df["analysis_label"] = df[label_column].astype(str)

        entity_priority = ("unit_key", "unit_id", "channel_id", "electrode_id", "spike_index")
        entity_cols = [c for c in entity_priority if c in df.columns] + sorted(
            (_ENTITY_LEVEL_FORBIDDEN_COLUMNS & set(df.columns)) - set(entity_priority)
        )
        exclude_meta = (
            {"recording_id", "event_id", "window_id", "condition", "phase", "role", "analysis_label", "subject_id", "experimental_unit_id", "group"}
            | set(entity_cols)
            | set(passthrough_recording_cols)
        )
        numeric_cols = [
            c
            for c in df.columns
            if c not in exclude_meta and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
        bool_cols = [
            c for c in df.columns if c not in exclude_meta and pd.api.types.is_bool_dtype(df[c])
        ]

        # Stage A: Collapse entity rows (units / electrodes) within each (recording_id, analysis_label).
        # If multiple windows share the same (recording_id, analysis_label, entity), collapse windows
        # per entity first so high-activity units cannot outvote sparse units across windows.
        if entity_cols:
            ent_col = entity_cols[0]
            if df.duplicated(["recording_id", "analysis_label", ent_col]).any():
                unit_agg_spec: dict[str, Any] = {c: "mean" for c in numeric_cols + bool_cols}
                unit_level = (
                    df.groupby(["recording_id", "analysis_label", ent_col], observed=True)
                    .agg(unit_agg_spec)
                    .reset_index()
                )
            else:
                unit_level = df
            agg_spec: dict[str, Any] = {c: entity_agg for c in numeric_cols}
            for bc in bool_cols:
                agg_spec[bc] = "mean"
            rec_level = (
                unit_level.groupby(["recording_id", "analysis_label"], observed=True)
                .agg(agg_spec)
                .reset_index()
            )
            if "firing_rate_hz" in unit_level.columns and "firing_rate_hz_mean" not in rec_level.columns:
                fr_mean = (
                    unit_level.groupby(["recording_id", "analysis_label"], observed=True)["firing_rate_hz"]
                    .mean()
                    .rename("firing_rate_hz_mean")
                    .reset_index()
                )
                rec_level = rec_level.merge(fr_mean, on=["recording_id", "analysis_label"], how="left")
            counts = (
                df.groupby(["recording_id", "analysis_label"], observed=True)[ent_col]
                .nunique()
                .rename("n_entities_aggregated")
                .reset_index()
            )
            rec_level = rec_level.merge(counts, on=["recording_id", "analysis_label"], how="left")
            if "firing_rate_hz" in df.columns:
                rate_num = pd.to_numeric(df["firing_rate_hz"], errors="coerce")
                if "valid_duration_s" in df.columns:
                    val_dur_num = pd.to_numeric(df["valid_duration_s"], errors="coerce").fillna(0.0)
                    rate_num = rate_num.where(val_dur_num > 0.0, np.nan)
                # Collapse multiple windows sharing (recording_id, analysis_label, ent_col) before counting observable/active units
                per_unit_rate = (
                    df.assign(_obs_rate=rate_num)
                    .groupby(["recording_id", "analysis_label", ent_col], observed=True)["_obs_rate"]
                    .mean()
                    .reset_index()
                )

                def _obs_active_stats(grp: pd.DataFrame) -> pd.Series:
                    valid_rates = grp["_obs_rate"].dropna()
                    n_obs = int(len(valid_rates))
                    frac = float((valid_rates > 0.0).mean()) if n_obs > 0 else float("nan")
                    return pd.Series(
                        {
                            "n_observable_entities": n_obs,
                            "active_entity_fraction": frac,
                        }
                    )

                act_stats = (
                    per_unit_rate.groupby(["recording_id", "analysis_label"], observed=True)
                    .apply(_obs_active_stats, include_groups=False)
                    .reset_index()
                )
                act_stats["n_observable_entities"] = act_stats["n_observable_entities"].astype(int)
                rec_level = rec_level.merge(act_stats, on=["recording_id", "analysis_label"], how="left")
        else:
            rec_level = df.copy()
            # Collapse multiple windows sharing the same analysis_label within one recording if present
            if rec_level.duplicated(["recording_id", "analysis_label"]).any():
                agg_spec = {c: "mean" for c in numeric_cols + bool_cols}
                rec_level = rec_level.groupby(["recording_id", "analysis_label"], observed=True).agg(agg_spec).reset_index()

        meta_cols = list(
            dict.fromkeys(
                ["recording_id", "experimental_unit_id", "subject_id", "group"]
                + [
                    c
                    for c in passthrough_recording_cols
                    if c in self.recordings.columns
                    and c not in {"recording_id", "experimental_unit_id", "subject_id", "group"}
                ]
            )
        )
        overlap_meta = [c for c in meta_cols if c != "recording_id" and c in rec_level.columns]
        if overlap_meta:
            rec_level = rec_level.drop(columns=overlap_meta)
        rec_meta = self.recordings[meta_cols].drop_duplicates("recording_id")
        merged = rec_level.merge(rec_meta, on="recording_id", how="left", validate="many_to_one")
        if merged[self.unit_source_column].isna().any():
            missing_recs = sorted(merged.loc[merged[self.unit_source_column].isna(), "recording_id"].unique())
            raise ValueError(f"Recordings missing from metadata table: {missing_recs}")

        merged["inference_unit_id"] = merged[self.unit_source_column].astype(str)
        merged["inference_unit_type"] = self.inference_unit_type

        # Stage B: 3-stage rollup when subject_id combines slices with multiple technical recordings
        core_keys = {"inference_unit_id", "inference_unit_type", "group", "analysis_label", "experimental_unit_id"}
        extra_pass = list(
            dict.fromkeys(
                c for c in passthrough_recording_cols if c in merged.columns and c not in core_keys
            )
        )
        group_keys = list(
            dict.fromkeys(["inference_unit_id", "inference_unit_type", "group", "analysis_label", *extra_pass])
        )
        meas_cols = [
            c
            for c in merged.columns
            if c not in set(group_keys) | {"recording_id", "experimental_unit_id", "subject_id", "event_id", "window_id", "condition", "phase", "role"}
            and pd.api.types.is_numeric_dtype(merged[c])
        ]
        if self.unit_source_column == "subject_id" and "experimental_unit_id" in merged.columns:
            slice_keys = list(
                dict.fromkeys(
                    ["inference_unit_id", "inference_unit_type", "experimental_unit_id", "group", "analysis_label", *extra_pass]
                )
            )
            slice_df = merged.groupby(slice_keys, observed=True, dropna=False)[meas_cols].mean().reset_index()
            subject_df = slice_df.groupby(group_keys, observed=True, dropna=False)[meas_cols].mean().reset_index()
        else:
            subject_df = merged.groupby(group_keys, observed=True, dropna=False)[meas_cols].mean().reset_index()
        count_keys = list(dict.fromkeys(["inference_unit_id", "group", "analysis_label", *extra_pass]))
        n_slices = (
            merged.groupby(count_keys, observed=True, dropna=False)["recording_id"]
            .nunique()
            .rename("n_recordings_in_unit")
            .reset_index()
        )
        subject_df = subject_df.merge(n_slices, on=count_keys, how="left")
        # A physical clock interval is not an outcome. Never report a mean
        # onset/offset for repeated windows or unaligned technical replicates.
        bounds = ["start_s", "stop_s"]
        if set(bounds) <= set(subject_df):
            spans = df[["recording_id", "analysis_label", *bounds]].drop_duplicates()
            spans = spans.merge(rec_meta, on="recording_id", validate="many_to_one")
            spans["inference_unit_id"] = spans[self.unit_source_column].astype(str)
            spans["inference_unit_type"] = self.inference_unit_type
            unique = spans[group_keys + bounds].drop_duplicates()
            unique = unique.loc[~unique.duplicated(group_keys, keep=False)]
            subject_df = subject_df.drop(columns=bounds).merge(
                unique, on=group_keys, how="left", validate="one_to_one"
            )
        assert_inference_unit_table(subject_df, extra_stratum_columns=extra_pass)
        return subject_df

    def paired_contrasts(
        self,
        inference_table: pd.DataFrame,
        contrasts: Sequence[tuple[str, str] | dict[str, str]],
        *,
        endpoints: Sequence[str] | None = None,
        group_filter: str | None = None,
        stratify_by: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Within-subject paired Wilcoxon & Hodges-Lehmann contrasts with underpowered N gating."""
        assert_inference_unit_table(inference_table, extra_stratum_columns=stratify_by or ())
        work = inference_table.copy()
        if group_filter is not None:
            work = work.loc[work["group"].astype(str) == str(group_filter)].copy()

        strat_cols = [c for c in (stratify_by or ()) if c in work.columns]
        # Auto-stratify by treatment_arm on split-animal block designs where the
        # same animal contributes sibling slices to different treatment arms, and
        # by group when a split-subject/isogenic donor spans multiple groups.
        if (
            "treatment_arm" not in strat_cols
            and "treatment_arm" in work.columns
            and work["treatment_arm"].nunique(dropna=True) > 1
            and work.duplicated(["inference_unit_id", "analysis_label"]).any()
        ):
            strat_cols = [*strat_cols, "treatment_arm"]
        if (
            "group" not in strat_cols
            and group_filter is None
            and "group" in work.columns
            and work["group"].nunique(dropna=True) > 1
            and work.duplicated(["inference_unit_id", "analysis_label", *strat_cols]).any()
        ):
            strat_cols = ["group", *strat_cols]
        extra_meta = set(strat_cols)
        cols = (
            list(endpoints)
            if endpoints is not None
            else [c for c in work.columns if _is_default_endpoint_column(work, c, extra_meta)]
        )

        if strat_cols:
            strata: list[tuple[dict[str, str], pd.DataFrame]] = []
            for key_vals, sub in work.groupby(strat_cols, sort=True, observed=True):
                if not isinstance(key_vals, tuple):
                    key_vals = (key_vals,)
                strata.append(({c: str(v) for c, v in zip(strat_cols, key_vals, strict=True)}, sub))
        else:
            strata = [({}, work)]

        rows: list[dict[str, Any]] = []
        for strat_meta, sub_work in strata:
            for item in contrasts:
                if isinstance(item, dict):
                    ref_label, comp_label = str(item["reference"]), str(item["comparison"])
                    c_name = str(item.get("name") or f"{comp_label}_vs_{ref_label}")
                else:
                    ref_label, comp_label = str(item[0]), str(item[1])
                    c_name = f"{comp_label}_vs_{ref_label}"

                ref_df = sub_work.loc[sub_work["analysis_label"].astype(str) == ref_label].set_index("inference_unit_id")
                comp_df = sub_work.loc[sub_work["analysis_label"].astype(str) == comp_label].set_index("inference_unit_id")
                shared_ids = sorted(set(ref_df.index) & set(comp_df.index))

                for col in cols:
                    if not shared_ids or col not in sub_work.columns:
                        rows.append(
                            {
                                **strat_meta,
                                "contrast": c_name,
                                "reference": ref_label,
                                "comparison": comp_label,
                                "endpoint": col,
                                "inference_unit_type": self.inference_unit_type,
                                "n_pairs": 0,
                                "n_nonzero_pairs": 0,
                                "reference_median": np.nan,
                                "comparison_median": np.nan,
                                "median_paired_delta": np.nan,
                                "hodges_lehmann_delta": np.nan,
                                "mean_paired_delta": np.nan,
                                "p_value": np.nan,
                                "test_status": "no_shared_subjects",
                            }
                        )
                        continue
                    pair_df = pd.DataFrame(
                        {
                            "ref": pd.to_numeric(ref_df.loc[shared_ids, col], errors="coerce"),
                            "comp": pd.to_numeric(comp_df.loc[shared_ids, col], errors="coerce"),
                        }
                    ).dropna()
                    n_pairs = len(pair_df)
                    ref_arr = pair_df["ref"].to_numpy(float)
                    comp_arr = pair_df["comp"].to_numpy(float)
                    deltas = comp_arr - ref_arr
                    scale_d = max(
                        float(np.max(np.abs(ref_arr))) if n_pairs else 0.0,
                        float(np.max(np.abs(comp_arr))) if n_pairs else 0.0,
                        1e-30,
                    )
                    tol_d = 1e-12 * scale_d
                    n_nonzero = int(np.count_nonzero(np.abs(deltas) > tol_d))
                    eff_min_n = max(4, self.minimum_n_for_test)
                    if n_pairs == 0:
                        p_val = np.nan
                        status = "all_nan"
                    elif n_pairs < eff_min_n:
                        p_val = np.nan
                        status = f"descriptive_underpowered_n<{eff_min_n}"
                    elif n_nonzero == 0:
                        p_val = 1.0
                        status = "tested_wilcoxon_all_zero_ties"
                    elif n_nonzero < eff_min_n:
                        p_val = np.nan
                        status = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
                    else:
                        p_val = _wilcoxon_two_sided_exact_ties(deltas, zero_tol=tol_d)
                        status = "tested_wilcoxon_paired"

                    rows.append(
                        {
                            **strat_meta,
                            "contrast": c_name,
                            "reference": ref_label,
                            "comparison": comp_label,
                            "endpoint": col,
                            "inference_unit_type": self.inference_unit_type,
                            "n_pairs": n_pairs,
                            "n_nonzero_pairs": n_nonzero,
                            "reference_median": float(pair_df["ref"].median()) if n_pairs else np.nan,
                            "comparison_median": float(pair_df["comp"].median()) if n_pairs else np.nan,
                            "median_paired_delta": float(np.median(deltas)) if n_pairs else np.nan,
                            "hodges_lehmann_delta": _hodges_lehmann(deltas) if n_pairs else np.nan,
                            "mean_paired_delta": float(np.mean(deltas)) if n_pairs else np.nan,
                            "p_value": p_val,
                            "test_status": status,
                        }
                    )
        out = pd.DataFrame(rows)
        if not out.empty:
            out["fdr_q_value"] = _bh_adjust(out["p_value"])
        return out

    def _did_prepare_arm_panels(
        self,
        inference_table: pd.DataFrame,
        *,
        pre_label: str,
        post_label: str,
        arm_column: str,
        vehicle_arm: str,
        treatment_arm: str,
    ) -> dict[str, Any]:
        """Extract aligned pre/post panels for Vehicle and Treatment arms and classify pairing geometry."""
        veh_tbl = inference_table.loc[inference_table[arm_column].astype(str) == str(vehicle_arm)].copy()
        trt_tbl = inference_table.loc[inference_table[arm_column].astype(str) == str(treatment_arm)].copy()
        use_group_key = bool(
            "group" in inference_table.columns
            and (
                veh_tbl.duplicated(["inference_unit_id", "analysis_label"]).any()
                or trt_tbl.duplicated(["inference_unit_id", "analysis_label"]).any()
            )
        )
        if use_group_key:
            veh_tbl["_did_key"] = veh_tbl["inference_unit_id"].astype(str) + "::" + veh_tbl["group"].astype(str)
            trt_tbl["_did_key"] = trt_tbl["inference_unit_id"].astype(str) + "::" + trt_tbl["group"].astype(str)
            idx_col = "_did_key"
        else:
            idx_col = "inference_unit_id"
        pre_veh = veh_tbl.loc[veh_tbl["analysis_label"].astype(str) == str(pre_label)].set_index(idx_col)
        post_veh = veh_tbl.loc[veh_tbl["analysis_label"].astype(str) == str(post_label)].set_index(idx_col)
        pre_trt = trt_tbl.loc[trt_tbl["analysis_label"].astype(str) == str(pre_label)].set_index(idx_col)
        post_trt = trt_tbl.loc[trt_tbl["analysis_label"].astype(str) == str(post_label)].set_index(idx_col)

        shared_veh = sorted(set(pre_veh.index) & set(post_veh.index))
        shared_trt = sorted(set(pre_trt.index) & set(post_trt.index))
        if not shared_veh and not shared_trt:
            raise ValueError(f"No subjects have both pre_label={pre_label!r} and post_label={post_label!r}")

        paired_block_ids = sorted(set(shared_veh) & set(shared_trt))
        unpaired_veh_ids = sorted(set(shared_veh) - set(paired_block_ids))
        unpaired_trt_ids = sorted(set(shared_trt) - set(paired_block_ids))
        all_paired = bool(paired_block_ids and not unpaired_veh_ids and not unpaired_trt_ids)
        return {
            "pre_veh": pre_veh,
            "post_veh": post_veh,
            "pre_trt": pre_trt,
            "post_trt": post_trt,
            "shared_veh": shared_veh,
            "shared_trt": shared_trt,
            "paired_block_ids": paired_block_ids,
            "unpaired_veh_ids": unpaired_veh_ids,
            "unpaired_trt_ids": unpaired_trt_ids,
            "all_paired": all_paired,
            "is_partially_paired": bool(paired_block_ids and not all_paired),
        }

    def _did_compute_endpoint_row(
        self,
        col: str,
        panels: dict[str, Any],
        *,
        pre_label: str,
        post_label: str,
        vehicle_arm: str,
        treatment_arm: str,
        eff_min_n: int,
    ) -> dict[str, Any]:
        """Compute Difference-in-Differences test and effect-size statistics for one endpoint."""
        pre_veh, post_veh = panels["pre_veh"], panels["post_veh"]
        pre_trt, post_trt = panels["pre_trt"], panels["post_trt"]
        paired_ids = panels["paired_block_ids"]
        unpaired_veh_ids = panels["unpaired_veh_ids"]
        unpaired_trt_ids = panels["unpaired_trt_ids"]

        def _delta_arr(post_df: pd.DataFrame, pre_df: pd.DataFrame, ids: list[str]) -> np.ndarray:
            if not ids:
                return np.empty(0, dtype=float)
            diff = pd.to_numeric(post_df.loc[ids, col], errors="coerce") - pd.to_numeric(
                pre_df.loc[ids, col], errors="coerce"
            )
            return diff.dropna().to_numpy(float)

        def _eval_paired_block(
            d_veh_p: np.ndarray,
            d_trt_p: np.ndarray,
            *,
            n_excl: int,
            tested_status: str,
            operand_scale: float | None = None,
        ) -> tuple[np.ndarray, np.ndarray, int, int, int, int, float, str, float, float, float, float]:
            did_vals = d_trt_p - d_veh_p
            n_p = len(did_vals)
            scale_did = max(
                float(operand_scale) if (operand_scale is not None and np.isfinite(operand_scale)) else 0.0,
                float(np.max(np.abs(d_veh_p))) if n_p else 0.0,
                float(np.max(np.abs(d_trt_p))) if n_p else 0.0,
                1e-30,
            )
            tol_did = 1e-12 * scale_did
            n_nonzero = int(np.count_nonzero(np.abs(did_vals) > tol_did))
            if n_p == 0:
                p_val, status = np.nan, "missing_arm_subjects"
            elif n_p < eff_min_n:
                p_val, status = np.nan, "descriptive_underpowered"
            elif n_nonzero == 0:
                p_val, status = 1.0, "tested_wilcoxon_paired_did_all_zero_ties"
            elif n_nonzero < eff_min_n:
                p_val, status = np.nan, f"descriptive_underpowered_nonzero_n<{eff_min_n}"
            else:
                p_val, status = _wilcoxon_two_sided_exact_ties(did_vals, zero_tol=tol_did), tested_status
            hl_did = _hodges_lehmann(did_vals) if n_p else np.nan
            med_shift = float(np.median(did_vals)) if n_p else np.nan
            mean_shift = float(np.mean(did_vals)) if n_p else np.nan
            dz_sd = float(np.std(did_vals, ddof=1)) if n_p >= 2 else np.nan
            p_dz = (
                float(np.mean(did_vals) / dz_sd)
                if (n_nonzero > 0 and np.isfinite(dz_sd) and dz_sd > tol_did)
                else np.nan
            )
            return d_veh_p, d_trt_p, n_p, n_p, n_p, n_excl, p_val, status, hl_did, med_shift, mean_shift, p_dz

        def _paired_operand_scale(ids_index: pd.Index) -> float:
            if len(ids_index) == 0:
                return 1e-30
            return max(
                float(np.max(np.abs(pd.to_numeric(pre_veh.loc[ids_index, col], errors="coerce").to_numpy(float)))),
                float(np.max(np.abs(pd.to_numeric(post_veh.loc[ids_index, col], errors="coerce").to_numpy(float)))),
                float(np.max(np.abs(pd.to_numeric(pre_trt.loc[ids_index, col], errors="coerce").to_numpy(float)))),
                float(np.max(np.abs(pd.to_numeric(post_trt.loc[ids_index, col], errors="coerce").to_numpy(float)))),
                1e-30,
            )

        if panels["all_paired"]:
            d_veh_s = pd.to_numeric(post_veh.loc[paired_ids, col], errors="coerce") - pd.to_numeric(
                pre_veh.loc[paired_ids, col], errors="coerce"
            )
            d_trt_s = pd.to_numeric(post_trt.loc[paired_ids, col], errors="coerce") - pd.to_numeric(
                pre_trt.loc[paired_ids, col], errors="coerce"
            )
            pair_did = pd.DataFrame({"veh": d_veh_s, "trt": d_trt_s}).dropna()
            (
                d_veh, d_trt, n_veh, n_trt, n_pairs, n_excluded_unmatched,
                p_val, status, hl_did, did_med_shift, did_mean_shift, paired_dz,
            ) = _eval_paired_block(
                pair_did["veh"].to_numpy(float),
                pair_did["trt"].to_numpy(float),
                n_excl=0,
                tested_status="tested_wilcoxon_paired_did",
                operand_scale=_paired_operand_scale(pair_did.index),
            )
        elif panels["is_partially_paired"]:
            d_veh_p_s = pd.to_numeric(post_veh.loc[paired_ids, col], errors="coerce") - pd.to_numeric(
                pre_veh.loc[paired_ids, col], errors="coerce"
            )
            d_trt_p_s = pd.to_numeric(post_trt.loc[paired_ids, col], errors="coerce") - pd.to_numeric(
                pre_trt.loc[paired_ids, col], errors="coerce"
            )
            pair_did = pd.DataFrame({"veh": d_veh_p_s, "trt": d_trt_p_s}).dropna()
            d_veh_p, d_trt_p = pair_did["veh"].to_numpy(float), pair_did["trt"].to_numpy(float)
            d_veh_u = _delta_arr(post_veh, pre_veh, unpaired_veh_ids)
            d_trt_u = _delta_arr(post_trt, pre_trt, unpaired_trt_ids)
            n_p, n_uv, n_ut = len(d_veh_p), len(d_veh_u), len(d_trt_u)
            if n_p > 0 and (n_uv == 0 or n_ut == 0):
                (
                    d_veh, d_trt, n_veh, n_trt, n_pairs, n_excluded_unmatched,
                    p_val, status, hl_did, did_med_shift, did_mean_shift, paired_dz,
                ) = _eval_paired_block(
                    d_veh_p,
                    d_trt_p,
                    n_excl=int(n_uv + n_ut),
                    tested_status="tested_wilcoxon_paired_did_unpaired_excluded",
                    operand_scale=_paired_operand_scale(pair_did.index),
                )
            elif n_p == 0:
                d_veh, d_trt = d_veh_u, d_trt_u
                n_veh, n_trt, n_pairs, n_excluded_unmatched = n_uv, n_ut, 0, 0
                if n_veh == 0 or n_trt == 0:
                    p_val, status = np.nan, "missing_arm_subjects"
                elif min(n_veh, n_trt) < eff_min_n:
                    p_val, status = np.nan, "descriptive_underpowered"
                else:
                    p_val = float(stats.mannwhitneyu(d_trt, d_veh, alternative="two-sided").pvalue)
                    status = "tested_mannwhitney_did"
                hl_did = float(np.median(d_trt[:, None] - d_veh[None, :])) if (n_veh and n_trt) else np.nan
                did_med_shift = float(np.median(d_trt) - np.median(d_veh)) if (n_veh and n_trt) else np.nan
                did_mean_shift = float(np.mean(d_trt) - np.mean(d_veh)) if (n_veh and n_trt) else np.nan
                paired_dz = np.nan
            else:
                d_veh = np.concatenate([d_veh_p, d_veh_u])
                d_trt = np.concatenate([d_trt_p, d_trt_u])
                n_veh, n_trt, n_pairs, n_excluded_unmatched = len(d_veh), len(d_trt), n_p, 0
                if min(n_veh, n_trt) < eff_min_n:
                    p_val, status = np.nan, "descriptive_underpowered"
                else:
                    p_val = _stratified_partially_paired_permutation_p(
                        d_veh_p, d_trt_p, d_veh_u, d_trt_u, n_perm=9999, seed=self.random_seed
                    )
                    status = "tested_stratified_permutation_partially_paired_did"
                hl_did = float(np.median(d_trt[:, None] - d_veh[None, :]))
                did_med_shift = float(np.median(d_trt) - np.median(d_veh))
                did_mean_shift = float(np.mean(d_trt) - np.mean(d_veh))
                did_p = d_trt_p - d_veh_p
                dz_sd = float(np.std(did_p, ddof=1)) if n_p >= 2 else np.nan
                paired_dz = float(np.mean(did_p) / dz_sd) if (np.isfinite(dz_sd) and dz_sd > 0) else np.nan
        else:
            d_veh = _delta_arr(post_veh, pre_veh, panels["shared_veh"])
            d_trt = _delta_arr(post_trt, pre_trt, panels["shared_trt"])
            n_veh, n_trt, n_pairs, n_excluded_unmatched = len(d_veh), len(d_trt), 0, 0
            if n_veh == 0 or n_trt == 0:
                p_val, status = np.nan, "missing_arm_subjects"
            elif min(n_veh, n_trt) < eff_min_n:
                p_val, status = np.nan, "descriptive_underpowered"
            else:
                p_val = float(stats.mannwhitneyu(d_trt, d_veh, alternative="two-sided").pvalue)
                status = "tested_mannwhitney_did"
            hl_did = float(np.median(d_trt[:, None] - d_veh[None, :])) if (n_veh and n_trt) else np.nan
            did_med_shift = float(np.median(d_trt) - np.median(d_veh)) if (n_veh and n_trt) else np.nan
            did_mean_shift = float(np.mean(d_trt) - np.mean(d_veh)) if (n_veh and n_trt) else np.nan
            paired_dz = np.nan

        return {
            "endpoint": col,
            "pre_label": str(pre_label),
            "post_label": str(post_label),
            "vehicle_arm": str(vehicle_arm),
            "treatment_arm": str(treatment_arm),
            "n_vehicle_subjects": n_veh,
            "n_treatment_subjects": n_trt,
            "n_paired_subjects": n_pairs,
            "n_excluded_unmatched_subjects": n_excluded_unmatched,
            "vehicle_median_delta": float(np.median(d_veh)) if n_veh else np.nan,
            "treatment_median_delta": float(np.median(d_trt)) if n_trt else np.nan,
            "did_median_shift": did_med_shift,
            "hodges_lehmann_did": hl_did,
            "did_mean_shift": did_mean_shift,
            "hedges_g_did": _hedges_g(d_trt, d_veh) if (n_veh >= 2 and n_trt >= 2) else np.nan,
            "paired_cohen_dz_did": paired_dz,
            "p_value": p_val,
            "test_status": status,
        }

    def difference_in_differences(
        self,
        inference_table: pd.DataFrame,
        *,
        pre_label: str,
        post_label: str,
        arm_column: str = "treatment_arm",
        vehicle_arm: str = "Vehicle",
        treatment_arm: str = "Drug",
        endpoints: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Time-matched Vehicle Difference-in-Differences (`Delta_Drug - Delta_Vehicle`)."""
        assert_inference_unit_table(inference_table, extra_stratum_columns=(arm_column,))
        if arm_column not in inference_table.columns:
            raise ValueError(f"arm_column {arm_column!r} not found in inference_table")
        panels = self._did_prepare_arm_panels(
            inference_table,
            pre_label=pre_label,
            post_label=post_label,
            arm_column=arm_column,
            vehicle_arm=vehicle_arm,
            treatment_arm=treatment_arm,
        )
        eff_min_n = max(4, self.minimum_n_for_test)
        cols = (
            list(endpoints)
            if endpoints is not None
            else [c for c in inference_table.columns if _is_default_endpoint_column(inference_table, c, {arm_column})]
        )
        rows = [
            self._did_compute_endpoint_row(
                col,
                panels,
                pre_label=pre_label,
                post_label=post_label,
                vehicle_arm=vehicle_arm,
                treatment_arm=treatment_arm,
                eff_min_n=eff_min_n,
            )
            for col in cols
        ]
        out = pd.DataFrame(rows)
        if not out.empty:
            out["fdr_q_value"] = _bh_adjust(out["p_value"])
        return out

    @staticmethod
    def _prepare_rescue_baseline_cohort(
        inference_table: pd.DataFrame,
        *,
        feats: list[str],
        healthy_group: str,
        disease_group: str,
        baseline_label: str,
        activity_floor_column: str | None,
        synchrony_column: str | None,
    ) -> tuple[pd.DataFrame, str | None, int, int]:
        """Validate columns and isolate the 1-row-per-subject baseline training cohort."""
        if len(feats) < 2:
            raise ValueError("At least 2 feature_columns are required to define a multivariate rescue space")
        missing = sorted(set(feats) - set(inference_table.columns))
        if missing:
            raise ValueError(f"feature_columns missing from inference_table: {missing}")

        resolved_act_col = activity_floor_column
        if resolved_act_col is not None and resolved_act_col not in inference_table.columns:
            if resolved_act_col == "firing_rate_hz":
                found_alias = None
                for cand in (
                    "firing_rate_hz_mean",
                    "mean_unit_rate_hz",
                    "sua_firing_rate_hz_mean",
                    "firing_rate_hz_median",
                    "vendor_mua_firing_rate_hz_mean",
                    "vendor_mua_firing_rate_hz_median",
                ):
                    if cand in inference_table.columns:
                        found_alias = cand
                        break
                if found_alias is None:
                    raise ValueError(
                        "activity_floor_column='firing_rate_hz' could not be resolved in inference_table "
                        f"(available: {sorted(inference_table.columns)}). Pass an explicit activity_floor_column "
                        "or activity_floor_column=None to disable the silencing floor."
                    )
                resolved_act_col = found_alias
            else:
                raise ValueError(
                    f"Explicit activity_floor_column {resolved_act_col!r} is missing from "
                    f"inference_table (available: {sorted(inference_table.columns)})"
                )
        if synchrony_column is not None and synchrony_column not in inference_table.columns:
            raise ValueError(f"Explicit synchrony_column {synchrony_column!r} is missing from inference_table")

        base_df = inference_table.loc[
            (inference_table["analysis_label"].astype(str) == str(baseline_label))
            & (inference_table["group"].astype(str).isin({str(healthy_group), str(disease_group)}))
        ].copy()
        if not base_df.empty:
            base_df = base_df.loc[base_df[feats].notna().any(axis=1)].reset_index(drop=True)
        if base_df.duplicated(["inference_unit_id", "group"]).any():
            extra_num = [
                c for c in (resolved_act_col, synchrony_column) if c and c in base_df.columns and c not in feats
            ]
            agg_cols = list(dict.fromkeys([*feats, *extra_num]))
            base_df = (
                base_df.groupby(["inference_unit_id", "group"], as_index=False, observed=True)[agg_cols]
                .mean()
                .reset_index(drop=True)
            )

        h_mask_b = base_df["group"].astype(str) == str(healthy_group)
        d_mask_b = base_df["group"].astype(str) == str(disease_group)
        for col_f in feats:
            cov_f = float(base_df[col_f].notna().mean()) if len(base_df) else 0.0
            h_fin_f = int(base_df.loc[h_mask_b, col_f].notna().sum())
            d_fin_f = int(base_df.loc[d_mask_b, col_f].notna().sum())
            if cov_f < 0.70 or h_fin_f < 2 or d_fin_f < 2:
                base_df = base_df.dropna(subset=[col_f]).reset_index(drop=True)
                h_mask_b = base_df["group"].astype(str) == str(healthy_group)
                d_mask_b = base_df["group"].astype(str) == str(disease_group)

        n_healthy = int(
            base_df.loc[base_df["group"].astype(str) == str(healthy_group), "inference_unit_id"].nunique()
        )
        n_disease = int(
            base_df.loc[base_df["group"].astype(str) == str(disease_group), "inference_unit_id"].nunique()
        )
        if n_healthy < 3 or n_disease < 3:
            raise ValueError(
                f"Disease-axis training requires >=3 baseline subjects in both {healthy_group!r} ({n_healthy}) "
                f"and {disease_group!r} ({n_disease})."
            )
        return base_df, resolved_act_col, n_healthy, n_disease

    def _fit_oof_and_frozen_disease_axis(
        self,
        base_df: pd.DataFrame,
        *,
        feats: list[str],
        healthy_group: str,
        disease_group: str,
        n_healthy: int,
        n_disease: int,
    ) -> dict[str, Any]:
        """Fit subject-grouped OOF CV models (fold-local imputer+scaler) and frozen deployment model."""
        import inspect

        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.preprocessing import RobustScaler

        X_train_raw = base_df[feats].to_numpy(float)
        y_train = (base_df["group"].astype(str) == str(disease_group)).astype(int).to_numpy()
        groups_train = base_df["inference_unit_id"].astype(str).to_numpy()
        baseline_imputed_counts = {
            feats[j]: int(np.sum(~np.isfinite(X_train_raw[:, j])))
            for j in range(len(feats))
            if np.any(~np.isfinite(X_train_raw[:, j]))
        }

        def _fit_imputer(X_fit: np.ndarray, y_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            p = X_fit.shape[1]
            med_blind, med_h, med_d = np.zeros(p), np.zeros(p), np.zeros(p)
            for j in range(p):
                col = X_fit[:, j]
                fin_all = col[np.isfinite(col)]
                m_all = float(np.median(fin_all)) if fin_all.size else 0.0
                fin_h = col[(y_fit == 0) & np.isfinite(col)]
                fin_d = col[(y_fit == 1) & np.isfinite(col)]
                med_h[j] = float(np.median(fin_h)) if fin_h.size else m_all
                med_d[j] = float(np.median(fin_d)) if fin_d.size else m_all
                med_blind[j] = 0.5 * (med_h[j] + med_d[j]) if (fin_h.size and fin_d.size) else m_all
            return med_h, med_d, med_blind

        def _apply_imputer(
            X_in: np.ndarray,
            grp_labels: np.ndarray | None,
            imputer: tuple[np.ndarray, np.ndarray, np.ndarray],
            *,
            blind: bool = True,
        ) -> np.ndarray:
            med_h, med_d, med_blind = imputer
            out_x = np.array(X_in, dtype=float, copy=True)
            for i_r in range(out_x.shape[0]):
                miss = ~np.isfinite(out_x[i_r])
                if not np.any(miss):
                    continue
                if blind or grp_labels is None:
                    fill = med_blind
                else:
                    g_lbl = str(grp_labels[i_r])
                    fill = (
                        med_h
                        if g_lbl == str(healthy_group)
                        else (med_d if g_lbl == str(disease_group) else med_blind)
                    )
                out_x[i_r, miss] = fill[miss]
            return out_x

        def _make_elastic_logreg() -> LogisticRegression:
            sig = inspect.signature(LogisticRegression)
            kwargs: dict[str, Any] = {
                "solver": "saga",
                "l1_ratio": 0.5,
                "C": 1.0,
                "class_weight": "balanced",
                "max_iter": 5000,
                "tol": 1e-3,
                "random_state": self.random_seed,
            }
            if "penalty" in sig.parameters and sig.parameters["penalty"].default == "l2":
                kwargs["penalty"] = "elasticnet"
            return LogisticRegression(**kwargs)

        n_splits = min(5, n_healthy, n_disease)
        oof_probs = np.full(len(y_train), np.nan, dtype=float)
        fold_models_by_uid: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray], RobustScaler, LogisticRegression]] = {}
        cv = StratifiedGroupKFold(n_splits=max(2, n_splits))
        for tr_idx, va_idx in cv.split(X_train_raw, y_train, groups_train):
            fold_imp = _fit_imputer(X_train_raw[tr_idx], y_train[tr_idx])
            X_tr_imp = _apply_imputer(X_train_raw[tr_idx], None, fold_imp, blind=True)
            X_va_imp = _apply_imputer(X_train_raw[va_idx], None, fold_imp, blind=True)
            fold_scaler = RobustScaler()
            Z_tr = fold_scaler.fit_transform(X_tr_imp)
            Z_va = fold_scaler.transform(X_va_imp)
            clf_cv = _make_elastic_logreg()
            clf_cv.fit(Z_tr, y_train[tr_idx])
            oof_probs[va_idx] = clf_cv.predict_proba(Z_va)[:, 1]
            for v_i in va_idx:
                fold_models_by_uid[str(groups_train[v_i])] = (fold_imp, fold_scaler, clf_cv)

        oof_auc = float(roc_auc_score(y_train, oof_probs)) if np.isfinite(oof_probs).all() else float("nan")
        full_imputer = _fit_imputer(X_train_raw, y_train)
        X_train = _apply_imputer(X_train_raw, None, full_imputer, blind=True)
        scaler = RobustScaler()
        Z_train = scaler.fit_transform(X_train)
        clf_frozen = _make_elastic_logreg()
        clf_frozen.fit(Z_train, y_train)
        return {
            "X_train_raw": X_train_raw,
            "y_train": y_train,
            "Z_train": Z_train,
            "oof_auc": oof_auc,
            "fold_models_by_uid": fold_models_by_uid,
            "full_imputer": full_imputer,
            "apply_imputer": _apply_imputer,
            "scaler": scaler,
            "clf_frozen": clf_frozen,
            "baseline_imputed_counts": baseline_imputed_counts,
        }

    @staticmethod
    def _compute_loo_healthy_mahalanobis(
        base_df: pd.DataFrame,
        axis_fit: dict[str, Any],
        *,
        healthy_group: str,
        resolved_act_col: str | None,
        synchrony_column: str | None,
    ) -> dict[str, Any]:
        """Fit Ledoit-Wolf healthy covariance precision, LOO Mahalanobis geometry, and physiological refs."""
        from sklearn.covariance import LedoitWolf

        y_train = axis_fit["y_train"]
        Z_train = axis_fit["Z_train"]
        X_train_raw = axis_fit["X_train_raw"]
        scaler = axis_fit["scaler"]
        full_imputer = axis_fit["full_imputer"]

        Z_healthy = Z_train[y_train == 0]
        X_healthy_raw = X_train_raw[y_train == 0]
        healthy_centroid = np.mean(Z_healthy, axis=0)
        lw = LedoitWolf().fit(Z_healthy)
        cov_reg = lw.covariance_ + 0.05 * np.eye(Z_healthy.shape[1], dtype=float)
        precision = np.linalg.pinv(cov_reg)

        diff_d = Z_train[y_train == 1] - healthy_centroid[None, :]
        d_dists = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", diff_d, precision, diff_d)))
        characteristic_dist = max(1.0, float(np.median(d_dists)))

        healthy_base_df = base_df.loc[base_df["group"].astype(str) == str(healthy_group)].reset_index(drop=True)
        loo_mahal_by_key: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        loo_healthy_dists = np.empty(len(Z_healthy), dtype=float)
        p_dim = int(Z_healthy.shape[1])
        for h_i in range(len(Z_healthy)):
            x_loo_raw = np.delete(X_healthy_raw, h_i, axis=0)
            loo_h_med = np.array(
                [
                    float(np.median(x_loo_raw[:, j][np.isfinite(x_loo_raw[:, j])]))
                    if np.any(np.isfinite(x_loo_raw[:, j]))
                    else float(full_imputer[0][j])
                    for j in range(p_dim)
                ],
                dtype=float,
            )
            x_loo_imp = np.where(np.isfinite(x_loo_raw), x_loo_raw, loo_h_med[None, :])
            x_hi_imp = np.where(np.isfinite(X_healthy_raw[h_i]), X_healthy_raw[h_i], loo_h_med)
            z_loo = scaler.transform(x_loo_imp)
            z_hi = scaler.transform(x_hi_imp[None, :])[0]
            c_h = np.mean(z_loo, axis=0)
            cov_h = (
                LedoitWolf().fit(z_loo).covariance_ + 0.05 * np.eye(p_dim, dtype=float)
                if len(z_loo) >= 2
                else 0.05 * np.eye(p_dim, dtype=float)
            )
            prec_h = np.linalg.pinv(cov_h)
            loo_mahal_by_key[(str(healthy_base_df.loc[h_i, "inference_unit_id"]), str(healthy_base_df.loc[h_i, "group"]))] = (
                c_h,
                prec_h,
            )
            diff_h = z_hi - c_h
            loo_healthy_dists[h_i] = float(np.sqrt(max(0.0, float(diff_h @ prec_h @ diff_h))))

        healthy_act_med = None
        if resolved_act_col and resolved_act_col in healthy_base_df.columns:
            act_vals = pd.to_numeric(healthy_base_df[resolved_act_col], errors="coerce").dropna().to_numpy(float)
            if len(act_vals) > 0:
                med_act = float(np.median(act_vals))
                if med_act > 0:
                    healthy_act_med = med_act
                else:
                    mean_act = float(np.mean(act_vals))
                    healthy_act_med = mean_act if mean_act > 0 else 1.0
        healthy_sync_med, healthy_sync_mad = (None, None)
        if synchrony_column and synchrony_column in healthy_base_df.columns:
            s_vals = healthy_base_df[synchrony_column].dropna().to_numpy(float)
            if len(s_vals) >= 2:
                healthy_sync_med = float(np.median(s_vals))
                healthy_sync_mad = max(0.02, float(1.4826 * np.median(np.abs(s_vals - healthy_sync_med))))

        return {
            "healthy_centroid": healthy_centroid,
            "precision": precision,
            "characteristic_dist": characteristic_dist,
            "loo_mahal_by_key": loo_mahal_by_key,
            "healthy_mahal_p99": max(3.0, float(np.quantile(loo_healthy_dists, 0.95)) * 1.35),
            "healthy_act_med": healthy_act_med,
            "healthy_sync_med": healthy_sync_med,
            "healthy_sync_mad": healthy_sync_mad,
        }

    @staticmethod
    def _align_and_project_rescue_trajectories(
        inference_table: pd.DataFrame,
        axis_fit: dict[str, Any],
        healthy_geom: dict[str, Any],
        *,
        feats: list[str],
        baseline_label: str,
        post_label: str,
        arm_column: str,
    ) -> dict[str, Any]:
        """Pair (baseline -> post) rows and compute OOF/frozen R_disease and LOO R_distance."""
        use_composite_key = arm_column in inference_table.columns
        pre_src = inference_table.loc[inference_table["analysis_label"].astype(str) == str(baseline_label)].copy()
        if not pre_src.empty:
            pre_src = pre_src.loc[pre_src[feats].notna().any(axis=1)].copy()
        post_src = inference_table.loc[inference_table["analysis_label"].astype(str) == str(post_label)].copy()
        if not post_src.empty:
            post_src = post_src.loc[post_src[feats].notna().any(axis=1)].copy()

        key_cols = ["inference_unit_id"]
        if "group" in pre_src.columns and "group" in post_src.columns:
            key_cols.append("group")
        if use_composite_key:
            key_cols.append(arm_column)
        for kc in key_cols:
            pre_src[kc] = pre_src[kc].astype(str)
            post_src[kc] = post_src[kc].astype(str)
        pre_idx_map = {tuple(r): pos for pos, r in enumerate(pre_src[key_cols].itertuples(index=False, name=None))}
        post_idx_map = {tuple(r): pos for pos, r in enumerate(post_src[key_cols].itertuples(index=False, name=None))}
        paired_keys = sorted(set(pre_idx_map) & set(post_idx_map))
        if not paired_keys:
            raise ValueError(f"No subjects carry complete features at both {baseline_label!r} and {post_label!r}")

        pre_aligned = pre_src.iloc[[pre_idx_map[k] for k in paired_keys]].reset_index(drop=True)
        post_aligned = post_src.iloc[[post_idx_map[k] for k in paired_keys]].reset_index(drop=True)
        paired_uids = pre_aligned["inference_unit_id"].astype(str).tolist()
        X_pre_unimputed = pre_aligned[feats].to_numpy(float)
        apply_imputer = axis_fit["apply_imputer"]
        X_pre_raw = apply_imputer(X_pre_unimputed, None, axis_fit["full_imputer"], blind=True)
        X_post_raw = post_aligned[feats].to_numpy(float)
        nan_post_mask = ~np.isfinite(X_post_raw)
        n_post_missing = np.sum(nan_post_mask, axis=1).astype(int)
        X_post_aligned = np.where(nan_post_mask, X_pre_raw, X_post_raw)

        scaler = axis_fit["scaler"]
        Z_pre = scaler.transform(X_pre_raw)
        Z_post = scaler.transform(X_post_aligned)
        delta_Z = Z_post - Z_pre

        prob_pre = np.empty(len(paired_keys), dtype=float)
        prob_post = np.empty(len(paired_keys), dtype=float)
        prob_pre_source: list[str] = []
        fold_models_by_uid = axis_fit["fold_models_by_uid"]
        clf_frozen = axis_fit["clf_frozen"]
        for i, uid in enumerate(paired_uids):
            if uid in fold_models_by_uid:
                f_imp, f_scaler, f_clf = fold_models_by_uid[uid]
                x_pre_i_imp = apply_imputer(X_pre_unimputed[i : i + 1], None, f_imp, blind=True)
                x_post_i_imp = np.where(nan_post_mask[i : i + 1], x_pre_i_imp, X_post_raw[i : i + 1])
                prob_pre[i] = float(f_clf.predict_proba(f_scaler.transform(x_pre_i_imp))[0, 1])
                prob_post[i] = float(f_clf.predict_proba(f_scaler.transform(x_post_i_imp))[0, 1])
                prob_pre_source.append("oof_cv")
            else:
                prob_pre[i] = float(clf_frozen.predict_proba(Z_pre[i : i + 1])[0, 1])
                prob_post[i] = float(clf_frozen.predict_proba(Z_post[i : i + 1])[0, 1])
                prob_pre_source.append("frozen_model")

        arms_vec = (
            post_aligned[arm_column].astype(str).to_numpy()
            if arm_column in post_aligned.columns
            else np.array(["unknown"] * len(paired_keys), dtype=object)
        )
        groups_vec = post_aligned["group"].astype(str).to_numpy()
        dist_pre = np.empty(len(paired_keys), dtype=float)
        dist_post = np.empty(len(paired_keys), dtype=float)
        loo_mahal_by_key = healthy_geom["loo_mahal_by_key"]
        healthy_centroid = healthy_geom["healthy_centroid"]
        precision = healthy_geom["precision"]
        for i in range(len(paired_keys)):
            c_i, prec_i = loo_mahal_by_key.get((paired_uids[i], str(groups_vec[i])), (healthy_centroid, precision))
            d_pre_i = Z_pre[i] - c_i
            d_post_i = Z_post[i] - c_i
            dist_pre[i] = float(np.sqrt(max(0.0, float(d_pre_i @ prec_i @ d_pre_i))))
            dist_post[i] = float(np.sqrt(max(0.0, float(d_post_i @ prec_i @ d_post_i))))

        return {
            "paired_uids": paired_uids,
            "post_aligned": post_aligned,
            "arms_vec": arms_vec,
            "groups_vec": groups_vec,
            "delta_Z": delta_Z,
            "prob_pre": prob_pre,
            "prob_post": prob_post,
            "prob_pre_source": prob_pre_source,
            "r_disease": prob_pre - prob_post,
            "dist_pre": dist_pre,
            "dist_post": dist_post,
            "r_distance": (dist_pre - dist_post) / healthy_geom["characteristic_dist"],
            "n_post_missing": n_post_missing,
        }

    @staticmethod
    def _compute_rescue_cosine_and_penalties(
        proj: dict[str, Any],
        axis_fit: dict[str, Any],
        healthy_geom: dict[str, Any],
        *,
        disease_group: str,
        reference_rescue_arm: str | None,
        resolved_act_col: str | None,
        silence_floor_fraction_of_healthy: float,
        synchrony_column: str | None,
        hypersynchrony_z_max: float,
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, int]:
        """Compute LOO reference cosine alignment R_ket and abnormal/neurotoxicity penalty P_abnormal."""
        groups_vec = proj["groups_vec"]
        arms_vec = proj["arms_vec"]
        delta_Z = proj["delta_Z"]
        post_aligned = proj["post_aligned"]
        dist_pre = proj["dist_pre"]
        dist_post = proj["dist_post"]
        n_rows = len(groups_vec)

        ref_mask = (
            (groups_vec == str(disease_group)) & (arms_vec == str(reference_rescue_arm))
            if reference_rescue_arm
            else np.zeros(n_rows, dtype=bool)
        )
        n_ref_subjects = int(np.count_nonzero(ref_mask))
        centroid_fallback_dir = healthy_geom["healthy_centroid"] - np.mean(
            axis_fit["Z_train"][axis_fit["y_train"] == 1], axis=0
        )
        v_ket = np.mean(delta_Z[ref_mask], axis=0) if n_ref_subjects > 0 else centroid_fallback_dir

        r_ket = np.zeros(n_rows, dtype=float)
        for i in range(n_rows):
            if ref_mask[i] and n_ref_subjects >= 2:
                other_ref = ref_mask.copy()
                other_ref[i] = False
                v_ref_i = np.mean(delta_Z[other_ref], axis=0)
            elif ref_mask[i] and n_ref_subjects == 1:
                v_ref_i = centroid_fallback_dir
            else:
                v_ref_i = v_ket
            v_norm_i = float(np.linalg.norm(v_ref_i))
            norm_i = float(np.linalg.norm(delta_Z[i]))
            if v_norm_i > 1e-9 and norm_i > 1e-9:
                raw_cos = float((delta_Z[i] @ v_ref_i) / (norm_i * v_norm_i))
                step_ratio = norm_i / v_norm_i
                mag_weight = (
                    min(1.0, step_ratio) * float(np.exp(-max(0.0, step_ratio - 1.25)))
                    if raw_cos > 0.0
                    else min(1.5, step_ratio)
                )
                r_ket[i] = raw_cos * mag_weight

        p_abnormal = np.zeros(n_rows, dtype=float)
        abnormal_reasons: list[str] = []
        healthy_act_med = healthy_geom["healthy_act_med"]
        healthy_sync_med = healthy_geom["healthy_sync_med"]
        healthy_sync_mad = healthy_geom["healthy_sync_mad"]
        healthy_mahal_p99 = healthy_geom["healthy_mahal_p99"]
        n_post_missing = proj["n_post_missing"]
        n_feats_total = max(1, int(delta_Z.shape[1]))
        for idx in range(n_rows):
            reasons_i: list[str] = []
            pen_i = 0.0
            if int(n_post_missing[idx]) > 0:
                pen_i += float(np.clip(0.5 * (float(n_post_missing[idx]) / float(n_feats_total)), 0.0, 1.0))
                reasons_i.append("post_feature_missingness")
            if healthy_act_med is not None and healthy_act_med > 0 and resolved_act_col and resolved_act_col in post_aligned.columns:
                post_act = float(post_aligned.loc[idx, resolved_act_col])
                floor_val = silence_floor_fraction_of_healthy * healthy_act_med
                if not np.isfinite(post_act):
                    reasons_i.append("unobservable_activity_floor")
                elif post_act < floor_val:
                    octaves_below_floor = np.log2((floor_val + 0.02) / (max(0.0, post_act) + 0.02))
                    pen_i += float(np.clip(0.85 * octaves_below_floor, 0.0, 2.5))
                    reasons_i.append("severe_activity_silencing")
            if healthy_sync_med is not None and healthy_sync_mad is not None and synchrony_column in post_aligned.columns:
                post_sync = float(post_aligned.loc[idx, synchrony_column])
                sync_z = (post_sync - healthy_sync_med) / healthy_sync_mad
                if np.isfinite(sync_z) and sync_z > hypersynchrony_z_max:
                    pen_i += float(np.clip((sync_z - hypersynchrony_z_max) / hypersynchrony_z_max, 0.0, 1.5))
                    reasons_i.append("pathological_hypersynchrony")
            if dist_post[idx] > healthy_mahal_p99 and dist_post[idx] > dist_pre[idx] + 0.25:
                pen_i += float(np.clip((dist_post[idx] - healthy_mahal_p99) / healthy_mahal_p99, 0.0, 1.5))
                reasons_i.append("off_manifold_excursion")
            p_abnormal[idx] = pen_i
            abnormal_reasons.append(";".join(reasons_i))
        return r_ket, p_abnormal, abnormal_reasons, ref_mask, n_ref_subjects

    def score_drug_rescue_trajectories(
        self,
        inference_table: pd.DataFrame,
        *,
        feature_columns: Sequence[str],
        healthy_group: str = "Sham",
        disease_group: str = "SNI",
        baseline_label: str = "baseline",
        post_label: str = "drug",
        arm_column: str = "treatment_arm",
        vehicle_arm: str = "Vehicle",
        reference_rescue_arm: str | None = "Ketamine",
        activity_floor_column: str | None = "firing_rate_hz",
        silence_floor_fraction_of_healthy: float = 0.15,
        synchrony_column: str | None = None,
        hypersynchrony_z_max: float = 4.0,
        weights: tuple[float, float, float, float] = (0.35, 0.35, 0.30, 0.85),
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fit a baseline-only Disease Phenotype Model and score Drug Rescue + Toxicity Penalty."""
        assert_inference_unit_table(inference_table, extra_stratum_columns=(arm_column,))
        feats = list(feature_columns)
        base_df, resolved_act_col, n_healthy, n_disease = self._prepare_rescue_baseline_cohort(
            inference_table,
            feats=feats,
            healthy_group=healthy_group,
            disease_group=disease_group,
            baseline_label=baseline_label,
            activity_floor_column=activity_floor_column,
            synchrony_column=synchrony_column,
        )
        axis_fit = self._fit_oof_and_frozen_disease_axis(
            base_df,
            feats=feats,
            healthy_group=healthy_group,
            disease_group=disease_group,
            n_healthy=n_healthy,
            n_disease=n_disease,
        )
        healthy_geom = self._compute_loo_healthy_mahalanobis(
            base_df,
            axis_fit,
            healthy_group=healthy_group,
            resolved_act_col=resolved_act_col,
            synchrony_column=synchrony_column,
        )
        proj = self._align_and_project_rescue_trajectories(
            inference_table,
            axis_fit,
            healthy_geom,
            feats=feats,
            baseline_label=baseline_label,
            post_label=post_label,
            arm_column=arm_column,
        )
        r_ket, p_abnormal, abnormal_reasons, ref_mask, n_ref_subjects = (
            self._compute_rescue_cosine_and_penalties(
                proj,
                axis_fit,
                healthy_geom,
                disease_group=disease_group,
                reference_rescue_arm=reference_rescue_arm,
                resolved_act_col=resolved_act_col,
                silence_floor_fraction_of_healthy=silence_floor_fraction_of_healthy,
                synchrony_column=synchrony_column,
                hypersynchrony_z_max=hypersynchrony_z_max,
            )
        )

        w1, w2, w3, w4 = map(float, weights)
        raw_rescue = w1 * proj["r_disease"] + w2 * proj["r_distance"] + w3 * r_ket - w4 * p_abnormal
        groups_vec, arms_vec = proj["groups_vec"], proj["arms_vec"]
        veh_mask = (groups_vec == str(disease_group)) & (arms_vec == str(vehicle_arm))
        veh_med = float(np.median(raw_rescue[veh_mask])) if np.any(veh_mask) else 0.0
        ket_med = float(np.median(raw_rescue[ref_mask])) if np.any(ref_mask) else None
        norm_rescue = (
            (raw_rescue - veh_med) / (ket_med - veh_med)
            if (ket_med is not None and (ket_med - veh_med) > 1e-6)
            else np.full(len(raw_rescue), np.nan, dtype=float)
        )

        scores_df = pd.DataFrame(
            {
                "inference_unit_id": proj["paired_uids"],
                "inference_unit_type": self.inference_unit_type,
                "group": groups_vec,
                arm_column: arms_vec,
                "disease_score_pre": proj["prob_pre"],
                "prob_pre_source": proj["prob_pre_source"],
                "disease_score_post": proj["prob_post"],
                "R_disease": proj["r_disease"],
                "mahal_distance_to_healthy_pre": proj["dist_pre"],
                "mahal_distance_to_healthy_post": proj["dist_post"],
                "R_distance": proj["r_distance"],
                "R_ket_cosine": r_ket,
                "P_abnormal": p_abnormal,
                "abnormal_flags": abnormal_reasons,
                "n_post_features_missing": proj["n_post_missing"],
                "rescue_score_raw": raw_rescue,
                "rescue_score_vehicle_centered": raw_rescue - veh_med,
                "rescue_score_assay_normalized": norm_rescue,
                "claim_boundary": "exploratory_assay_score;external_cohort_and_viability_required",
            }
        )
        oof_auc = axis_fit["oof_auc"]
        post_aligned = proj["post_aligned"]
        model_info = {
            "healthy_group": str(healthy_group),
            "disease_group": str(disease_group),
            "baseline_label": str(baseline_label),
            "post_label": str(post_label),
            "n_healthy_baseline_subjects": n_healthy,
            "n_disease_baseline_subjects": n_disease,
            "baseline_oof_roc_auc": oof_auc,
            "weak_baseline_separation_warning": bool(not np.isfinite(oof_auc) or oof_auc < 0.65),
            "reference_rescue_vector_loo_applied": bool(n_ref_subjects >= 2),
            "feature_columns": feats,
            "weights": {"w_disease": w1, "w_distance": w2, "w_ket": w3, "w_abnormal": w4},
            "reference_rescue_vector_source": (
                f"{disease_group}+{reference_rescue_arm}" if np.any(ref_mask) else "healthy_minus_disease_centroid"
            ),
            "vehicle_median_raw_score": veh_med,
            "reference_rescue_median_raw_score": ket_med,
            "oof_scaling_scope": "fold_local_train_subjects_only",
            "baseline_imputation_scope": "fold_local_class_balanced_blind_midpoint",
            "baseline_imputed_cells_by_feature": axis_fit["baseline_imputed_counts"],
            "intervention_rows_in_disease_axis_fit": 0,
            "activity_floor_column_resolved": resolved_act_col,
            "activity_floor_evaluated": bool(
                healthy_geom["healthy_act_med"] is not None and resolved_act_col and resolved_act_col in post_aligned.columns
            ),
            "synchrony_evaluated": bool(
                healthy_geom["healthy_sync_med"] is not None and synchrony_column in post_aligned.columns
            ),
        }
        return scores_df, model_info
