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
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

from ..group import _bh_adjust

_ENTITY_LEVEL_FORBIDDEN_COLUMNS = frozenset(
    {"unit_id", "unit_key", "channel_id", "electrode_id", "spike_index"}
)


def assert_inference_unit_table(
    table: pd.DataFrame,
    *,
    unit_column: str = "inference_unit_id",
    label_column: str = "analysis_label",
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
    dups = table.duplicated([unit_column, label_column], keep=False)
    if dups.any():
        offending = table.loc[dups, [unit_column, label_column]].drop_duplicates().to_dict(orient="records")
        raise ValueError(
            f"Pseudoreplication violation: multiple rows share the same ({unit_column}, {label_column}): "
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
        return 0.0 if np.isclose(np.mean(x), np.mean(y)) else float("nan")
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
        passthrough_recording_cols: Sequence[str] = ("treatment_arm",),
    ) -> pd.DataFrame:
        """Two-stage aggregation: (entity -> recording) then (recording -> animal/inference_unit)."""
        if entity_or_recording_table is None or entity_or_recording_table.empty:
            raise ValueError("Input table is empty")
        df = entity_or_recording_table.copy()
        if "recording_id" not in df.columns:
            raise ValueError("Input table must carry 'recording_id'")
        if label_column not in df.columns:
            raise ValueError(f"label_column {label_column!r} not in table (columns: {list(df.columns)})")

        df["recording_id"] = df["recording_id"].astype(str)
        df["analysis_label"] = df[label_column].astype(str)

        entity_cols = sorted(_ENTITY_LEVEL_FORBIDDEN_COLUMNS & set(df.columns))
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

        # Stage A: Collapse entity rows (units / electrodes) within each (recording_id, analysis_label)
        if entity_cols:
            ent_col = entity_cols[0]
            agg_spec: dict[str, Any] = {c: entity_agg for c in numeric_cols}
            for bc in bool_cols:
                agg_spec[bc] = "mean"
            rec_level = (
                df.groupby(["recording_id", "analysis_label"], observed=True)
                .agg(agg_spec)
                .reset_index()
            )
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

        meta_cols = ["recording_id", "experimental_unit_id", "subject_id", "group"] + [
            c for c in passthrough_recording_cols if c in self.recordings.columns and c not in {"recording_id", "experimental_unit_id", "subject_id", "group"}
        ]
        rec_meta = self.recordings[meta_cols].drop_duplicates("recording_id")
        merged = rec_level.merge(rec_meta, on="recording_id", how="left", validate="many_to_one")
        if merged[self.unit_source_column].isna().any():
            missing_recs = sorted(merged.loc[merged[self.unit_source_column].isna(), "recording_id"].unique())
            raise ValueError(f"Recordings missing from metadata table: {missing_recs}")

        merged["inference_unit_id"] = merged[self.unit_source_column].astype(str)
        merged["inference_unit_type"] = self.inference_unit_type

        # Stage B: Collapse multiple slices/recordings per animal (inference_unit_id) by mean
        group_keys = ["inference_unit_id", "inference_unit_type", "group", "analysis_label"] + [
            c for c in passthrough_recording_cols if c in merged.columns
        ]
        meas_cols = [
            c
            for c in merged.columns
            if c not in set(group_keys) | {"recording_id", "experimental_unit_id", "subject_id", "event_id", "window_id", "condition", "phase", "role"}
            and pd.api.types.is_numeric_dtype(merged[c])
        ]
        subject_df = merged.groupby(group_keys, observed=True)[meas_cols].mean().reset_index()
        n_slices = (
            merged.groupby(["inference_unit_id", "analysis_label"], observed=True)["recording_id"]
            .nunique()
            .rename("n_recordings_in_unit")
            .reset_index()
        )
        subject_df = subject_df.merge(n_slices, on=["inference_unit_id", "analysis_label"], how="left")
        assert_inference_unit_table(subject_df)
        return subject_df

    def paired_contrasts(
        self,
        inference_table: pd.DataFrame,
        contrasts: Sequence[tuple[str, str] | dict[str, str]],
        *,
        endpoints: Sequence[str] | None = None,
        group_filter: str | None = None,
    ) -> pd.DataFrame:
        """Within-subject paired Wilcoxon & Hodges-Lehmann contrasts with underpowered N gating."""
        assert_inference_unit_table(inference_table)
        work = inference_table.copy()
        if group_filter is not None:
            work = work.loc[work["group"].astype(str) == str(group_filter)].copy()

        meta = {
            "inference_unit_id",
            "inference_unit_type",
            "group",
            "analysis_label",
            "treatment_arm",
            "n_recordings_in_unit",
            "n_entities_aggregated",
            "n_observable_entities",
        }
        cols = list(endpoints) if endpoints is not None else [
            c for c in work.columns if c not in meta and pd.api.types.is_numeric_dtype(work[c])
        ]
        rows: list[dict[str, Any]] = []
        for item in contrasts:
            if isinstance(item, dict):
                ref_label, comp_label = str(item["reference"]), str(item["comparison"])
                c_name = str(item.get("name") or f"{comp_label}_vs_{ref_label}")
            else:
                ref_label, comp_label = str(item[0]), str(item[1])
                c_name = f"{comp_label}_vs_{ref_label}"

            ref_df = work.loc[work["analysis_label"] == ref_label].set_index("inference_unit_id")
            comp_df = work.loc[work["analysis_label"] == comp_label].set_index("inference_unit_id")
            shared_ids = sorted(set(ref_df.index) & set(comp_df.index))

            for col in cols:
                if not shared_ids or col not in work.columns:
                    rows.append(
                        {
                            "contrast": c_name,
                            "reference": ref_label,
                            "comparison": comp_label,
                            "endpoint": col,
                            "n_pairs": 0,
                            "n_nonzero_pairs": 0,
                            "reference_median": np.nan,
                            "comparison_median": np.nan,
                            "median_paired_delta": np.nan,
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
                deltas = (pair_df["comp"] - pair_df["ref"]).to_numpy(float)
                n_nonzero = int(np.count_nonzero(np.abs(deltas) > 1e-12))
                if n_pairs == 0:
                    p_val = np.nan
                    status = "all_nan"
                elif n_nonzero < self.minimum_n_for_test:
                    p_val = np.nan
                    status = f"descriptive_underpowered_n<{self.minimum_n_for_test}"
                else:
                    res = stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
                    p_val = float(res.pvalue)
                    status = "tested_wilcoxon_paired"

                rows.append(
                    {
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
                        "mean_paired_delta": float(np.mean(deltas)) if n_pairs else np.nan,
                        "p_value": p_val,
                        "test_status": status,
                    }
                )
        out = pd.DataFrame(rows)
        if not out.empty:
            out["fdr_q_value"] = _bh_adjust(out["p_value"])
        return out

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
        """Time-matched Vehicle Difference-in-Differences (`Delta_Drug - Delta_Vehicle`).

        Eliminates physiological slice rundown bias when comparing a Drug cohort
        against a concurrent Vehicle control cohort over identical recording durations.
        """
        assert_inference_unit_table(inference_table)
        if arm_column not in inference_table.columns:
            raise ValueError(f"arm_column {arm_column!r} not found in inference_table")

        pre_df = inference_table.loc[inference_table["analysis_label"] == str(pre_label)].set_index("inference_unit_id")
        post_df = inference_table.loc[inference_table["analysis_label"] == str(post_label)].set_index("inference_unit_id")
        shared = sorted(set(pre_df.index) & set(post_df.index))
        if not shared:
            raise ValueError(f"No subjects have both pre_label={pre_label!r} and post_label={post_label!r}")

        meta = {
            "inference_unit_id",
            "inference_unit_type",
            "group",
            "analysis_label",
            arm_column,
            "n_recordings_in_unit",
            "n_entities_aggregated",
            "n_observable_entities",
        }
        cols = list(endpoints) if endpoints is not None else [
            c for c in inference_table.columns if c not in meta and pd.api.types.is_numeric_dtype(inference_table[c])
        ]
        arms = pre_df.loc[shared, arm_column].astype(str)

        rows: list[dict[str, Any]] = []
        for col in cols:
            delta_s = pd.to_numeric(post_df.loc[shared, col], errors="coerce") - pd.to_numeric(
                pre_df.loc[shared, col], errors="coerce"
            )
            d_veh = delta_s.loc[arms == str(vehicle_arm)].dropna().to_numpy(float)
            d_trt = delta_s.loc[arms == str(treatment_arm)].dropna().to_numpy(float)
            n_veh, n_trt = len(d_veh), len(d_trt)

            if n_veh == 0 or n_trt == 0:
                p_val = np.nan
                status = "missing_arm_subjects"
            elif min(n_veh, n_trt) < max(3, self.minimum_n_for_test // 2):
                p_val = np.nan
                status = "descriptive_underpowered"
            else:
                res = stats.mannwhitneyu(d_trt, d_veh, alternative="two-sided")
                p_val = float(res.pvalue)
                status = "tested_mannwhitney_did"

            rows.append(
                {
                    "endpoint": col,
                    "pre_label": str(pre_label),
                    "post_label": str(post_label),
                    "vehicle_arm": str(vehicle_arm),
                    "treatment_arm": str(treatment_arm),
                    "n_vehicle_subjects": n_veh,
                    "n_treatment_subjects": n_trt,
                    "vehicle_median_delta": float(np.median(d_veh)) if n_veh else np.nan,
                    "treatment_median_delta": float(np.median(d_trt)) if n_trt else np.nan,
                    "did_median_shift": float(np.median(d_trt) - np.median(d_veh)) if (n_veh and n_trt) else np.nan,
                    "did_mean_shift": float(np.mean(d_trt) - np.mean(d_veh)) if (n_veh and n_trt) else np.nan,
                    "hedges_g_did": _hedges_g(d_trt, d_veh) if (n_veh >= 2 and n_trt >= 2) else np.nan,
                    "p_value": p_val,
                    "test_status": status,
                }
            )
        out = pd.DataFrame(rows)
        if not out.empty:
            out["fdr_q_value"] = _bh_adjust(out["p_value"])
        return out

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
        """Fit a baseline-only Disease Phenotype Model and score Drug Rescue + Toxicity Penalty.

        Implements:
            Rescue = w1 * R_disease + w2 * R_distance + w3 * R_ket - w4 * P_abnormal

        Hard Guardrails:
        1. Pseudoreplication check (`inference_unit_id` must be animal/donor/slice).
        2. Zero intervention leakage: the scaler, Ledoit-Wolf covariance, and
           disease classifier are fitted EXCLUSIVELY on `healthy_group` vs
           `disease_group` rows at `baseline_label`.
        3. Non-specific network silencing or pathological hypersynchrony triggers
           `P_abnormal > 0` so neurotoxic suppression is penalized, never rewarded.
        """
        assert_inference_unit_table(inference_table)
        feats = list(feature_columns)
        if len(feats) < 2:
            raise ValueError("At least 2 feature_columns are required to define a multivariate rescue space")
        missing = sorted(set(feats) - set(inference_table.columns))
        if missing:
            raise ValueError(f"feature_columns missing from inference_table: {missing}")

        # 1. Strictly isolate baseline rows of healthy_group and disease_group
        base_df = inference_table.loc[
            (inference_table["analysis_label"].astype(str) == str(baseline_label))
            & (inference_table["group"].astype(str).isin({str(healthy_group), str(disease_group)}))
        ].copy()
        base_df = base_df.dropna(subset=feats).reset_index(drop=True)

        n_healthy = int((base_df["group"] == str(healthy_group)).sum())
        n_disease = int((base_df["group"] == str(disease_group)).sum())
        if n_healthy < 3 or n_disease < 3:
            raise ValueError(
                f"Disease-axis training requires >=3 baseline subjects in both {healthy_group!r} ({n_healthy}) "
                f"and {disease_group!r} ({n_disease})."
            )

        X_train = base_df[feats].to_numpy(float)
        y_train = (base_df["group"].astype(str) == str(disease_group)).astype(int).to_numpy()
        groups_train = base_df["inference_unit_id"].astype(str).to_numpy()

        def _make_elastic_logreg() -> LogisticRegression:
            import inspect

            sig = inspect.signature(LogisticRegression)
            default_pen = sig.parameters["penalty"].default
            kwargs: dict[str, Any] = {
                "solver": "saga",
                "l1_ratio": 0.5,
                "C": 1.0,
                "max_iter": 5000,
                "tol": 1e-3,
                "random_state": self.random_seed,
            }
            if default_pen == "l2":
                kwargs["penalty"] = "elasticnet"
            return LogisticRegression(**kwargs)

        # Out-of-fold baseline AUC evaluation (subject-grouped; scaler fitted strictly inside each training fold)
        n_splits = min(5, n_healthy, n_disease)
        oof_probs = np.full(len(y_train), np.nan, dtype=float)
        cv = StratifiedGroupKFold(n_splits=max(2, n_splits))
        for tr_idx, va_idx in cv.split(X_train, y_train, groups_train):
            fold_scaler = RobustScaler()
            Z_tr = fold_scaler.fit_transform(X_train[tr_idx])
            Z_va = fold_scaler.transform(X_train[va_idx])
            clf_cv = _make_elastic_logreg()
            clf_cv.fit(Z_tr, y_train[tr_idx])
            oof_probs[va_idx] = clf_cv.predict_proba(Z_va)[:, 1]

        from sklearn.metrics import roc_auc_score

        oof_auc = float(roc_auc_score(y_train, oof_probs)) if np.isfinite(oof_probs).all() else float("nan")

        # Fit frozen deployment baseline scaler, classifier & shrinkage Mahalanobis geometry on full baseline cohort
        scaler = RobustScaler()
        Z_train = scaler.fit_transform(X_train)
        clf_frozen = _make_elastic_logreg()
        clf_frozen.fit(Z_train, y_train)

        Z_healthy = Z_train[y_train == 0]
        healthy_centroid = np.mean(Z_healthy, axis=0)
        # Measure Mahalanobis distance in units of HEALTHY physiological variability
        # (fitting on pooled bimodal Healthy+Disease would inflate variance along the
        # disease axis and hide severe over-suppression past the Healthy state).
        lw = LedoitWolf().fit(Z_healthy)
        cov_reg = lw.covariance_ + 0.05 * np.eye(Z_healthy.shape[1], dtype=float)
        precision = np.linalg.pinv(cov_reg)

        def _mahal_to_healthy(Z: np.ndarray) -> np.ndarray:
            diff = Z - healthy_centroid[None, :]
            return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", diff, precision, diff)))

        # Healthy physiological bounds for abnormal-state penalty
        healthy_base_df = base_df.loc[base_df["group"] == str(healthy_group)]
        healthy_act_med = (
            float(healthy_base_df[activity_floor_column].median())
            if activity_floor_column and activity_floor_column in healthy_base_df.columns
            else None
        )
        healthy_sync_med, healthy_sync_mad = (None, None)
        if synchrony_column and synchrony_column in healthy_base_df.columns:
            s_vals = healthy_base_df[synchrony_column].dropna().to_numpy(float)
            if len(s_vals) >= 2:
                healthy_sync_med = float(np.median(s_vals))
                healthy_sync_mad = max(1e-6, float(1.4826 * np.median(np.abs(s_vals - healthy_sync_med))))

        healthy_mahal_p99 = max(3.5, float(np.quantile(_mahal_to_healthy(Z_healthy), 0.95)) * 1.5)

        # 2. Project paired (baseline_label -> post_label) trajectories
        pre_rows = (
            inference_table.loc[inference_table["analysis_label"].astype(str) == str(baseline_label)]
            .dropna(subset=feats)
            .set_index("inference_unit_id")
        )
        post_rows = (
            inference_table.loc[inference_table["analysis_label"].astype(str) == str(post_label)]
            .dropna(subset=feats)
            .set_index("inference_unit_id")
        )
        paired_ids = sorted(set(pre_rows.index) & set(post_rows.index))
        if not paired_ids:
            raise ValueError(f"No subjects carry complete features at both {baseline_label!r} and {post_label!r}")

        Z_pre = scaler.transform(pre_rows.loc[paired_ids, feats].to_numpy(float))
        Z_post = scaler.transform(post_rows.loc[paired_ids, feats].to_numpy(float))
        delta_Z = Z_post - Z_pre

        prob_pre = clf_frozen.predict_proba(Z_pre)[:, 1]
        prob_post = clf_frozen.predict_proba(Z_post)[:, 1]
        r_disease = prob_pre - prob_post

        dist_pre = _mahal_to_healthy(Z_pre)
        dist_post = _mahal_to_healthy(Z_post)
        # Scale distance improvement relative to baseline disease-to-healthy separation
        characteristic_dist = max(1.0, float(np.median(_mahal_to_healthy(Z_train[y_train == 1]))))
        r_distance = (dist_pre - dist_post) / characteristic_dist

        # Reference Ketamine rescue vector (computed on Disease + reference_rescue_arm subjects)
        arms_vec = (
            post_rows.loc[paired_ids, arm_column].astype(str).to_numpy()
            if arm_column in post_rows.columns
            else np.array(["unknown"] * len(paired_ids), dtype=object)
        )
        groups_vec = post_rows.loc[paired_ids, "group"].astype(str).to_numpy()

        ref_mask = (groups_vec == str(disease_group)) & (arms_vec == str(reference_rescue_arm)) if reference_rescue_arm else np.zeros(len(paired_ids), dtype=bool)
        if np.any(ref_mask):
            v_ket = np.mean(delta_Z[ref_mask], axis=0)
            v_ket_norm = float(np.linalg.norm(v_ket))
        else:
            # Fallback direction: vector from Disease baseline centroid to Healthy baseline centroid
            v_ket = healthy_centroid - np.mean(Z_train[y_train == 1], axis=0)
            v_ket_norm = float(np.linalg.norm(v_ket))

        r_ket = np.zeros(len(paired_ids), dtype=float)
        if v_ket_norm > 1e-9:
            norms = np.linalg.norm(delta_Z, axis=1)
            valid_n = norms > 1e-9
            raw_cos = (delta_Z[valid_n] @ v_ket) / (norms[valid_n] * v_ket_norm)
            step_ratio = norms[valid_n] / v_ket_norm
            # Fractional progress up to 1.0x reference rescue step; exponential damping for >1.25x overshoot
            mag_weight = np.minimum(1.0, step_ratio) * np.exp(-np.maximum(0.0, step_ratio - 1.25))
            r_ket[valid_n] = raw_cos * mag_weight

        # Abnormal-state / neurotoxicity penalty P_abnormal
        p_abnormal = np.zeros(len(paired_ids), dtype=float)
        abnormal_reasons: list[str] = []
        for idx, uid in enumerate(paired_ids):
            reasons_i: list[str] = []
            pen_i = 0.0
            if healthy_act_med is not None and healthy_act_med > 0 and activity_floor_column in post_rows.columns:
                post_act = float(post_rows.loc[uid, activity_floor_column])
                floor_val = silence_floor_fraction_of_healthy * healthy_act_med
                if np.isfinite(post_act) and post_act < floor_val:
                    # Log-octave silencing severity captures multiplicative collapse (e.g. 5 Hz -> 0.03 Hz)
                    octaves_below_floor = np.log2((floor_val + 0.02) / (max(0.0, post_act) + 0.02))
                    pen_i += float(np.clip(0.5 + 0.35 * octaves_below_floor, 0.0, 2.5))
                    reasons_i.append("severe_activity_silencing")
            if healthy_sync_med is not None and healthy_sync_mad is not None and synchrony_column in post_rows.columns:
                post_sync = float(post_rows.loc[uid, synchrony_column])
                sync_z = (post_sync - healthy_sync_med) / healthy_sync_mad
                if np.isfinite(sync_z) and sync_z > hypersynchrony_z_max:
                    pen_i += float(np.clip((sync_z - hypersynchrony_z_max) / hypersynchrony_z_max, 0.0, 1.5))
                    reasons_i.append("pathological_hypersynchrony")
            if dist_post[idx] > healthy_mahal_p99:
                pen_i += float(np.clip((dist_post[idx] - healthy_mahal_p99) / healthy_mahal_p99, 0.0, 1.5))
                reasons_i.append("off_manifold_excursion")
            p_abnormal[idx] = pen_i
            abnormal_reasons.append(";".join(reasons_i))

        w1, w2, w3, w4 = map(float, weights)
        raw_rescue = w1 * r_disease + w2 * r_distance + w3 * r_ket - w4 * p_abnormal

        # Assay-level calibration: Disease+Vehicle median = 0, Disease+Ketamine median = 1
        veh_mask = (groups_vec == str(disease_group)) & (arms_vec == str(vehicle_arm))
        veh_med = float(np.median(raw_rescue[veh_mask])) if np.any(veh_mask) else 0.0
        ket_med = float(np.median(raw_rescue[ref_mask])) if np.any(ref_mask) else None
        if ket_med is not None and (ket_med - veh_med) > 1e-6:
            norm_rescue = (raw_rescue - veh_med) / (ket_med - veh_med)
        else:
            norm_rescue = np.full(len(paired_ids), np.nan, dtype=float)

        scores_df = pd.DataFrame(
            {
                "inference_unit_id": paired_ids,
                "inference_unit_type": self.inference_unit_type,
                "group": groups_vec,
                arm_column: arms_vec,
                "disease_score_pre": prob_pre,
                "disease_score_post": prob_post,
                "R_disease": r_disease,
                "mahal_distance_to_healthy_pre": dist_pre,
                "mahal_distance_to_healthy_post": dist_post,
                "R_distance": r_distance,
                "R_ket_cosine": r_ket,
                "P_abnormal": p_abnormal,
                "abnormal_flags": abnormal_reasons,
                "rescue_score_raw": raw_rescue,
                "rescue_score_assay_normalized": norm_rescue,
                "claim_boundary": "exploratory_assay_score;external_cohort_and_viability_required",
            }
        )
        model_info = {
            "healthy_group": str(healthy_group),
            "disease_group": str(disease_group),
            "baseline_label": str(baseline_label),
            "post_label": str(post_label),
            "n_healthy_baseline_subjects": n_healthy,
            "n_disease_baseline_subjects": n_disease,
            "baseline_oof_roc_auc": oof_auc,
            "feature_columns": feats,
            "weights": {"w_disease": w1, "w_distance": w2, "w_ket": w3, "w_abnormal": w4},
            "reference_rescue_vector_source": (
                f"{disease_group}+{reference_rescue_arm}" if np.any(ref_mask) else "healthy_minus_disease_centroid"
            ),
            "vehicle_median_raw_score": veh_med,
            "reference_rescue_median_raw_score": ket_med,
            "oof_scaling_scope": "fold_local_train_subjects_only",
            "intervention_rows_in_disease_axis_fit": 0,
        }
        return scores_df, model_info
