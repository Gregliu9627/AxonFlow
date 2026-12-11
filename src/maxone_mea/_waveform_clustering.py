"""Internal decomposed workflow for anonymous extracellular waveform clustering (W view)."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

import numpy as np
import pandas as pd

from .clustering import (
    GateThresholds,
    PhenotypeScaler,
    add_scientific_gates,
    annotate_method_consensus,
    best_k1_null_bic,
    confidence_threshold_for_method,
    fit_partition,
    leave_one_group_out_stability,
    partition_metrics,
    partition_subsample_stability,
    robustness_selection_key,
)


def _fit_waveform_gmm_grid(
    table: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    cohorts: dict[str, pd.Series],
    fit_eligible_mask: pd.Series,
    *,
    scaler_factory: Callable[[], PhenotypeScaler],
    config: dict[str, Any],
    stability_group_column: str | None,
    covariance_types: list[str],
    max_clusters_requested: int,
    stability_repeats: int,
    random_seed: int,
    minimum_assignment_probability: float,
) -> tuple[
    list[dict[str, Any]],
    dict[str, tuple[Any, Any, np.ndarray, pd.Index, np.ndarray, list[str]]],
    dict[str, tuple[pd.Index, np.ndarray]],
]:
    """Fit the multi-feature-set / multi-cohort / multi-covariance GMM candidate grid."""
    from sklearn.mixture import GaussianMixture

    from .celltypes import (
        _minimum_cluster_size,
        _scaling_fold_transform,
        waveform_feature_weights,
    )

    diagnostics: list[dict[str, Any]] = []
    fitted_models: dict[str, tuple[Any, Any, np.ndarray, pd.Index, np.ndarray, list[str]]] = {}
    candidate_partitions: dict[str, tuple[pd.Index, np.ndarray]] = {}

    for feature_set_name, feature_names in feature_sets.items():
        finite = np.isfinite(table[feature_names].to_numpy(float)).all(axis=1)
        for cohort_name, cohort_mask in cohorts.items():
            fit_mask = cohort_mask & finite & fit_eligible_mask
            fit_indices = table.index[fit_mask]
            if cohort_name == "strict":
                minimum_for_two = 2 * _minimum_cluster_size(len(fit_indices), config)
                if len(fit_indices) < minimum_for_two:
                    continue
            if not len(fit_indices):
                continue
            scaler = scaler_factory()
            feature_weights = waveform_feature_weights(feature_set_name, feature_names, config)
            fit_raw_values = table.loc[fit_indices, feature_names].to_numpy(float)
            fit_values = scaler.fit_transform(table.loc[fit_indices, feature_names]) * feature_weights
            fit_fold_transform = _scaling_fold_transform(scaler_factory, feature_weights)
            min_size = _minimum_cluster_size(len(fit_indices), config)
            max_clusters = min(max_clusters_requested, max(1, len(fit_indices) // max(1, min_size)))
            fit_groups = (
                table.loc[fit_indices, stability_group_column].astype(str).to_numpy()
                if stability_group_column is not None
                else None
            )
            group_gate_applied = bool(fit_groups is not None and len(np.unique(fit_groups)) >= 2)
            # ``full`` is always fitted at k=1 so correlated single continua are not split by diag-only grids.
            grid_covariance_types = list(dict.fromkeys([*covariance_types, "full"]))
            gmm_reg_covar = float(config.get("gmm_reg_covar", 1e-6))
            for covariance_type in grid_covariance_types:
                component_sweep = (
                    range(1, max_clusters + 1) if covariance_type in covariance_types else range(1, 2)
                )
                for n_components in component_sweep:
                    model_id = f"gmm__{feature_set_name}__{cohort_name}__{covariance_type}__k{n_components}"
                    try:
                        model = GaussianMixture(
                            n_components=n_components,
                            covariance_type=covariance_type,
                            random_state=random_seed,
                            n_init=20,
                            reg_covar=gmm_reg_covar,
                        ).fit(fit_values)
                        raw_labels = model.predict(fit_values)
                        probabilities = np.max(model.predict_proba(fit_values), axis=1)
                        p_metrics = partition_metrics(
                            fit_values,
                            raw_labels,
                            probabilities,
                            confidence_threshold=minimum_assignment_probability,
                            groups=fit_groups,
                            expected_k=n_components,
                        )
                        stability_mean = stability_p10 = np.nan
                        stability_successes = 0
                        if n_components > 1:
                            (
                                stability_mean,
                                stability_p10,
                                stability_successes,
                            ) = partition_subsample_stability(
                                fit_values,
                                raw_labels,
                                method="gmm",
                                n_clusters=n_components,
                                repeats=stability_repeats,
                                seed=random_seed,
                                covariance_type=covariance_type,
                                min_cluster_size=min_size,
                                hdbscan_min_samples=int(
                                    config.get("hdbscan_min_samples", max(2, min_size // 2))
                                ),
                                raw_values=fit_raw_values,
                                fold_transform=fit_fold_transform,
                                gmm_reg_covar=gmm_reg_covar,
                            )
                        logo_ari = (
                            leave_one_group_out_stability(
                                fit_values,
                                raw_labels,
                                fit_groups,
                                method="gmm",
                                n_clusters=n_components,
                                seed=random_seed,
                                covariance_type=covariance_type,
                                min_cluster_size=min_size,
                                raw_values=fit_raw_values,
                                fold_transform=fit_fold_transform,
                                gmm_reg_covar=gmm_reg_covar,
                            )
                            if n_components > 1 and group_gate_applied
                            else np.nan
                        )
                        diagnostics.append(
                            {
                                "model_id": model_id,
                                "method": "gmm",
                                "feature_set": feature_set_name,
                                "fit_cohort": cohort_name,
                                "n_fit_units": len(fit_indices),
                                "n_clusters": n_components,
                                "covariance_type": covariance_type,
                                "bic": float(model.bic(fit_values)),
                                "aic": float(model.aic(fit_values)),
                                "converged": bool(model.converged_),
                                "n_iterations": int(model.n_iter_),
                                "required_minimum_cluster_size": min_size,
                                "bootstrap_ari_mean": stability_mean,
                                "bootstrap_ari_p10": stability_p10,
                                "bootstrap_successes": stability_successes,
                                "subsample_ari_mean": stability_mean,
                                "subsample_ari_p10": stability_p10,
                                "leave_one_group_out_ari": logo_ari,
                                "stability_group_column": stability_group_column,
                                "n_stability_groups": (
                                    len(np.unique(fit_groups)) if fit_groups is not None else 0
                                ),
                                "group_gate_applied": group_gate_applied,
                                **p_metrics,
                            }
                        )
                        if bool(model.converged_):
                            fitted_models[model_id] = (
                                model,
                                scaler,
                                feature_weights,
                                fit_indices,
                                raw_labels,
                                feature_names,
                            )
                            candidate_partitions[model_id] = (fit_indices, raw_labels)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        diagnostics.append(
                            {
                                "model_id": model_id,
                                "method": "gmm",
                                "feature_set": feature_set_name,
                                "fit_cohort": cohort_name,
                                "n_fit_units": len(fit_indices),
                                "n_clusters": n_components,
                                "covariance_type": covariance_type,
                                "converged": False,
                                "error": f"{type(exc).__name__}: {exc}",
                                "group_gate_applied": group_gate_applied,
                            }
                        )
    return diagnostics, fitted_models, candidate_partitions


def _build_waveform_feature_manifest(
    feature_sets: dict[str, list[str]],
    waveform_features: pd.DataFrame,
    configured_primary: str,
    primary_feature_set: str | None,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build the gain-independent waveform feature manifest."""
    from .celltypes import _feature_role, waveform_feature_weights

    interpolation_backend = (
        f"cubic_spline_{int(waveform_features.attrs.get('waveform_upsample_factor', 10))}x"
    )
    feature_manifest_rows: list[dict[str, Any]] = []
    for feature_set_name, feature_names in feature_sets.items():
        weights = waveform_feature_weights(feature_set_name, feature_names, config)
        for idx, feature_name in enumerate(feature_names):
            feature_manifest_rows.append(
                {
                    "feature_set": feature_set_name,
                    "feature_name": feature_name,
                    "feature_role": _feature_role(feature_name),
                    "gain_independent": True,
                    "interpolation_backend": interpolation_backend,
                    "raw_amplitude_excluded": True,
                    "configured_primary": feature_set_name == configured_primary,
                    "selected_primary_feature_set": (feature_set_name == primary_feature_set),
                    "block_weight": float(weights[idx]),
                }
            )
    return pd.DataFrame(feature_manifest_rows)


def _build_insufficient_units_waveform_result(
    table: pd.DataFrame,
    diagnostic_table: pd.DataFrame,
    feature_manifest: pd.DataFrame,
    pca_explained_variance: pd.DataFrame,
    *,
    selected_feature_set: str,
    selected_features: list[str],
    assignment_mask: pd.Series,
    stability_group_column: str | None,
    stability_columns_skipped: list[str],
    config: dict[str, Any],
):
    """Build a schema-complete K1_not_fitted WaveformClusteringResult when no k=1 GMM converged."""
    from .celltypes import (
        WAVEFORM_PHENOTYPE_INTERPRETATION,
        WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT,
        WaveformClusteringResult,
        _modality_selection_summary_fields,
        waveform_feature_modality_diagnostics,
    )

    valid_assignment = assignment_mask & np.isfinite(table[selected_features].to_numpy(float)).all(axis=1)
    synthetic_model_id = f"gmm__{selected_feature_set}__all_curated__full__k1_insufficient"
    synthetic = pd.DataFrame(
        [
            {
                "model_id": synthetic_model_id,
                "method": "gmm",
                "feature_set": selected_feature_set,
                "fit_cohort": "all_curated",
                "n_fit_units": int(valid_assignment.sum()),
                "n_clusters": 1,
                "covariance_type": "full",
                "converged": False,
                "selected_primary": True,
                "accepted": False,
                "selection_reason": "insufficient_units_for_waveform_clustering",
            }
        ]
    )
    diagnostic_table = pd.concat([diagnostic_table, synthetic], ignore_index=True)
    table["waveform_cluster"] = pd.NA
    table["waveform_cluster_model"] = pd.NA
    table["waveform_cluster_probability"] = np.nan
    table["waveform_cluster_assignment_status"] = "not_in_assignment_tier"
    table["waveform_cluster_model_id"] = synthetic_model_id
    table.loc[valid_assignment, "waveform_cluster"] = "waveform_unresolved_insufficient_units"
    table.loc[valid_assignment, "waveform_cluster_model"] = "K1_not_fitted"
    table.loc[valid_assignment, "waveform_cluster_assignment_status"] = "insufficient_units_for_clustering"
    invalid_assignment = assignment_mask & ~valid_assignment
    table.loc[invalid_assignment, "waveform_cluster"] = "waveform_invalid"
    table.loc[invalid_assignment, "waveform_cluster_model"] = "not_fitted"
    table.loc[invalid_assignment, "waveform_cluster_assignment_status"] = "invalid_morphology_not_clustered"
    table["waveform_phenotype_interpretation"] = WAVEFORM_PHENOTYPE_INTERPRETATION
    table["waveform_phenotype_interpretation_short"] = WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT

    modality_diagnostics = waveform_feature_modality_diagnostics(
        table.loc[valid_assignment],
        selected_features,
        feature_set_name=selected_feature_set,
        fit_cohort="all_curated",
        model_id=synthetic_model_id,
        config=config,
    )
    selection_summary = pd.DataFrame(
        [
            {
                "outcome": "insufficient_units",
                "selection_reason": "insufficient_units_for_waveform_clustering",
                "selected_model_id": synthetic_model_id,
                "selected_method": "none",
                "selected_k": 1,
                "selected_feature_set": selected_feature_set,
                "selected_fit_cohort": "all_curated",
                "stability_group_column": stability_group_column,
                "stability_group_column_skipped_missing_values": ";".join(stability_columns_skipped),
                "gate_statistics_scope": "in_sample_grid_maximum",
                "n_candidates_evaluated": int(len(diagnostic_table)),
                **_modality_selection_summary_fields(modality_diagnostics, config),
            }
        ]
    )
    return WaveformClusteringResult(
        assignments=table,
        centers=pd.DataFrame(),
        model_diagnostics=diagnostic_table,
        sensitivity_assignments=pd.DataFrame(
            columns=[
                "model_id",
                "unit_id",
                "waveform_cluster",
                "assignment_probability",
                "waveform_phenotype_interpretation",
                "waveform_phenotype_interpretation_short",
            ]
        ),
        feature_manifest=feature_manifest,
        pca_explained_variance=pca_explained_variance,
        selection_summary=selection_summary,
        feature_modality_diagnostics=modality_diagnostics,
    )


def _benchmark_null_and_fit_consensus_partners(
    table: pd.DataFrame,
    diagnostic_table: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    cohorts: dict[str, pd.Series],
    fit_eligible_mask: pd.Series,
    candidate_partitions: dict[str, tuple[pd.Index, np.ndarray]],
    *,
    primary_feature_set: str,
    primary_fit_cohort: str,
    scaler_factory: Callable[[], PhenotypeScaler],
    gate_thresholds: GateThresholds,
    covariance_types: list[str],
    max_clusters_requested: int,
    stability_repeats: int,
    random_seed: int,
    minimum_assignment_probability: float,
    minimum_silhouette: float,
    stability_group_column: str | None,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Benchmark cross-family k=1 null BICs, apply gates, and fit K-means/Ward/HDBSCAN consensus partners."""
    from .celltypes import (
        _canonicalize_labels,
        _minimum_cluster_size,
        _scaling_fold_transform,
        waveform_feature_weights,
    )

    best_features = feature_sets[primary_feature_set]
    finite_primary = np.isfinite(table[best_features].to_numpy(float)).all(axis=1)
    alt_mask = cohorts[primary_fit_cohort] & finite_primary & fit_eligible_mask
    alt_indices = table.index[alt_mask]
    alt_scaler = scaler_factory()
    alt_weights = waveform_feature_weights(primary_feature_set, best_features, config)
    alt_raw_values = table.loc[alt_indices, best_features].to_numpy(float)
    alt_values = alt_scaler.fit_transform(table.loc[alt_indices, best_features]) * alt_weights
    alt_fold_transform = _scaling_fold_transform(scaler_factory, alt_weights)

    diagnostic_table["bic_improvement_vs_k1"] = np.nan
    diagnostic_table["null_bic"] = np.nan
    diagnostic_table["null_bic_covariance_type"] = pd.NA
    gmm_reg = float(config.get("gmm_reg_covar", 1e-6))
    for (fset_name, cohort_name), grp_idx in diagnostic_table.groupby(
        ["feature_set", "fit_cohort"], sort=False, observed=True
    ).groups.items():
        if fset_name == primary_feature_set and cohort_name == primary_fit_cohort:
            mat = alt_values
        else:
            f_cols = feature_sets.get(str(fset_name))
            c_mask = cohorts.get(str(cohort_name))
            if not f_cols or c_mask is None:
                continue
            finite_m = np.isfinite(table[f_cols].to_numpy(float)).all(axis=1)
            sub_idx = table.index[c_mask & finite_m & fit_eligible_mask]
            if len(sub_idx) < 2:
                continue
            sub_weights = waveform_feature_weights(str(fset_name), f_cols, config)
            mat = scaler_factory().fit_transform(table.loc[sub_idx, f_cols]) * sub_weights
        n_bic, n_fam, _ = best_k1_null_bic(
            mat, covariance_types=covariance_types, seed=random_seed, gmm_reg_covar=gmm_reg, gmm_n_init=20
        )
        if np.isfinite(n_bic):
            sub_target = (
                diagnostic_table.index.isin(grp_idx)
                & diagnostic_table["method"].eq("gmm")
                & diagnostic_table["bic"].notna()
            )
            diagnostic_table.loc[sub_target, "bic_improvement_vs_k1"] = (
                n_bic - diagnostic_table.loc[sub_target, "bic"]
            )
            diagnostic_table.loc[sub_target, "null_bic"] = n_bic
            diagnostic_table.loc[sub_target, "null_bic_covariance_type"] = n_fam

    diagnostic_table = add_scientific_gates(diagnostic_table, gate_thresholds)
    min_size = _minimum_cluster_size(len(alt_indices), config)
    max_alt_k = min(max_clusters_requested, max(1, len(alt_indices) // max(1, min_size)))
    alt_groups = (
        table.loc[alt_indices, stability_group_column].astype(str).to_numpy()
        if stability_group_column is not None
        else None
    )
    alt_group_gate = bool(alt_groups is not None and len(np.unique(alt_groups)) >= 2)
    hdbscan_min_samples = int(config.get("hdbscan_min_samples", max(2, min_size // 2)))

    alternative_rows: list[dict[str, Any]] = []
    sensitivity_parts: list[pd.DataFrame] = []

    alt_specs: list[tuple[str, int | None, int, str]] = [
        (method, k, min_size, f"{method}__{primary_feature_set}__{primary_fit_cohort}__k{k}")
        for method in ("kmeans", "ward")
        for k in range(2, max_alt_k + 1)
    ]
    if bool(config.get("run_hdbscan", True)) and len(alt_indices) >= 2 * min_size:
        for density_min_size in sorted({min_size, max(min_size + 1, 2 * min_size)}):
            alt_specs.append(
                (
                    "hdbscan",
                    None,
                    density_min_size,
                    f"hdbscan__{primary_feature_set}__{primary_fit_cohort}__min{density_min_size}",
                )
            )

    for method, n_clusters_arg, req_min_size, model_id in alt_specs:
        labels, confidence = fit_partition(
            alt_values,
            method=method,
            n_clusters=n_clusters_arg,
            seed=random_seed,
            min_cluster_size=req_min_size,
            hdbscan_min_samples=hdbscan_min_samples,
        )
        stability_mean, stability_p10, stability_successes = partition_subsample_stability(
            alt_values,
            labels,
            method=method,
            n_clusters=n_clusters_arg,
            repeats=stability_repeats,
            seed=random_seed,
            min_cluster_size=req_min_size,
            hdbscan_min_samples=hdbscan_min_samples,
            raw_values=alt_raw_values,
            fold_transform=alt_fold_transform,
        )
        logo_ari = (
            leave_one_group_out_stability(
                alt_values,
                labels,
                alt_groups,
                method=method,
                n_clusters=n_clusters_arg,
                seed=random_seed,
                min_cluster_size=req_min_size,
                hdbscan_min_samples=hdbscan_min_samples,
                raw_values=alt_raw_values,
                fold_transform=alt_fold_transform,
            )
            if alt_group_gate
            else np.nan
        )
        realized_k = int(len(np.unique(labels[labels >= 0]))) if method == "hdbscan" else int(n_clusters_arg or 0)
        conf_thresh = (
            minimum_assignment_probability
            if method == "hdbscan"
            else confidence_threshold_for_method(
                method,
                minimum_assignment_probability=minimum_assignment_probability,
                minimum_silhouette=minimum_silhouette,
            )
        )
        alternative_rows.append(
            {
                "model_id": model_id,
                "method": method,
                "feature_set": primary_feature_set,
                "fit_cohort": primary_fit_cohort,
                "n_fit_units": len(alt_indices),
                "n_clusters": realized_k,
                "covariance_type": pd.NA,
                "bic": np.nan,
                "aic": np.nan,
                "bic_improvement_vs_k1": np.nan,
                "converged": True,
                "required_minimum_cluster_size": req_min_size,
                "bootstrap_ari_mean": stability_mean,
                "bootstrap_ari_p10": stability_p10,
                "bootstrap_successes": stability_successes,
                "subsample_ari_mean": stability_mean,
                "subsample_ari_p10": stability_p10,
                "leave_one_group_out_ari": logo_ari,
                "stability_group_column": stability_group_column,
                "n_stability_groups": (len(np.unique(alt_groups)) if alt_groups is not None else 0),
                "group_gate_applied": alt_group_gate,
                **partition_metrics(
                    alt_values,
                    labels,
                    confidence,
                    confidence_threshold=conf_thresh,
                    groups=alt_groups,
                    expected_k=n_clusters_arg,
                ),
            }
        )
        candidate_partitions[model_id] = (alt_indices, labels)
        canonical, _ = _canonicalize_labels(labels, table.loc[alt_indices])
        sensitivity_parts.append(
            pd.DataFrame(
                {
                    "model_id": model_id,
                    "unit_id": table.loc[alt_indices, "unit_id"].to_numpy(),
                    "waveform_cluster": canonical,
                    "assignment_probability": confidence,
                }
            )
        )

    if alternative_rows:
        alternatives = add_scientific_gates(pd.DataFrame(alternative_rows), gate_thresholds)
        diagnostic_table = pd.concat([diagnostic_table, alternatives], ignore_index=True, sort=False)

    diagnostic_table = annotate_method_consensus(
        diagnostic_table,
        candidate_partitions,
        gate_thresholds,
        eligible_mask=(
            diagnostic_table["feature_set"].eq(primary_feature_set)
            & diagnostic_table["fit_cohort"].eq(primary_fit_cohort)
        ),
    )
    return diagnostic_table, sensitivity_parts


def _select_primary_waveform_gmm(
    diagnostic_table: pd.DataFrame,
    *,
    primary_feature_set: str,
    primary_fit_cohort: str,
    gate_thresholds: GateThresholds,
    require_method_consensus: bool,
) -> tuple[pd.Series, str, str]:
    """Select the primary accepted multi-cluster GMM or fall back to the k=1 null continuum."""
    primary_grid = (
        diagnostic_table["method"].eq("gmm")
        & diagnostic_table["feature_set"].eq(primary_feature_set)
        & diagnostic_table["fit_cohort"].eq(primary_fit_cohort)
        & diagnostic_table["converged"].fillna(False)
    )
    accepted_primary = diagnostic_table.loc[
        primary_grid & diagnostic_table["n_clusters"].gt(1) & diagnostic_table["accepted"].fillna(False)
    ].copy()

    if accepted_primary.empty:
        null_candidates = diagnostic_table.loc[
            primary_grid & diagnostic_table["n_clusters"].eq(1)
        ].sort_values(["bic", "covariance_type"])
        best_row = null_candidates.iloc[0]
        gated_multi = diagnostic_table.loc[
            primary_grid
            & diagnostic_table["n_clusters"].gt(1)
            & diagnostic_table["accepted_without_method_consensus"].fillna(False)
        ]
        if not gated_multi.empty and require_method_consensus:
            partner_scored = (
                gated_multi["consensus_partner_status"]
                .eq("independent_partner_agreement_scored")
                .fillna(False)
                if "consensus_partner_status" in gated_multi
                else pd.Series(False, index=gated_multi.index)
            )
            selection_reason = (
                "single_waveform_continuum_independent_method_disagreement"
                if partner_scored.any()
                else "single_waveform_continuum_no_qualified_independent_method_partner"
            )
        else:
            selection_reason = "single_waveform_continuum_no_multicluster_candidate_passed_all_gates"
        return best_row, selection_reason, "single_waveform_continuum"

    best_index = max(
        accepted_primary.index,
        key=lambda index: robustness_selection_key(accepted_primary.loc[index], gate_thresholds),
    )
    return (
        diagnostic_table.loc[best_index],
        "multicluster_gmm_passed_all_gates_and_independent_method_consensus",
        "stable_multicluster_waveform_phenotype",
    )


def _assign_waveform_clusters_and_build_result(
    table: pd.DataFrame,
    diagnostic_table: pd.DataFrame,
    fitted_models: dict[str, tuple[Any, Any, np.ndarray, pd.Index, np.ndarray, list[str]]],
    sensitivity_parts: list[pd.DataFrame],
    feature_manifest: pd.DataFrame,
    pca_explained_variance: pd.DataFrame,
    *,
    best_row: pd.Series,
    selection_reason: str,
    selection_outcome: str,
    primary_feature_set: str,
    primary_fit_cohort: str,
    assignment_mask: pd.Series,
    stability_group_column: str | None,
    stability_columns_skipped: list[str],
    minimum_assignment_probability: float,
    minimum_silhouette: float,
    minimum_bic_improvement: float,
    minimum_subsample_ari: float,
    minimum_group_stability_ari: float,
    minimum_method_agreement_ari: float,
    require_method_consensus: bool,
    config: dict[str, Any],
):
    """Assign final waveform clusters, cluster centers, sensitivity tables, and selection summary."""
    from .celltypes import (
        WAVEFORM_PHENOTYPE_INTERPRETATION,
        WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT,
        WaveformClusteringResult,
        _canonicalize_labels,
        _modality_selection_summary_fields,
        waveform_feature_modality_diagnostics,
    )

    best_model_id = str(best_row["model_id"])
    (
        best_model,
        best_scaler,
        best_weights,
        best_fit_indices,
        best_fit_labels,
        best_features,
    ) = fitted_models[best_model_id]
    selected_k = int(best_row["n_clusters"])
    diagnostic_table["selected_primary"] = diagnostic_table["model_id"].eq(best_model_id)
    diagnostic_table["selection_reason"] = selection_reason
    diagnostic_table["delta_bic_within_primary_grid"] = np.nan
    same_grid = (
        diagnostic_table["method"].eq("gmm")
        & diagnostic_table["feature_set"].eq(primary_feature_set)
        & diagnostic_table["fit_cohort"].eq(primary_fit_cohort)
        & diagnostic_table["bic"].notna()
    )
    diagnostic_table.loc[same_grid, "delta_bic_within_primary_grid"] = (
        diagnostic_table.loc[same_grid, "bic"] - float(best_row["bic"])
    )

    valid_assignment = assignment_mask & np.isfinite(table[best_features].to_numpy(float)).all(axis=1)
    valid_indices = table.index[valid_assignment]
    valid_values = best_scaler.transform(table.loc[valid_indices, best_features]) * best_weights
    raw_all = best_model.predict(valid_values)
    probabilities = np.max(best_model.predict_proba(valid_values), axis=1)
    _, mapping = _canonicalize_labels(best_fit_labels, table.loc[best_fit_indices])
    canonical_all = np.array([mapping.get(int(label), "waveform_unmapped") for label in raw_all])

    table["waveform_cluster"] = pd.NA
    table["waveform_cluster_model"] = pd.NA
    table["waveform_cluster_probability"] = np.nan
    table["waveform_cluster_assignment_status"] = "not_in_assignment_tier"
    table["waveform_cluster_model_id"] = best_model_id
    if selected_k == 1:
        table.loc[valid_indices, "waveform_cluster_model"] = "K1_null"
        table.loc[valid_indices, "waveform_cluster"] = "single_waveform_continuum"
        table.loc[valid_indices, "waveform_cluster_probability"] = 1.0
        table.loc[valid_indices, "waveform_cluster_assignment_status"] = "single_waveform_continuum"
    else:
        table.loc[valid_indices, "waveform_cluster_model"] = canonical_all
        table.loc[valid_indices, "waveform_cluster"] = canonical_all
        table.loc[valid_indices, "waveform_cluster_probability"] = probabilities
        confident = probabilities >= minimum_assignment_probability
        table.loc[valid_indices, "waveform_cluster_assignment_status"] = np.where(
            confident, "assigned", "ambiguous"
        )
        table.loc[valid_indices[~confident], "waveform_cluster"] = "waveform_ambiguous"

    invalid_assignment = assignment_mask & ~valid_assignment
    pca_feature_names = [name for name in best_features if name.startswith("waveform_pc")]
    if pca_feature_names:
        morphology_names = [name for name in best_features if not name.startswith("waveform_pc")]
        morphology_ok = (
            np.isfinite(table[morphology_names].to_numpy(float)).all(axis=1)
            if morphology_names
            else pd.Series(True, index=table.index).to_numpy()
        )
        missing_pca = (
            invalid_assignment
            & morphology_ok
            & ~np.isfinite(table[pca_feature_names].to_numpy(float)).all(axis=1)
        )
        table.loc[missing_pca, "waveform_cluster"] = "waveform_missing_template_pca"
        table.loc[missing_pca, "waveform_cluster_model"] = "not_fitted"
        table.loc[missing_pca, "waveform_cluster_assignment_status"] = "missing_template_pca_not_clustered"
        invalid_assignment = invalid_assignment & ~missing_pca
    table.loc[invalid_assignment, "waveform_cluster"] = "waveform_invalid"
    table.loc[invalid_assignment, "waveform_cluster_model"] = "not_fitted"
    table.loc[invalid_assignment, "waveform_cluster_assignment_status"] = "invalid_morphology_not_clustered"
    table["waveform_phenotype_interpretation"] = WAVEFORM_PHENOTYPE_INTERPRETATION
    table["waveform_phenotype_interpretation_short"] = WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT

    center_rows: list[dict[str, Any]] = []
    center_labels = ["single_waveform_continuum"] if selected_k == 1 else sorted(set(canonical_all))
    for canonical_label in center_labels:
        members = (
            table.loc[valid_indices]
            if selected_k == 1
            else table.loc[
                valid_indices[table.loc[valid_indices, "waveform_cluster_model"].eq(canonical_label)]
            ]
        )
        center_rows.append(
            {
                "waveform_cluster": canonical_label,
                "n_units": len(members),
                "n_strict": int((members["quality_tier"] == "SUA_strict").sum()),
                "n_lenient": int((members["quality_tier"] == "SUA_lenient").sum()),
                "n_ambiguous": int(members["waveform_cluster_assignment_status"].eq("ambiguous").sum()),
                **{f"median_{name}": float(members[name].median()) for name in best_features},
                "interpretation": (
                    "single_continuum_null" if selected_k == 1 else "anonymous_extracellular_waveform_phenotype"
                ),
                "canonical_order": "median_interpolated_trough_to_peak_then_half_width_narrow_to_broad",
                "model_id": best_model_id,
            }
        )

    for model_id, (model, scaler, weights, fit_indices, _, feature_names) in fitted_models.items():
        model_values = scaler.transform(table.loc[fit_indices, feature_names]) * weights
        raw = model.predict(model_values)
        canonical, _ = _canonicalize_labels(raw, table.loc[fit_indices])
        if int(model.n_components) == 1:
            canonical[:] = "single_waveform_continuum"
        sensitivity_parts.append(
            pd.DataFrame(
                {
                    "model_id": model_id,
                    "unit_id": table.loc[fit_indices, "unit_id"].to_numpy(),
                    "waveform_cluster": canonical,
                    "assignment_probability": np.max(model.predict_proba(model_values), axis=1),
                }
            )
        )

    sensitivity = (
        pd.concat(sensitivity_parts, ignore_index=True)
        if sensitivity_parts
        else pd.DataFrame(
            columns=[
                "model_id",
                "unit_id",
                "waveform_cluster",
                "assignment_probability",
                "waveform_phenotype_interpretation",
                "waveform_phenotype_interpretation_short",
            ]
        )
    )
    sensitivity["waveform_phenotype_interpretation"] = WAVEFORM_PHENOTYPE_INTERPRETATION
    sensitivity["waveform_phenotype_interpretation_short"] = WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT

    modality_diagnostics = waveform_feature_modality_diagnostics(
        table.loc[best_fit_indices],
        best_features,
        feature_set_name=primary_feature_set,
        fit_cohort=primary_fit_cohort,
        model_id=best_model_id,
        config=config,
    )
    selection_summary = pd.DataFrame(
        [
            {
                "outcome": selection_outcome,
                "selection_reason": selection_reason,
                "selected_model_id": best_model_id,
                "selected_method": "gmm",
                "selected_k": selected_k,
                "selected_feature_set": primary_feature_set,
                "selected_fit_cohort": primary_fit_cohort,
                "n_fit_units": int(best_row["n_fit_units"]),
                "stability_group_column": stability_group_column,
                "stability_group_column_skipped_missing_values": ";".join(stability_columns_skipped),
                "gate_statistics_scope": "in_sample_grid_maximum",
                "n_candidates_evaluated": int(len(diagnostic_table)),
                "group_gate_applied": bool(best_row.get("group_gate_applied", False)),
                "silhouette": float(best_row.get("silhouette", np.nan)),
                "bic_improvement_vs_k1": float(best_row.get("bic_improvement_vs_k1", np.nan)),
                "subsample_ari_mean": float(best_row.get("subsample_ari_mean", np.nan)),
                "leave_one_group_out_ari": float(best_row.get("leave_one_group_out_ari", np.nan)),
                "method_agreement_ari": float(best_row.get("method_agreement_ari", np.nan)),
                "minimum_silhouette_required": minimum_silhouette,
                "minimum_bic_improvement_required": minimum_bic_improvement,
                "minimum_subsample_ari_required": minimum_subsample_ari,
                "minimum_leave_one_group_out_ari_required": minimum_group_stability_ari,
                "minimum_method_agreement_ari_required": minimum_method_agreement_ari,
                "method_consensus_required": require_method_consensus,
                **_modality_selection_summary_fields(modality_diagnostics, config),
            }
        ]
    )
    return WaveformClusteringResult(
        assignments=table,
        centers=pd.DataFrame(center_rows),
        model_diagnostics=diagnostic_table,
        sensitivity_assignments=sensitivity,
        feature_manifest=feature_manifest,
        pca_explained_variance=pca_explained_variance,
        selection_summary=selection_summary,
        feature_modality_diagnostics=modality_diagnostics,
    )


def cluster_waveform_features_detailed_impl(
    waveform_features: pd.DataFrame,
    quality_metrics: pd.DataFrame,
    config: dict[str, Any],
):
    """Fit anonymous waveform phenotypes with an explicit one-cluster null."""
    from .celltypes import (
        _feature_sets,
        _resolve_stability_group_column,
        waveform_assignment_mask,
        waveform_eligible_mask,
        waveform_fit_cohorts,
    )

    pca_explained_variance = waveform_features.attrs.get(
        "waveform_pca_explained_variance",
        pd.DataFrame(
            columns=["component", "explained_variance_fraction", "selected_for_default_clustering"]
        ),
    )
    quality_columns = [
        column
        for column in ("unit_id", "quality_tier", "quality_tier_enhanced", "duplicate_candidate_exclude")
        if column in quality_metrics.columns
    ]
    wf_work = waveform_features.copy()
    qm_work = quality_metrics[quality_columns].copy()
    wf_work["unit_id"] = wf_work["unit_id"].astype(str)
    qm_work["unit_id"] = qm_work["unit_id"].astype(str)
    merge_keys = ["unit_id"]
    if "recording_id" in wf_work.columns and "recording_id" in quality_metrics.columns:
        qm_work["recording_id"] = quality_metrics["recording_id"].astype(str)
        wf_work["recording_id"] = wf_work["recording_id"].astype(str)
        merge_keys = ["recording_id", "unit_id"]
    overlap_q_cols = [c for c in quality_columns if c not in merge_keys and c in wf_work.columns]
    if overlap_q_cols:
        wf_work = wf_work.drop(columns=overlap_q_cols)
    table = wf_work.merge(
        qm_work, on=merge_keys, how="left", validate="one_to_one"
    )
    table["unit_id"] = table["unit_id"].astype(str)
    fit_eligible_mask = waveform_eligible_mask(table, config)
    assignment_mask = waveform_assignment_mask(table, config)

    feature_sets = _feature_sets(table, config)
    if not feature_sets:
        raise ValueError("No configured waveform feature set is available")
    scaler_factory = partial(PhenotypeScaler, str(config.get("scaler", "robust")).lower())
    random_seed = int(config.get("random_seed", 0))
    max_clusters_requested = int(config.get("max_clusters", 6))
    covariance_types = [
        str(value) for value in config.get("gmm_covariance_types", ["full", "tied", "diag", "spherical"])
    ]
    stability_repeats = int(config.get("bootstrap_repeats", 100))
    minimum_assignment_probability = float(config.get("minimum_assignment_probability", 0.80))
    minimum_silhouette = float(config.get("minimum_silhouette", 0.25))
    minimum_bic_improvement = float(config.get("minimum_bic_improvement_vs_k1", 10.0))
    minimum_subsample_ari = float(config.get("minimum_subsample_ari", 0.80))
    minimum_group_stability_ari = float(config.get("minimum_leave_one_group_out_ari", 0.75))
    minimum_method_agreement_ari = float(config.get("minimum_method_agreement_ari", 0.75))
    require_method_consensus = bool(config.get("require_method_consensus", True))
    gate_thresholds = GateThresholds.from_config(config)

    stability_group_column, stability_columns_skipped = _resolve_stability_group_column(
        table.loc[fit_eligible_mask], config
    )
    cohorts = waveform_fit_cohorts(table, config)

    configured_primary = str(config.get("primary_feature_set", next(iter(feature_sets))))
    primary_feature_order = list(
        dict.fromkeys(
            name
            for name in [
                configured_primary,
                *[str(value) for value in config.get("primary_feature_set_fallbacks", [])],
                *feature_sets,
            ]
            if name in feature_sets
        )
    )

    diagnostics, fitted_models, candidate_partitions = _fit_waveform_gmm_grid(
        table,
        feature_sets,
        cohorts,
        fit_eligible_mask,
        scaler_factory=scaler_factory,
        config=config,
        stability_group_column=stability_group_column,
        covariance_types=covariance_types,
        max_clusters_requested=max_clusters_requested,
        stability_repeats=stability_repeats,
        random_seed=random_seed,
        minimum_assignment_probability=minimum_assignment_probability,
    )
    diagnostic_table = pd.DataFrame(diagnostics)

    primary_feature_set: str | None = None
    primary_fit_cohort: str | None = None
    if not diagnostic_table.empty:
        for cohort_name in ("strict", "all_curated", "high_confidence"):
            for feature_set_name in primary_feature_order:
                available = diagnostic_table.loc[
                    diagnostic_table["method"].eq("gmm")
                    & diagnostic_table["feature_set"].eq(feature_set_name)
                    & diagnostic_table["fit_cohort"].eq(cohort_name)
                    & diagnostic_table["converged"].fillna(False)
                    & diagnostic_table["n_clusters"].eq(1)
                ]
                if not available.empty:
                    primary_feature_set = feature_set_name
                    primary_fit_cohort = cohort_name
                    break
            if primary_feature_set is not None:
                break

    feature_manifest = _build_waveform_feature_manifest(
        feature_sets, waveform_features, configured_primary, primary_feature_set, config
    )
    if primary_feature_set is None or primary_fit_cohort is None:
        selected_feature_set = primary_feature_order[0]
        return _build_insufficient_units_waveform_result(
            table,
            diagnostic_table,
            feature_manifest,
            pca_explained_variance,
            selected_feature_set=selected_feature_set,
            selected_features=feature_sets[selected_feature_set],
            assignment_mask=assignment_mask,
            stability_group_column=stability_group_column,
            stability_columns_skipped=stability_columns_skipped,
            config=config,
        )

    diagnostic_table, sensitivity_parts = _benchmark_null_and_fit_consensus_partners(
        table,
        diagnostic_table,
        feature_sets,
        cohorts,
        fit_eligible_mask,
        candidate_partitions,
        primary_feature_set=primary_feature_set,
        primary_fit_cohort=primary_fit_cohort,
        scaler_factory=scaler_factory,
        gate_thresholds=gate_thresholds,
        covariance_types=covariance_types,
        max_clusters_requested=max_clusters_requested,
        stability_repeats=stability_repeats,
        random_seed=random_seed,
        minimum_assignment_probability=minimum_assignment_probability,
        minimum_silhouette=minimum_silhouette,
        stability_group_column=stability_group_column,
        config=config,
    )
    best_row, selection_reason, selection_outcome = _select_primary_waveform_gmm(
        diagnostic_table,
        primary_feature_set=primary_feature_set,
        primary_fit_cohort=primary_fit_cohort,
        gate_thresholds=gate_thresholds,
        require_method_consensus=require_method_consensus,
    )
    return _assign_waveform_clusters_and_build_result(
        table,
        diagnostic_table,
        fitted_models,
        sensitivity_parts,
        feature_manifest,
        pca_explained_variance,
        best_row=best_row,
        selection_reason=selection_reason,
        selection_outcome=selection_outcome,
        primary_feature_set=primary_feature_set,
        primary_fit_cohort=primary_fit_cohort,
        assignment_mask=assignment_mask,
        stability_group_column=stability_group_column,
        stability_columns_skipped=stability_columns_skipped,
        minimum_assignment_probability=minimum_assignment_probability,
        minimum_silhouette=minimum_silhouette,
        minimum_bic_improvement=minimum_bic_improvement,
        minimum_subsample_ari=minimum_subsample_ari,
        minimum_group_stability_ari=minimum_group_stability_ari,
        minimum_method_agreement_ari=minimum_method_agreement_ari,
        require_method_consensus=require_method_consensus,
        config=config,
    )
