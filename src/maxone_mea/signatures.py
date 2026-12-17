from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from .cluster_downstream import accepted_class_label as _class_is_accepted
from .contracts import validate_analysis_contracts
from .group import require_complete_event_grid


KEY_COLUMNS = ("recording_id", "event_id")
IDENTIFIER_COLUMNS = {
    "recording_id",
    "event_id",
    "condition",
    "analysis_label",
    "experimental_unit_id",
    "subject_id",
    "group",
    "treatment_arm",
    "inference_unit_id",
    "inference_unit_type",
}


@dataclass(frozen=True)
class PhenotypeTables:
    recording_level: pd.DataFrame
    experimental_unit_level: pd.DataFrame
    inference_unit_level: pd.DataFrame
    feature_catalog: pd.DataFrame
    diagnostics: pd.DataFrame


@dataclass(frozen=True)
class DiseaseSignatureResult:
    model_artifact: dict[str, Any]
    cv_predictions: pd.DataFrame
    model_performance: pd.DataFrame
    coefficients: pd.DataFrame
    sample_scores: pd.DataFrame
    intervention_scores: pd.DataFrame


def _bh_adjust(values: pd.Series) -> pd.Series:
    adjusted = pd.Series(np.nan, index=values.index, dtype=float)
    finite = values.dropna().sort_values()
    if finite.empty:
        return adjusted
    ranks = np.arange(1, len(finite) + 1)
    raw = finite.to_numpy(float) * len(finite) / ranks
    monotonic = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted.loc[finite.index] = np.clip(monotonic, 0.0, 1.0)
    return adjusted


def _as_tables(value: Iterable[pd.DataFrame] | None) -> pd.DataFrame:
    tables = [table.copy() for table in (value or []) if table is not None]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _gini(values: pd.Series) -> float:
    finite = np.asarray(values.dropna(), dtype=float)
    if not len(finite):
        return np.nan
    finite = finite - min(0.0, float(np.min(finite)))
    if np.allclose(finite, 0.0):
        return 0.0
    ordered = np.sort(finite)
    n = len(ordered)
    return float(
        (2.0 * np.sum(np.arange(1, n + 1) * ordered) / (n * np.sum(ordered)))
        - (n + 1) / n
    )


def _observable_active_fraction(values: pd.Series) -> float:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    return float(np.mean(arr > 0.0)) if arr.size > 0 else float("nan")


def _distribution_summary(
    table: pd.DataFrame,
    *,
    value_columns: Iterable[str],
    prefix: str,
    include_gini: Iterable[str] = (),
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    values = [
        column
        for column in value_columns
        if column in table and pd.api.types.is_numeric_dtype(table[column])
    ]
    if not values:
        return table[list(KEY_COLUMNS)].drop_duplicates(), []
    grouped = table.groupby(list(KEY_COLUMNS), observed=True, dropna=False)
    output = table[list(KEY_COLUMNS)].drop_duplicates().reset_index(drop=True)
    catalog: list[dict[str, Any]] = []
    gini_columns = set(include_gini)
    statistics: list[tuple[str, Any]] = [
        ("mean", "mean"),
        ("median", "median"),
        ("sd", "std"),
        ("q10", lambda series: series.quantile(0.10)),
        ("q90", lambda series: series.quantile(0.90)),
    ]
    for column in values:
        for statistic_name, statistic in statistics:
            feature = f"{prefix}_{column}_{statistic_name}"
            current = grouped[column].agg(statistic).rename(feature).reset_index()
            output = output.merge(
                current, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
            )
            catalog.append(
                {
                    "feature": feature,
                    "source": prefix,
                    "source_column": column,
                    "statistic": statistic_name,
                    "recommended_for_model": True,
                    "role": "biological_endpoint",
                }
            )
        if column in gini_columns:
            feature = f"{prefix}_{column}_gini"
            current = grouped[column].agg(_gini).rename(feature).reset_index()
            output = output.merge(
                current, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
            )
            catalog.append(
                {
                    "feature": feature,
                    "source": prefix,
                    "source_column": column,
                    "statistic": "gini",
                    "recommended_for_model": True,
                    "role": "biological_endpoint",
                }
            )
    return output, catalog


def _require_unique_event_rows(table: pd.DataFrame, name: str) -> None:
    if table.duplicated(list(KEY_COLUMNS)).any():
        duplicated = (
            table.loc[table.duplicated(list(KEY_COLUMNS), keep=False), list(KEY_COLUMNS)]
            .drop_duplicates()
            .head(10)
        )
        raise ValueError(
            f"{name} has duplicate recording/event rows: "
            f"{duplicated.to_dict(orient='records')}"
        )


def _aggregate_unit_features(
    table: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    events: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    required = {*KEY_COLUMNS, "unit_id", "n_spikes", "firing_rate_hz"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"unit feature table is missing: {missing}")
    if table.duplicated([*KEY_COLUMNS, "unit_id"]).any():
        raise ValueError("unit feature table has duplicate recording/event/unit rows")
    require_complete_event_grid(
        table, events, entity_column="unit_id", table_name="unit feature table"
    )
    configured = config.get(
        "unit_feature_columns",
        ["firing_rate_hz", "isi_cv", "cv2", "burst_isi_fraction"],
    )
    output, catalog = _distribution_summary(
        table,
        value_columns=configured,
        prefix="sua",
        include_gini=["firing_rate_hz"],
    )
    grouped = table.groupby(list(KEY_COLUMNS), observed=True, dropna=False)
    active_col = "firing_rate_hz" if "firing_rate_hz" in table.columns else "n_spikes"
    aggregations: dict[str, tuple] = {
        "sua_n_units": ("unit_id", "nunique"),
        "sua_active_unit_fraction": (
            active_col,
            _observable_active_fraction,
        ),
    }
    has_valid_duration = "valid_duration_s" in table
    if has_valid_duration:
        aggregations["phenotype_valid_duration_s"] = ("valid_duration_s", "median")
    counts = grouped.agg(**aggregations).reset_index()
    output = output.merge(counts, on=list(KEY_COLUMNS), how="left", validate="one_to_one")
    catalog.extend(
        [
            {
                "feature": "sua_n_units",
                "source": "sua",
                "source_column": "unit_id",
                "statistic": "count",
                "recommended_for_model": False,
                "role": "yield_qc",
            },
            {
                "feature": "sua_active_unit_fraction",
                "source": "sua",
                "source_column": "n_spikes",
                "statistic": "fraction_positive",
                "recommended_for_model": True,
                "role": "biological_endpoint_with_yield_sensitivity",
            },
        ]
    )
    if has_valid_duration:
        catalog.append(
            {
                "feature": "phenotype_valid_duration_s",
                "source": "sua",
                "source_column": "valid_duration_s",
                "statistic": "median",
                "recommended_for_model": False,
                "role": "duration_qc",
            }
        )
    return output, catalog


def _aggregate_fixed_unit_classes(
    unit_features: pd.DataFrame,
    classes_table: pd.DataFrame,
    *,
    label_column: str,
    view: str,
    feature_prefix: str,
    source: str,
    recommended_for_model: bool,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    required = {"recording_id", "unit_id", label_column}
    missing = sorted(required - set(classes_table.columns))
    if missing:
        raise ValueError(f"{view} class table is missing: {missing}")
    classes = classes_table[list(required)].copy()
    classes["recording_id"] = classes["recording_id"].astype(str)
    classes["unit_id"] = classes["unit_id"].astype(str)
    if classes.duplicated(["recording_id", "unit_id"]).any():
        raise ValueError(
            f"{view} class table has duplicate recording/unit rows"
        )
    features = unit_features.copy()
    features["recording_id"] = features["recording_id"].astype(str)
    features["unit_id"] = features["unit_id"].astype(str)
    merged = features.merge(
        classes,
        on=["recording_id", "unit_id"],
        how="left",
        validate="many_to_one",
    )
    base = merged[list(KEY_COLUMNS)].drop_duplicates().reset_index(drop=True)
    total_units = (
        merged.groupby(list(KEY_COLUMNS), observed=True)["unit_id"]
        .nunique()
        .rename("total_units")
        .reset_index()
    )
    base = base.merge(
        total_units, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
    )
    catalog: list[dict[str, Any]] = []
    phase_scope = (
        "declared_baseline_only"
        if view in {"baseline_activity", "hierarchical_taxonomy"}
        else "phase_invariant"
        if view == "waveform"
        else "post_treatment_response"
    )
    labels = sorted(
        str(label)
        for label in merged[label_column].dropna().astype(str).unique()
        if _class_is_accepted(view, label)
    )
    assigned_units = (
        merged.loc[
            [
                _class_is_accepted(view, value)
                for value in merged[label_column]
            ]
        ]
        .groupby(list(KEY_COLUMNS), observed=True)["unit_id"]
        .nunique()
        .rename("assigned_units")
        .reset_index()
    )
    base = base.merge(
        assigned_units,
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    base["assigned_units"] = base["assigned_units"].fillna(0.0)
    coverage_column = f"{feature_prefix}_assignment_coverage"
    base[coverage_column] = base["assigned_units"] / base[
        "total_units"
    ].replace(0, np.nan)
    catalog.append(
        {
            "feature": coverage_column,
            "source": source,
            "source_column": label_column,
            "statistic": "accepted_assignment_fraction",
            "recommended_for_model": False,
            "role": "assignment_coverage_qc",
            "phase_scope": phase_scope,
        }
    )
    descriptor_role = ("baseline_taxonomy_descriptor" if view == "hierarchical_taxonomy"
                       else "post_treatment_response_descriptor")
    for label in labels:
        slug = "".join(
            character.lower() if character.isalnum() else "_"
            for character in label
        ).strip("_")
        selected = merged.loc[merged[label_column].astype(str) == label]
        grouped = selected.groupby(list(KEY_COLUMNS), observed=True)
        active_col = "firing_rate_hz" if "firing_rate_hz" in selected.columns else "n_spikes"
        current = grouped.agg(
            class_units=("unit_id", "nunique"),
            class_firing_rate_median=("firing_rate_hz", "median"),
            class_active_fraction=(
                active_col,
                _observable_active_fraction,
            ),
        ).reset_index()
        current = current.rename(
            columns={
                "class_units": f"{feature_prefix}_{slug}_n_units",
                "class_firing_rate_median": (
                    f"{feature_prefix}_{slug}_firing_rate_hz_median"
                ),
                "class_active_fraction": (
                    f"{feature_prefix}_{slug}_active_unit_fraction"
                ),
            }
        )
        base = base.merge(
            current, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
        )
        count_column = f"{feature_prefix}_{slug}_n_units"
        fraction_column = f"{feature_prefix}_{slug}_fraction"
        base[count_column] = base[count_column].fillna(0.0)
        base[fraction_column] = base[count_column] / base["total_units"].replace(
            0, np.nan
        )
        catalog.extend(
            [
                {
                    "feature": count_column,
                    "source": source,
                    "source_column": label,
                    "statistic": "count",
                    "recommended_for_model": False,
                    "role": "yield_qc",
                    "phase_scope": phase_scope,
                },
                {
                    "feature": fraction_column,
                    "source": source,
                    "source_column": label,
                    "statistic": "fraction",
                    "recommended_for_model": recommended_for_model,
                    "role": (
                        "biological_endpoint"
                        if recommended_for_model
                        else descriptor_role
                    ),
                    "phase_scope": phase_scope,
                },
                {
                    "feature": (
                        f"{feature_prefix}_{slug}_firing_rate_hz_median"
                    ),
                    "source": source,
                    "source_column": label,
                    "statistic": "median_firing_rate",
                    "recommended_for_model": recommended_for_model,
                    "role": (
                        "biological_endpoint"
                        if recommended_for_model
                        else descriptor_role
                    ),
                    "phase_scope": phase_scope,
                },
                {
                    "feature": (
                        f"{feature_prefix}_{slug}_active_unit_fraction"
                    ),
                    "source": source,
                    "source_column": label,
                    "statistic": "fraction_positive",
                    "recommended_for_model": recommended_for_model,
                    "role": (
                        "biological_endpoint_with_yield_sensitivity"
                        if recommended_for_model
                        else descriptor_role
                    ),
                    "phase_scope": phase_scope,
                },
            ]
        )
    return base.drop(columns=["total_units", "assigned_units"]), catalog


def _aggregate_waveform_classes(
    unit_features: pd.DataFrame,
    waveform_classes: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    return _aggregate_fixed_unit_classes(
        unit_features,
        waveform_classes,
        label_column="waveform_cluster",
        view="waveform",
        feature_prefix="sua_class",
        source="sua_waveform_class",
        recommended_for_model=True,
    )


def _aggregate_mua(
    table: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    events: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    required = {*KEY_COLUMNS, "channel_id", "n_spikes", "firing_rate_hz"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"MUA table is missing: {missing}")
    table = table.copy()
    table["recording_id"] = table["recording_id"].astype(str)
    table["event_id"] = table["event_id"].astype(str)
    if table.duplicated([*KEY_COLUMNS, "channel_id"]).any():
        raise ValueError("MUA table has duplicate recording/event/channel rows")
    require_complete_event_grid(
        table, events, entity_column="channel_id", table_name="MUA table"
    )
    output, catalog = _distribution_summary(
        table,
        value_columns=config.get("mua_feature_columns", ["firing_rate_hz"]),
        prefix="mua",
        include_gini=["firing_rate_hz"],
    )
    grouped = table.groupby(list(KEY_COLUMNS), observed=True, dropna=False)
    mua_active_col = "firing_rate_hz" if "firing_rate_hz" in table.columns else "n_spikes"
    counts = grouped.agg(
        mua_n_channels=("channel_id", "nunique"),
        mua_active_channel_fraction=(
            mua_active_col,
            _observable_active_fraction,
        ),
    ).reset_index()
    output = output.merge(counts, on=list(KEY_COLUMNS), how="left", validate="one_to_one")
    catalog.extend(
        [
            {
                "feature": "mua_n_channels",
                "source": "mua",
                "source_column": "channel_id",
                "statistic": "count",
                "recommended_for_model": False,
                "role": "yield_qc",
            },
            {
                "feature": "mua_active_channel_fraction",
                "source": "mua",
                "source_column": "n_spikes",
                "statistic": "fraction_positive",
                "recommended_for_model": True,
                "role": "biological_endpoint_with_yield_sensitivity",
            },
        ]
    )
    return output, catalog


def _aggregate_lfp(
    table: pd.DataFrame, config: Mapping[str, Any]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    required = {*KEY_COLUMNS, "channel_id"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"LFP band-power table is missing: {missing}")
    table = table.copy()
    table["recording_id"] = table["recording_id"].astype(str)
    table["event_id"] = table["event_id"].astype(str)
    if "output_class" not in table.columns:
        raise ValueError(
            "LFP band-power table has no output_class column, so standard "
            "LFP cannot be distinguished from 300 Hz-HPF residual audit "
            "output; regenerate the table with the current lfp stage, which "
            "stamps output_class on every row"
        )
    invalid = sorted(
        str(value)
        for value in table["output_class"].astype(str).unique()
        if value != "standard_lfp"
    )
    if invalid:
        raise ValueError(
            "LFP band-power table carries non-standard output_class values "
            f"{invalid}; 300 Hz-HPF residual audit outputs must not enter "
            "phenotype features (only output_class == 'standard_lfp' is "
            "accepted)"
        )
    if table.duplicated([*KEY_COLUMNS, "channel_id"]).any():
        raise ValueError("LFP table has duplicate recording/event/channel rows")
    configured = config.get("lfp_feature_columns")
    if configured is None:
        configured = [
            column
            for column in table.columns
            if column == "total_band_power"
            or column.endswith("_power")
            or column.endswith("_relative")
        ]
    return _distribution_summary(
        table,
        value_columns=configured,
        prefix="lfp",
    )


def _aggregate_recording_endpoints(
    table: pd.DataFrame,
    *,
    source: str,
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    missing = sorted(set(KEY_COLUMNS) - set(table.columns))
    if missing:
        raise ValueError(f"{source} endpoint table is missing: {missing}")
    table = table.copy()
    table["recording_id"] = table["recording_id"].astype(str)
    table["event_id"] = table["event_id"].astype(str)
    numeric = [
        column
        for column in table.columns
        if column not in IDENTIFIER_COLUMNS
        and pd.api.types.is_numeric_dtype(table[column])
        and not pd.api.types.is_bool_dtype(table[column])
    ]
    excluded = set(config.get("endpoint_exclude_columns", ["valid_duration_s"]))
    numeric = [column for column in numeric if column not in excluded]
    grouped = (
        table.groupby(list(KEY_COLUMNS), observed=True, dropna=False)[numeric]
        .median()
        .reset_index()
    )
    rename = {column: f"{source}_{column}" for column in numeric}
    grouped = grouped.rename(columns=rename)

    def _is_technical_qc_col(col: str) -> bool:
        low = str(col).lower()
        return (
            low.startswith("n_")
            or "duration" in low
            or "threshold" in low
            or "estimable" in low
            or low.endswith("_warning")
            or low in {"largest_component_nodes", "median_burst_participants"}
        )

    catalog = [
        {
            "feature": rename[column],
            "source": source,
            "source_column": column,
            "statistic": "recording_value_or_median",
            "recommended_for_model": not _is_technical_qc_col(column),
            "role": "technical_qc" if _is_technical_qc_col(column) else "biological_endpoint",
        }
        for column in numeric
    ]
    return grouped, catalog


def build_phenotype_matrix(
    recordings: pd.DataFrame,
    events: pd.DataFrame,
    unit_features: pd.DataFrame,
    *,
    network_summary: pd.DataFrame | None = None,
    mua_rates: pd.DataFrame | None = None,
    lfp_band_power: pd.DataFrame | None = None,
    waveform_classes: pd.DataFrame | None = None,
    baseline_activity_classes: pd.DataFrame | None = None,
    hierarchical_taxonomy_classes: pd.DataFrame | None = None,
    pharmacodynamic_patterns: pd.DataFrame | None = None,
    endpoint_tables: Mapping[str, pd.DataFrame] | None = None,
    label_column: str = "phase",
    inference_unit_column: str = "auto",
    inference_unit: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> PhenotypeTables:
    """Build a fixed-width phenotype table without treating units as replicates."""
    if inference_unit is not None:
        inference_unit_column = str(inference_unit)
    config = dict(config or {})
    recordings, events, issues, report = validate_analysis_contracts(
        recordings, events, require_source_files=False
    )
    if not report["valid"]:
        raise ValueError("Invalid experiment contracts: " + "; ".join(issues["message"]))
    if label_column not in events:
        raise ValueError(f"label_column {label_column!r} is absent from events")
    events = events.copy()
    events["recording_id"] = events["recording_id"].astype(str)
    events["event_id"] = events["event_id"].astype(str)
    unit_features = unit_features.copy()
    if "recording_id" in unit_features.columns:
        unit_features["recording_id"] = unit_features["recording_id"].astype(str)
    if "event_id" in unit_features.columns:
        unit_features["event_id"] = unit_features["event_id"].astype(str)
    key_cols = ["recording_id", "event_id", "condition"]
    if label_column not in key_cols:
        key_cols.append(label_column)
    event_keys = events[key_cols].drop_duplicates().copy()
    event_keys["analysis_label"] = event_keys[label_column]
    if label_column not in {"recording_id", "event_id", "condition"}:
        event_keys = event_keys.drop(columns=[label_column])
    _require_unique_event_rows(event_keys, "events")
    recording_level = event_keys.copy()
    catalog_rows: list[dict[str, Any]] = []

    aggregated, catalog = _aggregate_unit_features(
        unit_features, config, events=events
    )
    recording_level = recording_level.merge(
        aggregated, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
    )
    catalog_rows.extend(catalog)
    if waveform_classes is not None and not waveform_classes.empty:
        aggregated, catalog = _aggregate_waveform_classes(
            unit_features, waveform_classes
        )
        recording_level = recording_level.merge(
            aggregated, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
        )
        catalog_rows.extend(catalog)
    if (
        baseline_activity_classes is not None
        and not baseline_activity_classes.empty
    ):
        aggregated, catalog = _aggregate_fixed_unit_classes(
            unit_features,
            baseline_activity_classes,
            label_column="baseline_activity_cluster",
            view="baseline_activity",
            feature_prefix="sua_baseline_activity_class",
            source="sua_baseline_activity_class",
            recommended_for_model=True,
        )
        recording_level = recording_level.merge(
            aggregated,
            on=list(KEY_COLUMNS),
            how="left",
            validate="one_to_one",
        )
        catalog_rows.extend(catalog)
    if hierarchical_taxonomy_classes is not None and not hierarchical_taxonomy_classes.empty:
        aggregated, catalog = _aggregate_fixed_unit_classes(
            unit_features, hierarchical_taxonomy_classes, label_column="hier_leaf",
            view="hierarchical_taxonomy", feature_prefix="sua_hierarchical_taxonomy",
            source="sua_hierarchical_taxonomy", recommended_for_model=False,
        )
        recording_level = recording_level.merge(
            aggregated, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
        )
        catalog_rows.extend(catalog)
    if (
        pharmacodynamic_patterns is not None
        and not pharmacodynamic_patterns.empty
    ):
        aggregated, catalog = _aggregate_fixed_unit_classes(
            unit_features,
            pharmacodynamic_patterns,
            label_column="activity_pattern",
            view="pharmacodynamic",
            feature_prefix="sua_pharmacodynamic_pattern",
            source="sua_pharmacodynamic_pattern",
            recommended_for_model=False,
        )
        recording_level = recording_level.merge(
            aggregated,
            on=list(KEY_COLUMNS),
            how="left",
            validate="one_to_one",
        )
        catalog_rows.extend(catalog)

    optional_sources: list[tuple[str, pd.DataFrame | None]] = [
        ("network", network_summary),
    ]
    for source, table in optional_sources:
        if table is None or table.empty:
            continue
        aggregated, catalog = _aggregate_recording_endpoints(
            table, source=source, config=config
        )
        recording_level = recording_level.merge(
            aggregated, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
        )
        catalog_rows.extend(catalog)

    if mua_rates is not None and not mua_rates.empty:
        aggregated, catalog = _aggregate_mua(mua_rates, config, events=events)
        recording_level = recording_level.merge(
            aggregated, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
        )
        catalog_rows.extend(catalog)
    if lfp_band_power is not None and not lfp_band_power.empty:
        aggregated, catalog = _aggregate_lfp(lfp_band_power, config)
        recording_level = recording_level.merge(
            aggregated, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
        )
        catalog_rows.extend(catalog)
    for source, table in (endpoint_tables or {}).items():
        safe_source = "".join(
            character if character.isalnum() else "_" for character in source
        ).strip("_")
        aggregated, catalog = _aggregate_recording_endpoints(
            table, source=f"endpoint_{safe_source}", config=config
        )
        recording_level = recording_level.merge(
            aggregated, on=list(KEY_COLUMNS), how="left", validate="one_to_one"
        )
        catalog_rows.extend(catalog)

    has_treatment_arm = (
        "treatment_arm" in recordings.columns
        and recordings["treatment_arm"].notna().any()
    )
    meta_cols = ["recording_id", "experimental_unit_id", "subject_id", "group"]
    if has_treatment_arm:
        meta_cols.append("treatment_arm")
    metadata = recordings[meta_cols]
    recording_level = recording_level.merge(
        metadata, on="recording_id", how="left", validate="many_to_one"
    )
    feature_catalog = (
        pd.DataFrame(catalog_rows)
        .drop_duplicates("feature")
        .sort_values(["source", "feature"])
        .reset_index(drop=True)
    )
    feature_columns = [
        column
        for column in feature_catalog["feature"]
        if column in recording_level
    ]
    eu_group_cols = ["experimental_unit_id", "subject_id", "group", "analysis_label"]
    if has_treatment_arm:
        eu_group_cols.insert(3, "treatment_arm")
    experimental_unit_level = (
        recording_level.groupby(
            eu_group_cols,
            observed=True,
            dropna=False,
        )[feature_columns]
        .mean()
        .reset_index()
    )
    multiple_units_per_subject = bool(
        (
            recordings.groupby("subject_id", observed=True)["experimental_unit_id"]
            .nunique()
            > 1
        ).any()
    )
    if inference_unit_column == "auto":
        resolved = "subject_id" if multiple_units_per_subject else "experimental_unit_id"
    elif inference_unit_column == "subject_id":
        resolved = "subject_id"
    elif inference_unit_column == "experimental_unit_id":
        if multiple_units_per_subject:
            raise ValueError(
                "Pseudoreplication violation: multiple experimental_unit_id slices share a "
                "subject_id; refusing slice-level inference. Use inference_unit_column='auto' "
                "or 'subject_id'."
            )
        resolved = "experimental_unit_id"
    else:
        raise ValueError(
            "inference_unit_column must be 'auto', 'subject_id', or "
            "'experimental_unit_id'"
        )
    if resolved == "subject_id":
        inf_group_cols = ["subject_id", "group", "analysis_label"]
        if has_treatment_arm:
            inf_group_cols.insert(2, "treatment_arm")
        inference_unit_level = (
            experimental_unit_level.groupby(
                inf_group_cols,
                observed=True,
                dropna=False,
            )[feature_columns]
            .mean()
            .reset_index()
        )
        inference_unit_level["experimental_unit_id"] = pd.NA
        inference_unit_level["inference_unit_id"] = inference_unit_level["subject_id"]
    else:
        inference_unit_level = experimental_unit_level.copy()
        inference_unit_level["inference_unit_id"] = inference_unit_level[
            "experimental_unit_id"
        ]
    inference_unit_level["inference_unit_type"] = resolved
    ordered_identifiers = [
        "inference_unit_id",
        "inference_unit_type",
        "experimental_unit_id",
        "subject_id",
        "group",
    ]
    if "treatment_arm" in inference_unit_level.columns:
        ordered_identifiers.append("treatment_arm")
    ordered_identifiers.append("analysis_label")
    inference_unit_level = inference_unit_level[
        ordered_identifiers + feature_columns
    ]

    missingness = inference_unit_level[feature_columns].isna().mean()
    catalog_lookup = feature_catalog.set_index("feature")
    diagnostic_rows = [
        {
            "scope": "feature",
            "item": feature,
            "status": (
                "all_missing"
                if missingness[feature] >= 1.0
                else "high_missingness"
                if missingness[feature] > float(
                    config.get("feature_missing_fraction_max", 0.20)
                )
                else "ok"
            ),
            "missing_fraction": float(missingness[feature]),
            "recommended_for_model": bool(
                catalog_lookup.loc[feature, "recommended_for_model"]
            ),
        }
        for feature in feature_columns
    ]
    diagnostic_rows.append(
        {
            "scope": "replication",
            "item": resolved,
            "status": "ok",
            "missing_fraction": np.nan,
            "recommended_for_model": False,
        }
    )
    return PhenotypeTables(
        recording_level=recording_level,
        experimental_unit_level=experimental_unit_level,
        inference_unit_level=inference_unit_level,
        feature_catalog=feature_catalog,
        diagnostics=pd.DataFrame(diagnostic_rows),
    )


def _finite(values: pd.Series) -> np.ndarray:
    array = pd.to_numeric(values, errors="coerce").to_numpy(float)
    return array[np.isfinite(array)]


def _welch_test(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or len(right) < 2:
        return np.nan
    scale = max(
        float(np.max(np.abs(left))) if len(left) else 0.0,
        float(np.max(np.abs(right))) if len(right) else 0.0,
        1e-30,
    )
    tol = 1e-12 * scale
    if float(np.ptp(left)) <= tol and float(np.ptp(right)) <= tol:
        # Both groups are constant: with zero within-group variance the t
        # statistic is undefined. Identical means are "no evidence of a
        # difference" (p = 1); differing means must not masquerade as p = 0,
        # which would clear any FDR threshold unconditionally.
        return 1.0 if abs(float(np.mean(left)) - float(np.mean(right))) <= tol else np.nan
    return float(stats.ttest_ind(left, right, equal_var=False).pvalue)


def _mann_whitney(left: np.ndarray, right: np.ndarray) -> float:
    if not len(left) or not len(right):
        return np.nan
    return float(stats.mannwhitneyu(left, right, alternative="two-sided").pvalue)


def _paired_wilcoxon(before: np.ndarray, after: np.ndarray) -> float:
    if len(before) < 2 or len(after) != len(before):
        return np.nan
    difference = after - before
    scale = max(
        float(np.max(np.abs(before))) if len(before) else 0.0,
        float(np.max(np.abs(after))) if len(after) else 0.0,
        1e-30,
    )
    tol = 1e-12 * scale
    if bool(np.all(np.abs(difference) <= tol)):
        return 1.0
    from .downstream.inference import _wilcoxon_two_sided_exact_ties

    return _wilcoxon_two_sided_exact_ties(difference, zero_tol=tol)


def _pooled_sd(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or len(right) < 2:
        return np.nan
    numerator = (len(left) - 1) * np.var(left, ddof=1) + (
        len(right) - 1
    ) * np.var(right, ddof=1)
    denominator = len(left) + len(right) - 2
    return float(np.sqrt(numerator / denominator)) if denominator > 0 else np.nan


def _hedges_g(disease: np.ndarray, healthy: np.ndarray) -> float:
    pooled = _pooled_sd(disease, healthy)
    if not np.isfinite(pooled) or pooled <= 0:
        return np.nan
    raw = (float(np.mean(disease)) - float(np.mean(healthy))) / pooled
    degrees = len(disease) + len(healthy) - 2
    correction = 1.0 - 3.0 / (4.0 * degrees - 1.0) if degrees > 1 else 1.0
    return float(raw * correction)


def _tost_independent(
    treated: np.ndarray,
    healthy: np.ndarray,
    margin: float,
    alpha: float = 0.05,
) -> tuple[float, bool]:
    if len(treated) < 2 or len(healthy) < 2 or not np.isfinite(margin) or margin <= 0:
        return np.nan, False
    difference = float(np.mean(treated) - np.mean(healthy))
    variance = np.var(treated, ddof=1) / len(treated) + np.var(healthy, ddof=1) / len(
        healthy
    )
    if variance <= 0:
        equivalent = abs(difference) < margin
        return (0.0 if equivalent else 1.0, equivalent)
    standard_error = float(np.sqrt(variance))
    numerator = variance**2
    denominator = (
        (np.var(treated, ddof=1) / len(treated)) ** 2 / (len(treated) - 1)
        + (np.var(healthy, ddof=1) / len(healthy)) ** 2 / (len(healthy) - 1)
    )
    degrees = numerator / denominator if denominator > 0 else np.inf
    lower_p = float(1.0 - stats.t.cdf((difference + margin) / standard_error, degrees))
    upper_p = float(stats.t.cdf((difference - margin) / standard_error, degrees))
    p_value = max(lower_p, upper_p)
    return p_value, bool(p_value < alpha)


def _intervention_specs(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = plan.get("interventions", [])
    specifications: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            specifications.append(
                {
                    "label": item,
                    "name": item,
                    "reference_signature": False,
                }
            )
        else:
            current = dict(item)
            if "label" not in current:
                raise ValueError("Every signature intervention must define label")
            arm_raw = current.get("treatment_arm")
            arm_str = str(arm_raw).strip() if arm_raw is not None and str(arm_raw).strip() else None
            default_name = f"{current['label']}:{arm_str}" if arm_str is not None else current["label"]
            current.setdefault("name", default_name)
            current.setdefault("reference_signature", False)
            specifications.append(current)
    if not specifications:
        raise ValueError("signature plan must define at least one intervention")
    return specifications


def _expand_interventions_for_arms(
    interventions: list[dict[str, Any]],
    table: pd.DataFrame,
    has_arm: bool,
) -> list[dict[str, Any]]:
    """Expand multi-arm split-subject interventions lacking an arm filter into per-arm entries."""
    if not has_arm or table.empty or "treatment_arm" not in table.columns:
        return interventions
    expanded: list[dict[str, Any]] = []
    for item in interventions:
        arm_spec = item.get("treatment_arm")
        arm_str = str(arm_spec).strip() if arm_spec is not None and str(arm_spec).strip() else None
        if arm_str is not None:
            expanded.append(item)
            continue
        lbl = str(item["label"])
        lbl_rows = table.loc[table["analysis_label"].astype(str) == lbl]
        lbl_arms = sorted(
            {a for a in lbl_rows["treatment_arm"].dropna().astype(str).str.strip() if a}
        )
        if (
            len(lbl_arms) > 1
            and {"group", "inference_unit_id"} <= set(lbl_rows.columns)
            and lbl_rows.duplicated(["group", "inference_unit_id"]).any()
        ):
            for a_val in lbl_arms:
                cloned = dict(item)
                cloned["treatment_arm"] = a_val
                cloned["name"] = f"{item['name']}:{a_val}"
                expanded.append(cloned)
        else:
            expanded.append(item)
    return expanded


def screen_reversible_features(
    phenotype: pd.DataFrame,
    feature_catalog: pd.DataFrame,
    plan: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Screen disease-associated endpoints for paired pharmacological reversal."""
    config = dict(config or {})
    healthy_group = str(plan["healthy_group"])
    disease_group = str(plan["disease_group"])
    baseline_label = str(plan["baseline_label"])
    interventions = _intervention_specs(plan)
    minimum_n = int(config.get("minimum_inference_units_per_group", 4))
    equivalence_sd = float(config.get("equivalence_margin_sd", 0.50))
    tost_alpha = float(config.get("tost_alpha", 0.05))
    bootstrap_repeats = int(config.get("bootstrap_repeats", 500))
    random_seed = int(config.get("random_seed", 0))
    rng = np.random.default_rng(random_seed)
    recommended = feature_catalog.loc[
        feature_catalog["recommended_for_model"].fillna(False), "feature"
    ].astype(str)
    requested = plan.get("features")
    features = (
        [str(feature) for feature in requested]
        if requested
        else [feature for feature in recommended if feature in phenotype]
    )
    rows: list[dict[str, Any]] = []
    has_arm = "treatment_arm" in phenotype.columns and phenotype["treatment_arm"].notna().any()
    index_columns = ["inference_unit_id", "subject_id", "group", "analysis_label"]
    if has_arm:
        index_columns = [*index_columns, "treatment_arm"]
    pair_keys = ["inference_unit_id", "treatment_arm"] if has_arm else ["inference_unit_id"]
    base = phenotype[index_columns + features].copy()
    for feature in features:
        hb_raw = base.loc[
            (base["group"].astype(str) == healthy_group)
            & (base["analysis_label"].astype(str) == baseline_label),
            ["inference_unit_id", feature],
        ].copy()
        hb_raw[feature] = pd.to_numeric(hb_raw[feature], errors="coerce")
        healthy_baseline = _finite(
            hb_raw.groupby("inference_unit_id", observed=True)[feature].mean()
        )
        db_raw = base.loc[
            (base["group"].astype(str) == disease_group)
            & (base["analysis_label"].astype(str) == baseline_label),
            ["inference_unit_id", feature],
        ].copy()
        db_raw[feature] = pd.to_numeric(db_raw[feature], errors="coerce")
        disease_baseline = _finite(
            db_raw.groupby("inference_unit_id", observed=True)[feature].mean()
        )
        disease_baseline_table = base.loc[
            (base["group"].astype(str) == disease_group)
            & (base["analysis_label"].astype(str) == baseline_label),
            [*pair_keys, feature],
        ].rename(columns={feature: "baseline"})
        disease_effect_all_baseline = (
            float(np.mean(disease_baseline) - np.mean(healthy_baseline))
            if len(disease_baseline) and len(healthy_baseline)
            else np.nan
        )
        pooled = _pooled_sd(disease_baseline, healthy_baseline)
        feat_scale = max(
            float(np.max(np.abs(healthy_baseline))) if len(healthy_baseline) else 0.0,
            float(np.max(np.abs(disease_baseline))) if len(disease_baseline) else 0.0,
            float(pooled) if np.isfinite(pooled) else 0.0,
            1e-30,
        )
        zero_tol = 1e-12 * feat_scale
        for intervention in _expand_interventions_for_arms(interventions, base, has_arm):
            label = str(intervention["label"])
            arm_spec = intervention.get("treatment_arm")
            arm_str = str(arm_spec).strip() if arm_spec is not None and str(arm_spec).strip() else None
            disease_intervention = base.loc[
                (base["group"].astype(str) == disease_group)
                & (base["analysis_label"].astype(str) == label),
                [*pair_keys, feature],
            ].rename(columns={feature: "intervention"})
            d_base_use = disease_baseline_table
            if has_arm and arm_str is not None:
                d_base_use = d_base_use.loc[d_base_use["treatment_arm"].astype(str) == arm_str]
                disease_intervention = disease_intervention.loc[
                    disease_intervention["treatment_arm"].astype(str) == arm_str
                ]
            paired_disease = d_base_use.merge(
                disease_intervention,
                on=pair_keys,
                how="inner",
                validate="one_to_one",
            ).dropna(subset=["baseline", "intervention"])
            if has_arm and not paired_disease.empty:
                paired_disease = (
                    paired_disease.groupby("inference_unit_id", as_index=False, observed=True)[
                        ["baseline", "intervention"]
                    ]
                    .mean()
                )
            healthy_baseline_table = base.loc[
                (base["group"].astype(str) == healthy_group)
                & (base["analysis_label"].astype(str) == baseline_label),
                [*pair_keys, feature],
            ].rename(columns={feature: "baseline"})
            healthy_intervention = base.loc[
                (base["group"].astype(str) == healthy_group)
                & (base["analysis_label"].astype(str) == label),
                [*pair_keys, feature],
            ].rename(columns={feature: "intervention"})
            if has_arm and arm_str is not None:
                healthy_baseline_table = healthy_baseline_table.loc[
                    healthy_baseline_table["treatment_arm"].astype(str) == arm_str
                ]
                healthy_intervention = healthy_intervention.loc[
                    healthy_intervention["treatment_arm"].astype(str) == arm_str
                ]
            paired_healthy = healthy_baseline_table.merge(
                healthy_intervention,
                on=pair_keys,
                how="inner",
                validate="one_to_one",
            ).dropna(subset=["baseline", "intervention"])
            if has_arm and not paired_healthy.empty:
                paired_healthy = (
                    paired_healthy.groupby("inference_unit_id", as_index=False, observed=True)[
                        ["baseline", "intervention"]
                    ]
                    .mean()
                )
            disease_before = paired_disease["baseline"].to_numpy(float)
            disease_after = paired_disease["intervention"].to_numpy(float)
            drug_effect_disease = (
                float(np.mean(disease_after - disease_before))
                if len(paired_disease)
                else np.nan
            )
            healthy_drug_effect = (
                float(
                    np.mean(
                        paired_healthy["intervention"].to_numpy(float)
                        - paired_healthy["baseline"].to_numpy(float)
                    )
                )
                if len(paired_healthy)
                else np.nan
            )
            healthy_before = paired_healthy["baseline"].to_numpy(float)
            healthy_after = paired_healthy["intervention"].to_numpy(float)
            disease_changes = disease_after - disease_before
            healthy_changes = healthy_after - healthy_before
            interaction_effect = (
                float(np.mean(disease_changes) - np.mean(healthy_changes))
                if len(disease_changes) and len(healthy_changes)
                else np.nan
            )
            healthy_effect_fraction = (
                abs(healthy_drug_effect)
                / (abs(drug_effect_disease) + np.finfo(float).eps)
                if np.isfinite(healthy_drug_effect)
                and np.isfinite(drug_effect_disease)
                else np.nan
            )
            # The reversal point estimate must use the same paired
            # baseline/intervention subset that the bootstrap resamples;
            # mixing in unpaired baseline samples can push the point
            # estimate outside its own bootstrap interval.
            disease_effect = (
                float(np.mean(disease_before) - np.mean(healthy_baseline))
                if len(disease_before) and len(healthy_baseline)
                else np.nan
            )
            floor_clamped_silencing_suspect = bool(
                len(healthy_baseline)
                and len(disease_before)
                and len(disease_after)
                and float(np.min(healthy_baseline)) >= 0.0
                and float(np.min(disease_before)) >= 0.0
                and float(np.mean(healthy_baseline)) > 1e-9
                and float(np.mean(disease_before)) > float(np.mean(healthy_baseline))
                and float(np.mean(disease_after)) <= 0.15 * float(np.mean(healthy_baseline))
                and (
                    len(healthy_after) == 0
                    or float(np.mean(healthy_after)) <= 0.25 * float(np.mean(healthy_baseline))
                )
            )
            reversal_denominator_near_zero = bool(
                np.isfinite(disease_effect)
                and abs(float(disease_effect)) <= zero_tol
            )
            reversal_fraction = (
                1.0
                - abs(float(np.mean(disease_after)) - float(np.mean(healthy_baseline)))
                / abs(disease_effect)
                if len(disease_after)
                and len(healthy_baseline)
                and np.isfinite(disease_effect)
                and not reversal_denominator_near_zero
                else np.nan
            )
            reversal_probability = np.nan
            bootstrap_reversal_values: list[float] = []
            bootstrap_excluded = 0
            if (
                bootstrap_repeats > 0
                and len(healthy_baseline)
                and len(paired_disease)
            ):
                reversed_count = 0
                for _ in range(bootstrap_repeats):
                    sampled_healthy = rng.choice(
                        healthy_baseline, size=len(healthy_baseline), replace=True
                    )
                    indices = rng.integers(0, len(paired_disease), len(paired_disease))
                    sampled_before = disease_before[indices]
                    sampled_after = disease_after[indices]
                    sampled_disease_effect = float(
                        np.mean(sampled_before) - np.mean(sampled_healthy)
                    )
                    sampled_drug_effect = float(
                        np.mean(sampled_after - sampled_before)
                    )
                    reversed_count += int(
                        sampled_disease_effect * sampled_drug_effect < 0
                    )
                    # Same near-zero guard as the point estimate: a replicate
                    # with a ~0 resampled disease effect has an undefined
                    # reversal fraction and must not blow up the percentile CI.
                    if abs(sampled_disease_effect) <= zero_tol:
                        bootstrap_excluded += 1
                        bootstrap_reversal_values.append(np.nan)
                        continue
                    bootstrap_reversal_values.append(
                        1.0
                        - abs(
                            float(np.mean(sampled_after))
                            - float(np.mean(sampled_healthy))
                        )
                        / abs(sampled_disease_effect)
                    )
                reversal_probability = reversed_count / bootstrap_repeats
            finite_bootstrap_values = [
                value
                for value in bootstrap_reversal_values
                if np.isfinite(value)
            ]
            bootstrap_ci_low = (
                float(np.quantile(finite_bootstrap_values, 0.025))
                if finite_bootstrap_values
                else np.nan
            )
            bootstrap_ci_high = (
                float(np.quantile(finite_bootstrap_values, 0.975))
                if finite_bootstrap_values
                else np.nan
            )
            margin = equivalence_sd * pooled if np.isfinite(pooled) else np.nan
            tost_p, equivalent = _tost_independent(
                disease_after, healthy_baseline, margin, tost_alpha
            )
            rows.append(
                {
                    "feature": feature,
                    "intervention_label": label,
                    "intervention_name": str(intervention["name"]),
                    **(
                        {"treatment_arm": intervention.get("treatment_arm")}
                        if has_arm
                        else {}
                    ),
                    "reference_signature": bool(
                        intervention.get("reference_signature", False)
                    ),
                    "healthy_group": healthy_group,
                    "disease_group": disease_group,
                    "baseline_label": baseline_label,
                    "n_healthy_baseline": len(healthy_baseline),
                    "n_disease_baseline": len(disease_baseline),
                    "n_disease_paired": len(paired_disease),
                    "n_healthy_paired": len(paired_healthy),
                    "healthy_baseline_mean": (
                        float(np.mean(healthy_baseline))
                        if len(healthy_baseline)
                        else np.nan
                    ),
                    "disease_baseline_mean": (
                        float(np.mean(disease_baseline))
                        if len(disease_baseline)
                        else np.nan
                    ),
                    "disease_intervention_mean": (
                        float(np.mean(disease_after))
                        if len(disease_after)
                        else np.nan
                    ),
                    "disease_baseline_paired_mean": float(np.mean(disease_before)) if len(disease_before) else np.nan,
                    "disease_effect": disease_effect,
                    "disease_effect_all_baseline": disease_effect_all_baseline,
                    "disease_effect_hedges_g": _hedges_g(
                        disease_baseline, healthy_baseline
                    ),
                    "disease_effect_welch_p": _welch_test(
                        disease_baseline, healthy_baseline
                    ),
                    "disease_effect_mannwhitney_p": _mann_whitney(
                        disease_baseline, healthy_baseline
                    ),
                    "drug_effect_in_disease": drug_effect_disease,
                    "drug_effect_in_disease_wilcoxon_p": _paired_wilcoxon(
                        disease_before, disease_after
                    ),
                    "drug_effect_in_healthy": healthy_drug_effect,
                    "drug_effect_in_healthy_wilcoxon_p": _paired_wilcoxon(
                        healthy_before,
                        healthy_after,
                    ),
                    "model_by_intervention_interaction_effect": interaction_effect,
                    "model_by_intervention_interaction_welch_p": _welch_test(
                        disease_changes, healthy_changes
                    ),
                    "healthy_effect_fraction_of_disease_effect": (
                        healthy_effect_fraction
                    ),
                    "direction_reversed": bool(
                        np.isfinite(disease_effect)
                        and np.isfinite(drug_effect_disease)
                        and disease_effect * drug_effect_disease < 0
                    ),
                    "reversal_fraction": reversal_fraction,
                    "reversal_fraction_clipped": (
                        float(np.clip(reversal_fraction, -1.0, 1.0))
                        if np.isfinite(reversal_fraction)
                        else np.nan
                    ),
                    "reversal_fraction_denominator_near_zero": (
                        reversal_denominator_near_zero
                    ),
                    "floor_clamped_silencing_suspect": floor_clamped_silencing_suspect,
                    "specificity_untestable_no_healthy_intervention": bool(
                        len(paired_healthy) == 0
                    ),
                    "bootstrap_reversal_probability": reversal_probability,
                    "bootstrap_reversal_excluded_replicates": bootstrap_excluded,
                    "bootstrap_reversal_fraction_ci_low": bootstrap_ci_low,
                    "bootstrap_reversal_fraction_ci_high": bootstrap_ci_high,
                    "bootstrap_reversal_fraction_ci_low_clipped": (
                        float(np.clip(bootstrap_ci_low, -1.0, 1.0))
                        if np.isfinite(bootstrap_ci_low)
                        else np.nan
                    ),
                    "bootstrap_reversal_fraction_ci_high_clipped": (
                        float(np.clip(bootstrap_ci_high, -1.0, 1.0))
                        if np.isfinite(bootstrap_ci_high)
                        else np.nan
                    ),
                    "equivalence_margin_raw": margin,
                    "equivalence_tost_p": tost_p,
                    "equivalence_tost_alpha": tost_alpha,
                    "equivalent_to_healthy_within_margin": equivalent,
                    "minimum_n_met": bool(
                        len(healthy_baseline) >= minimum_n
                        and len(disease_baseline) >= minimum_n
                        and len(paired_disease) >= minimum_n
                    ),
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    disease_unique = result.drop_duplicates("feature").set_index("feature")
    disease_adjusted = _bh_adjust(disease_unique["disease_effect_welch_p"])
    result["disease_effect_welch_p_bh"] = result["feature"].map(disease_adjusted)
    result["drug_effect_in_disease_wilcoxon_p_bh"] = result.groupby(
        ["intervention_label", "intervention_name"], observed=True
    )["drug_effect_in_disease_wilcoxon_p"].transform(_bh_adjust)
    result["model_by_intervention_interaction_welch_p_bh"] = result.groupby(
        ["intervention_label", "intervention_name"], observed=True
    )["model_by_intervention_interaction_welch_p"].transform(_bh_adjust)
    fdr_alpha = float(config.get("fdr_alpha", 0.10))
    min_reversal = float(config.get("minimum_reversal_fraction", 0.50))
    min_probability = float(
        config.get("minimum_bootstrap_reversal_probability", 0.80)
    )
    require_equivalence = bool(config.get("require_equivalence", False))
    require_specificity = bool(
        config.get("require_disease_specificity", True)
    )
    require_drug_effect = bool(
        config.get("require_within_disease_drug_effect", False)
    )
    maximum_healthy_fraction = float(
        config.get("maximum_healthy_effect_fraction", 0.50)
    )
    result["disease_specific_intervention_effect"] = (
        result["model_by_intervention_interaction_welch_p_bh"].le(fdr_alpha)
        & result["healthy_effect_fraction_of_disease_effect"].le(
            maximum_healthy_fraction
        )
        & ~result["floor_clamped_silencing_suspect"]
    )
    result["within_disease_drug_effect_significant"] = result[
        "drug_effect_in_disease_wilcoxon_p_bh"
    ].le(fdr_alpha)
    result["selected_reversible_feature"] = (
        result["minimum_n_met"]
        & (result["disease_effect_welch_p_bh"] <= fdr_alpha)
        & result["direction_reversed"]
        & ~result["floor_clamped_silencing_suspect"]
        & (result["reversal_fraction"] >= min_reversal)
        & (result["bootstrap_reversal_probability"] >= min_probability)
        & (
            result["equivalent_to_healthy_within_margin"]
            if require_equivalence
            else True
        )
        & (
            result["disease_specific_intervention_effect"]
            if require_specificity
            else True
        )
        & (
            result["within_disease_drug_effect_significant"]
            if require_drug_effect
            else True
        )
    )
    if require_specificity and bool(result["specificity_untestable_no_healthy_intervention"].all()):
        warnings.warn(
            "require_disease_specificity=True but 0 paired healthy intervention subjects exist; "
            "all features fail specificity by default. Supply healthy intervention controls or "
            "set require_disease_specificity=False explicitly.",
            UserWarning,
            stacklevel=2,
        )
    result["selection_is_discovery_not_external_validation"] = True
    return result.sort_values(
        [
            "reference_signature",
            "selected_reversible_feature",
            "bootstrap_reversal_probability",
            "reversal_fraction",
        ],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)


def _candidate_model_features(
    feature_catalog: pd.DataFrame,
    plan: Mapping[str, Any],
) -> list[str]:
    """Resolve provenance-approved candidates without looking at any data."""
    requested = plan.get("model_features")
    catalog = feature_catalog.drop_duplicates("feature").set_index("feature")
    if requested:
        candidates = [str(feature) for feature in requested]
    else:
        candidates = feature_catalog.loc[
            feature_catalog["recommended_for_model"].fillna(False), "feature"
        ].astype(str).tolist()
    approved = []
    for feature in candidates:
        if feature not in catalog.index:
            # Default-deny: an uncatalogued column carries no declared provenance,
            # so its leakage risk cannot be checked at all.
            if requested:
                raise ValueError(
                    f"{feature} is not in the feature catalog, so its provenance "
                    "cannot be verified and it cannot enter the baseline disease axis"
                )
            continue
        role = str(catalog.at[feature, "role"])
        scope = (
            str(catalog.at[feature, "phase_scope"])
            if "phase_scope" in catalog.columns
            and pd.notna(catalog.at[feature, "phase_scope"])
            else ""
        )
        # Reject both the response descriptors themselves and every other column
        # derived from post-treatment labels (unit counts, assignment coverage).
        if role == "post_treatment_response_descriptor" or scope == "post_treatment_response":
            if requested:
                raise ValueError(
                    f"{feature} is derived from post-treatment response "
                    f"patterns (role={role}, phase_scope={scope or 'unset'}) "
                    "and cannot enter the baseline disease axis"
                )
            continue
        approved.append(feature)
    return approved


def _filter_eligible_features(
    candidates: Iterable[str],
    phenotype: pd.DataFrame,
    config: Mapping[str, Any],
) -> list[str]:
    """Drop candidates that are too missing or near-constant on these rows.

    Called on outer-TRAIN rows inside cross-validation and on the full
    baseline table for the final frozen model, so that data-dependent
    eligibility never peeks at a fold's held-out animals.
    """
    missing_limit = float(config.get("feature_missing_fraction_max", 0.20))
    features = []
    for feature in candidates:
        if feature not in phenotype:
            continue
        values = pd.to_numeric(phenotype[feature], errors="coerce")
        if values.isna().mean() > missing_limit:
            continue
        finite = values[np.isfinite(values)]
        if len(finite) < 2 or finite.nunique() < 2:
            continue
        features.append(feature)
    return features


def _resolve_model_features(
    phenotype: pd.DataFrame,
    feature_catalog: pd.DataFrame,
    plan: Mapping[str, Any],
    config: Mapping[str, Any],
) -> list[str]:
    candidates = _candidate_model_features(feature_catalog, plan)
    features = _filter_eligible_features(candidates, phenotype, config)
    if not features:
        raise ValueError("No eligible phenotype features remain for disease-axis modeling")
    return features


def _make_model_pipeline(
    *, random_seed: int, c_value: float, l1_ratio: float
):
    from sklearn import __version__ as sklearn_version
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler

    version_parts = tuple(
        int(part)
        for part in sklearn_version.split(".")[:2]
        if part.isdigit()
    )
    classifier_kwargs: dict[str, Any] = {
        "solver": "saga",
        "C": float(c_value),
        "l1_ratio": float(l1_ratio),
        "class_weight": "balanced",
        "max_iter": 10000,
        "random_state": random_seed,
    }
    if version_parts < (1, 8):
        classifier_kwargs["penalty"] = "elasticnet"
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", RobustScaler()),
            (
                "classifier",
                LogisticRegression(**classifier_kwargs),
            ),
        ]
    )


def _parameter_grid(config: Mapping[str, Any]) -> list[tuple[float, float]]:
    return [
        (float(c_value), float(l1_ratio))
        for c_value in config.get("c_values", [0.01, 0.1, 1.0, 10.0])
        for l1_ratio in config.get("l1_ratios", [0.1, 0.5, 0.9])
    ]


def _subject_folds(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int):
    """Keep each subject intact and both classes present in every split."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    # StratifiedGroupKFold balances row counts heuristically. With small
    # cohorts it can still put a whole class in one fold, even with enough
    # subjects per class. Never fit a one-class model or discard held-out rows.
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(y, y, groups))
    if all(np.unique(y[t]).size == 2 for split in folds for t in split):
        return folds
    _, first, mapping = np.unique(groups, return_index=True, return_inverse=True)
    labels = y[first]
    if not np.array_equal(labels[mapping], y):
        raise ValueError("Subject-level CV requires one class label per subject")
    # Split the unique subjects, then restore all sibling slices together.
    fallback = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [
        (np.flatnonzero(np.isin(mapping, train)), np.flatnonzero(np.isin(mapping, test)))
        for train, test in fallback.split(first, labels)
    ]


def _best_parameters(
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    config: Mapping[str, Any],
    random_seed: int,
) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score

    class_group_counts = [
        len(np.unique(groups[y == label])) for label in np.unique(y)
    ]
    n_splits = min(
        int(config.get("inner_cv_folds", 4)),
        min(class_group_counts),
    )
    grid = _parameter_grid(config)
    if n_splits < 2:
        return grid[len(grid) // 2]
    splits = _subject_folds(y, groups, n_splits, random_seed)
    best: tuple[float, float] | None = None
    best_score = -np.inf
    for c_value, l1_ratio in grid:
        fold_scores = []
        for train, validation in splits:
            model = _make_model_pipeline(
                random_seed=random_seed,
                c_value=c_value,
                l1_ratio=l1_ratio,
            )
            model.fit(x.iloc[train], y[train])
            probability = model.predict_proba(x.iloc[validation])[:, 1]
            fold_scores.append(float(roc_auc_score(y[validation], probability)))
        score = float(np.mean(fold_scores)) if fold_scores else -np.inf
        if score > best_score:
            best_score = score
            best = (c_value, l1_ratio)
    return best if best is not None else grid[len(grid) // 2]


def _auc_bootstrap(
    truth: np.ndarray,
    probability: np.ndarray,
    *,
    repeats: int,
    random_seed: int,
    groups: np.ndarray | None = None,
) -> tuple[float, float]:
    """Cluster bootstrap over subjects; rows of one subject resample together.

    Resampling rows independently would treat sibling slices of the same animal
    as independent observations and return a too-narrow interval.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(random_seed)
    if groups is None:
        groups = np.arange(len(truth))
    groups = np.asarray(groups)
    rows_of_group = {
        group: np.flatnonzero(groups == group) for group in np.unique(groups)
    }
    # Subject labels are constant within a subject (enforced by the contracts),
    # so each resampling cluster belongs to exactly one class.
    class_of_group = {
        group: truth[rows[0]] for group, rows in rows_of_group.items()
    }
    by_class: dict[Any, list[Any]] = {}
    for group, label in class_of_group.items():
        by_class.setdefault(label, []).append(group)
    values = []
    for _ in range(repeats):
        chosen: list[np.ndarray] = []
        for class_groups in by_class.values():
            picked = rng.choice(
                np.asarray(class_groups, dtype=object),
                size=len(class_groups),
                replace=True,
            )
            chosen.extend(rows_of_group[group] for group in picked)
        indices = np.concatenate(chosen)
        values.append(float(roc_auc_score(truth[indices], probability[indices])))
    if not values:
        return np.nan, np.nan
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _permute_labels_by_subject(
    y: np.ndarray,
    subjects: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute class labels between subjects, never within a subject.

    Real labels are constant within a subject, so a row-wise shuffle would
    create label patterns the design can never produce and bias the null.
    """
    subjects = np.asarray(subjects)
    unique_subjects = np.unique(subjects)
    subject_label = {}
    for subject in unique_subjects:
        rows = np.flatnonzero(subjects == subject)
        labels = np.unique(y[rows])
        if len(labels) != 1:
            raise ValueError(
                f"subject {subject!r} carries multiple class labels; group-level "
                "permutation requires one label per subject"
            )
        subject_label[subject] = labels[0]
    permuted_labels = rng.permutation(
        np.array([subject_label[subject] for subject in unique_subjects])
    )
    mapping = dict(zip(unique_subjects, permuted_labels))
    return np.array([mapping[subject] for subject in subjects])


def _score_with_artifact(
    phenotype: pd.DataFrame, artifact: Mapping[str, Any]
) -> tuple[pd.DataFrame, np.ndarray]:
    from scipy.special import expit

    features = [str(feature) for feature in artifact["features"]]
    missing = sorted(set(features) - set(phenotype.columns))
    if missing:
        raise ValueError(f"Phenotype table is missing model features: {missing}")
    values = phenotype[features].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    medians = np.asarray(artifact["imputer_medians"], dtype=float)
    missing_mask = ~np.isfinite(values)
    if missing_mask.any():
        values[missing_mask] = np.take(medians, np.where(missing_mask)[1])
    center = np.asarray(artifact["scaler_center"], dtype=float)
    scale = np.asarray(artifact["scaler_scale"], dtype=float)
    safe_scale = np.where(np.isfinite(scale) & (scale != 0), scale, 1.0)
    transformed = (values - center) / safe_scale
    coefficient = np.asarray(artifact["coefficients"], dtype=float)
    logit = transformed @ coefficient + float(artifact["intercept"])
    probability = expit(logit)
    direction_norm = float(np.linalg.norm(coefficient))
    healthy_center = np.asarray(
        artifact["healthy_centroid_transformed"], dtype=float
    )
    displacement = transformed - healthy_center
    if direction_norm > 0:
        direction = coefficient / direction_norm
        projection = displacement @ direction
        residual = displacement - np.outer(projection, direction)
        raw_off_axis = (
            np.zeros(len(phenotype), dtype=float)
            if len(features) <= 1
            else np.sqrt(np.mean(residual**2, axis=1))
        )
        off_axis = np.where(raw_off_axis < 1e-12, 0.0, raw_off_axis)
    else:
        projection = np.full(len(phenotype), np.nan)
        off_axis = np.full(len(phenotype), np.nan)
    scored = phenotype[
        [
            column
            for column in (
                "inference_unit_id",
                "inference_unit_type",
                "experimental_unit_id",
                "subject_id",
                "group",
                "treatment_arm",
                "analysis_label",
            )
            if column in phenotype
        ]
    ].copy()
    scored["disease_axis_logit"] = logit
    scored["disease_probability"] = probability
    scored["disease_axis_projection"] = projection
    scored["off_axis_distance"] = off_axis
    scored["axis_overshoot_past_healthy"] = np.where(
        np.isfinite(projection), np.maximum(0.0, -projection), np.nan
    )
    healthy_score = float(artifact["healthy_baseline_probability_median"])
    disease_score = float(artifact["disease_baseline_probability_median"])
    denominator = disease_score - healthy_score
    # The anchors are out-of-fold baseline medians. When the OOF disease
    # median does not exceed the OOF healthy median the rescue direction is
    # undefined and the score must be NaN, never sign-flipped.
    anchors_degenerate = bool(
        artifact.get("rescue_anchors_degenerate", False)
    ) or not (
        np.isfinite(denominator) and denominator > np.finfo(float).eps
    )
    scored["phenotypic_rescue_score"] = (
        np.nan
        if anchors_degenerate
        else (disease_score - probability) / denominator
    )
    scored["rescue_anchors_degenerate"] = anchors_degenerate
    return scored, transformed


def summarize_intervention_scores(
    scored: pd.DataFrame,
    plan: Mapping[str, Any],
    artifact: Mapping[str, Any],
    *,
    off_axis_weight: float = 0.25,
    external_application: bool = False,
) -> pd.DataFrame:
    disease_group = str(plan["disease_group"])
    healthy_group = str(plan["healthy_group"])
    baseline_label = str(plan["baseline_label"])
    healthy_baseline = scored.loc[
        (scored["group"].astype(str) == healthy_group)
        & (scored["analysis_label"].astype(str) == baseline_label)
    ]
    frozen_q95 = artifact.get("healthy_baseline_off_axis_q95")
    frozen_overshoot_q95 = artifact.get("healthy_baseline_overshoot_q95")
    use_frozen_ref = bool(
        (external_application or len(healthy_baseline) == 0)
        and frozen_q95 is not None
        and np.isfinite(float(frozen_q95))
    )
    if use_frozen_ref:
        healthy_q95 = float(frozen_q95)
        healthy_overshoot_q95 = (
            float(frozen_overshoot_q95)
            if (frozen_overshoot_q95 is not None and np.isfinite(float(frozen_overshoot_q95)))
            else 0.0
        )
        off_axis_ref_label = "frozen_training_model"
    else:
        healthy_q95 = (
            float(healthy_baseline["off_axis_distance"].quantile(0.95))
            if len(healthy_baseline)
            else np.nan
        )
        healthy_overshoot_q95 = (
            float(healthy_baseline["axis_overshoot_past_healthy"].quantile(0.95))
            if "axis_overshoot_past_healthy" in healthy_baseline.columns
            and healthy_baseline["axis_overshoot_past_healthy"].notna().any()
            else 0.0
        )
        off_axis_ref_label = "in_sample_final_refit"
    rows = []
    has_arm_scored = "treatment_arm" in scored.columns and scored["treatment_arm"].notna().any()
    for intervention in _expand_interventions_for_arms(_intervention_specs(plan), scored, has_arm_scored):
        label = str(intervention["label"])
        arm_spec = intervention.get("treatment_arm")
        arm_str = str(arm_spec).strip() if arm_spec is not None and str(arm_spec).strip() else None
        disease = scored.loc[
            (scored["group"].astype(str) == disease_group)
            & (scored["analysis_label"].astype(str) == label)
        ]
        healthy = scored.loc[
            (scored["group"].astype(str) == healthy_group)
            & (scored["analysis_label"].astype(str) == label)
        ]
        if has_arm_scored and arm_str is not None:
            disease = disease.loc[disease["treatment_arm"].astype(str) == arm_str]
            healthy = healthy.loc[healthy["treatment_arm"].astype(str) == arm_str]
        median_rescue = (
            float(disease["phenotypic_rescue_score"].median())
            if len(disease)
            else np.nan
        )
        median_off_axis = (
            float(disease["off_axis_distance"].median()) if len(disease) else np.nan
        )
        median_overshoot = (
            float(disease["axis_overshoot_past_healthy"].median())
            if len(disease)
            and "axis_overshoot_past_healthy" in disease.columns
            and disease["axis_overshoot_past_healthy"].notna().any()
            else 0.0
        )
        off_axis_excess = (
            max(0.0, median_off_axis - healthy_q95)
            / max(healthy_q95, 1e-6)
            if np.isfinite(median_off_axis) and np.isfinite(healthy_q95)
            else np.nan
        )
        overshoot_excess = (
            max(0.0, median_overshoot - healthy_overshoot_q95)
            / max(healthy_overshoot_q95, 1.0)
            if np.isfinite(median_overshoot) and np.isfinite(healthy_overshoot_q95)
            else 0.0
        )
        bounded_rescue = (
            (1.0 - abs(median_rescue - 1.0))
            if np.isfinite(median_rescue) and median_rescue > 1.0
            else (float(np.clip(median_rescue, -1.0, 1.0)) if np.isfinite(median_rescue) else np.nan)
        )
        exploratory_rank = (
            bounded_rescue
            - off_axis_weight * (off_axis_excess + overshoot_excess)
            if np.isfinite(bounded_rescue) and np.isfinite(off_axis_excess)
            else np.nan
        )
        rows.append(
            {
                "intervention_label": label,
                "intervention_name": str(intervention["name"]),
                **(
                    {"treatment_arm": intervention.get("treatment_arm")}
                    if has_arm_scored
                    else {}
                ),
                "reference_signature": bool(
                    intervention.get("reference_signature", False)
                ),
                "n_disease_inference_units": (
                    int(disease["inference_unit_id"].nunique())
                    if "inference_unit_id" in disease.columns
                    else len(disease)
                ),
                "n_healthy_inference_units": (
                    int(healthy["inference_unit_id"].nunique())
                    if "inference_unit_id" in healthy.columns
                    else len(healthy)
                ),
                "median_disease_probability": (
                    float(disease["disease_probability"].median())
                    if len(disease)
                    else np.nan
                ),
                "median_phenotypic_rescue_score": median_rescue,
                "median_off_axis_distance": median_off_axis,
                "healthy_baseline_off_axis_q95": healthy_q95,
                "healthy_baseline_off_axis_reference": off_axis_ref_label,
                "off_axis_excess": off_axis_excess,
                "median_axis_overshoot_past_healthy": median_overshoot,
                "overshoot_excess": overshoot_excess,
                "exploratory_rescue_minus_off_axis_score": exploratory_rank,
                "toxicity_or_viability_assessed": False,
                "screening_status": (
                    "efficacy_profile_only_requires_orthogonal_safety_assay"
                ),
                "model_training_scope": artifact["validation_scope"],
            }
        )
    return pd.DataFrame(rows).sort_values(
        "exploratory_rescue_minus_off_axis_score", ascending=False
    )


def fit_disease_signature(
    phenotype: pd.DataFrame,
    feature_catalog: pd.DataFrame,
    plan: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> DiseaseSignatureResult:
    """Fit a leakage-resistant baseline disease axis and score interventions."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        brier_score_loss,
        roc_auc_score,
    )

    config = dict(config or {})
    healthy_group = str(plan["healthy_group"])
    disease_group = str(plan["disease_group"])
    baseline_label = str(plan["baseline_label"])
    baseline = phenotype.loc[
        (phenotype["analysis_label"].astype(str) == baseline_label)
        & phenotype["group"].astype(str).isin([healthy_group, disease_group])
    ].copy()
    subj_group_counts = baseline.groupby(baseline["subject_id"].astype(str), observed=True)["group"].nunique()
    if bool((subj_group_counts > 1).any()):
        mixed_subjs = sorted(subj_group_counts.loc[subj_group_counts > 1].index.tolist())
        raise ValueError(
            "fit_disease_signature requires each subject_id to belong to a single disease/healthy "
            f"group for subject-grouped CV and permutation; subjects spanning multiple groups: {mixed_subjs[:5]}"
        )
    if baseline.duplicated("inference_unit_id").any():
        if "treatment_arm" in baseline.columns and not baseline.duplicated(
            ["inference_unit_id", "group", "treatment_arm"]
        ).any():
            # Split-subject multi-arm design: collapse sibling baseline slices of the
            # same donor into one subject-level baseline vector for disease-axis fitting.
            id_cols_b = ["inference_unit_id", "subject_id", "group", "analysis_label"]
            num_cols_b = [
                c
                for c in baseline.columns
                if c not in set(id_cols_b) | {"inference_unit_type", "experimental_unit_id", "treatment_arm"}
            ]
            agg_base = (
                baseline.groupby(id_cols_b, observed=True, dropna=False)[num_cols_b]
                .mean(numeric_only=True)
                .reset_index()
            )
            if "inference_unit_type" in baseline.columns:
                agg_base["inference_unit_type"] = baseline["inference_unit_type"].iloc[0]
            baseline = agg_base
        else:
            raise ValueError("Baseline phenotype has duplicate inference_unit_id rows")
    y = (baseline["group"].astype(str) == disease_group).astype(int).to_numpy()
    subjects = baseline["subject_id"].astype(str).to_numpy()
    class_counts = pd.Series(y).value_counts()
    minimum_n = int(config.get("minimum_training_units_per_group", 6))
    if set(class_counts.index) != {0, 1} or int(class_counts.min()) < minimum_n:
        raise ValueError(
            "Disease-axis training requires both healthy and disease baseline "
            f"groups with at least {minimum_n} inference units each; observed "
            f"{class_counts.to_dict()}"
        )
    candidates = _candidate_model_features(feature_catalog, plan)
    features = _filter_eligible_features(candidates, baseline, config)
    if not features:
        raise ValueError(
            "No eligible phenotype features remain for disease-axis modeling"
        )
    # The candidate matrix carries every provenance-approved column so each
    # outer fold can re-derive its own eligible feature list from its TRAIN
    # rows alone; the full-data `features` list is used only for the final
    # frozen model, where seeing all baseline rows is legitimate.
    available_candidates = [
        feature for feature in candidates if feature in baseline.columns
    ]
    x_candidates = baseline[available_candidates].apply(
        pd.to_numeric, errors="coerce"
    )
    x = x_candidates[features]
    random_seed = int(config.get("random_seed", 0))
    class_group_counts = [
        len(np.unique(subjects[y == label])) for label in (0, 1)
    ]
    outer_splits = min(
        int(config.get("outer_cv_folds", 5)),
        min(class_group_counts),
    )
    if outer_splits < 2:
        raise ValueError("At least two subject groups per class are required for CV")
    probability = np.full(len(baseline), np.nan)
    fold_number = np.full(len(baseline), -1, dtype=int)
    outer_coefficients: list[np.ndarray] = []
    outer_fold_features: list[list[str]] = []
    subject_fold_models: dict[str, tuple[Any, list[str]]] = {}
    feature_positions = {feature: index for index, feature in enumerate(features)}
    splits = _subject_folds(y, subjects, outer_splits, random_seed)
    for fold, (train, test) in enumerate(splits):
        # Re-derive feature eligibility from the outer-TRAIN rows only, so
        # the held-out animals never influence which columns the fold sees.
        fold_features = _filter_eligible_features(
            candidates, baseline.iloc[train], config
        )
        if not fold_features:
            raise ValueError(
                "No eligible phenotype features remain on the training rows "
                f"of outer fold {fold}"
            )
        x_fold = x_candidates[fold_features]
        c_value, l1_ratio = _best_parameters(
            x_fold.iloc[train],
            y[train],
            subjects[train],
            config=config,
            random_seed=random_seed + fold,
        )
        model = _make_model_pipeline(
            random_seed=random_seed + fold,
            c_value=c_value,
            l1_ratio=l1_ratio,
        )
        model.fit(x_fold.iloc[train], y[train])
        probability[test] = model.predict_proba(x_fold.iloc[test])[:, 1]
        fold_number[test] = fold
        outer_fold_features.append(list(fold_features))
        z_fold_tr = np.asarray(model[:-1].transform(x_fold.iloc[train]), dtype=float)
        fold_healthy_c = np.median(z_fold_tr[y[train] == 0], axis=0)
        fold_coefficients = model.named_steps["classifier"].coef_[0].astype(float)
        fold_norm = float(np.linalg.norm(fold_coefficients))
        fold_dir = fold_coefficients / fold_norm if fold_norm > 0 else None
        for subj_id in np.unique(subjects[test]):
            subject_fold_models[str(subj_id)] = (
                model,
                list(fold_features),
                fold_healthy_c,
                fold_dir,
            )
        # Align the fold's coefficients onto the final feature list; a feature
        # the fold's own eligibility filter excluded contributes a zero.
        aligned = np.zeros(len(features), dtype=float)
        for name, value in zip(fold_features, fold_coefficients):
            position = feature_positions.get(name)
            if position is not None:
                aligned[position] = value
        outer_coefficients.append(aligned)
    predictions = baseline[
        [
            "inference_unit_id",
            "subject_id",
            "group",
            "analysis_label",
        ]
    ].copy()
    predictions["truth_disease"] = y
    predictions["outer_fold"] = fold_number
    predictions["oof_disease_probability"] = probability
    predictions["oof_predicted_group"] = np.where(
        probability >= 0.5, disease_group, healthy_group
    )
    auc = float(roc_auc_score(y, probability))
    auc_low, auc_high = _auc_bootstrap(
        y,
        probability,
        repeats=int(config.get("auc_bootstrap_repeats", 1000)),
        random_seed=random_seed,
        groups=subjects,
    )

    final_c, final_l1_ratio = _best_parameters(
        x,
        y,
        subjects,
        config=config,
        random_seed=random_seed,
    )
    final_model = _make_model_pipeline(
        random_seed=random_seed,
        c_value=final_c,
        l1_ratio=final_l1_ratio,
    )
    final_model.fit(x, y)
    imputer = final_model.named_steps["imputer"]
    scaler = final_model.named_steps["scaler"]
    classifier = final_model.named_steps["classifier"]
    transformed_baseline = scaler.transform(imputer.transform(x))
    healthy_centroid = np.median(transformed_baseline[y == 0], axis=0)
    full_probability = final_model.predict_proba(x)[:, 1]
    # Rescue-score anchors come from the OUT-OF-FOLD probabilities: they are
    # the honest estimate of where baseline rows fall for a model that has
    # not seen them. In-sample anchors from the refit final model are overfit
    # (often pushed toward 0/1) and would compress the rescue score; they are
    # kept only as *_insample audit fields.
    oof_healthy_median = float(np.median(probability[y == 0]))
    oof_disease_median = float(np.median(probability[y == 1]))
    anchor_separation = oof_disease_median - oof_healthy_median
    rescue_anchors_degenerate = bool(
        not np.isfinite(anchor_separation)
        or anchor_separation <= np.finfo(float).eps
    )
    artifact: dict[str, Any] = {
        "schema_version": 1,
        "model_type": "elastic_net_logistic_regression",
        "validation_scope": "nested_subject_grouped_internal_cross_validation",
        "external_validation_required": True,
        "healthy_group": healthy_group,
        "disease_group": disease_group,
        "baseline_label": baseline_label,
        "features": features,
        "feature_provenance": (
            feature_catalog.loc[
                feature_catalog["feature"].isin(features),
                [
                    column
                    for column in [
                        "feature",
                        "source",
                        "role",
                        "phase_scope",
                        "recommended_for_model",
                    ]
                    if column in feature_catalog
                ],
            ]
            .drop_duplicates("feature")
            .set_index("feature")
            .reindex(features)
            .reset_index()
            .where(pd.notna, None)
            .to_dict(orient="records")
        ),
        "post_treatment_response_features_forbidden": True,
        "imputer_medians": imputer.statistics_.astype(float).tolist(),
        "scaler_center": scaler.center_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "coefficients": classifier.coef_[0].astype(float).tolist(),
        "intercept": float(classifier.intercept_[0]),
        "healthy_centroid_transformed": healthy_centroid.astype(float).tolist(),
        "healthy_baseline_probability_median": oof_healthy_median,
        "disease_baseline_probability_median": oof_disease_median,
        "baseline_probability_median_source": "out_of_fold_cross_validation",
        "healthy_baseline_probability_median_insample": float(
            np.median(full_probability[y == 0])
        ),
        "disease_baseline_probability_median_insample": float(
            np.median(full_probability[y == 1])
        ),
        "rescue_anchors_degenerate": rescue_anchors_degenerate,
        "final_c": final_c,
        "final_l1_ratio": final_l1_ratio,
        "outer_cv_folds": outer_splits,
        "outer_fold_features": outer_fold_features,
        "cv_feature_eligibility_filter": "outer_train_fold_only",
        "final_model_feature_eligibility_filter": "full_baseline_data",
        "random_seed": random_seed,
        "permutation_null_replays_nested_tuning": True,
    }

    coefficient_array = np.vstack(outer_coefficients)
    final_coefficients = classifier.coef_[0].astype(float)
    coefficient_rows = []
    for index, feature in enumerate(features):
        outer_values = coefficient_array[:, index]
        nonzero = ~np.isclose(outer_values, 0.0)
        final_sign = np.sign(final_coefficients[index])
        coefficient_rows.append(
            {
                "feature": feature,
                "final_coefficient": float(final_coefficients[index]),
                "absolute_final_coefficient": float(
                    abs(final_coefficients[index])
                ),
                "outer_fold_nonzero_fraction": float(np.mean(nonzero)),
                "outer_fold_sign_agreement_with_final": (
                    float(np.mean(np.sign(outer_values[nonzero]) == final_sign))
                    if np.any(nonzero) and final_sign != 0
                    else np.nan
                ),
                "stable_nonzero_feature": bool(
                    final_sign != 0
                    and np.any(nonzero)
                    and np.mean(nonzero)
                    >= float(config.get("minimum_outer_nonzero_fraction", 0.60))
                    and np.mean(np.sign(outer_values[nonzero]) == final_sign)
                    >= float(config.get("minimum_sign_agreement", 0.80))
                ),
            }
        )
    coefficients = pd.DataFrame(coefficient_rows).sort_values(
        "absolute_final_coefficient", ascending=False
    )

    permutation_repeats = int(config.get("permutation_repeats", 100))
    permutation_auc = []
    rng = np.random.default_rng(random_seed)
    for repeat in range(permutation_repeats):
        shuffled = _permute_labels_by_subject(y, subjects, rng)
        shuffled_probability = np.full(len(y), np.nan)
        permutation_splits = _subject_folds(shuffled, subjects, outer_splits, random_seed + repeat + 1)
        for fold, (train, test) in enumerate(permutation_splits):
            # Replay the SAME nested CV as the observed statistic: re-derive
            # train-only feature eligibility and tune the hyperparameters
            # inside each outer training fold on the permuted labels. Reusing
            # the final hyperparameters chosen on the real labels would make
            # the null anti-conservative.
            fold_features = _filter_eligible_features(
                candidates, baseline.iloc[train], config
            )
            if not fold_features:
                raise ValueError(
                    "No eligible phenotype features remain on the training "
                    f"rows of permutation outer fold {fold}"
                )
            x_fold = x_candidates[fold_features]
            fold_seed = random_seed + repeat + fold + 1
            c_value, l1_ratio = _best_parameters(
                x_fold.iloc[train],
                shuffled[train],
                subjects[train],
                config=config,
                random_seed=fold_seed,
            )
            model = _make_model_pipeline(
                random_seed=fold_seed,
                c_value=c_value,
                l1_ratio=l1_ratio,
            )
            model.fit(x_fold.iloc[train], shuffled[train])
            shuffled_probability[test] = model.predict_proba(x_fold.iloc[test])[:, 1]
        permutation_auc.append(
            float(roc_auc_score(shuffled, shuffled_probability))
        )
    permutation_p = (
        (1 + int(np.sum(np.asarray(permutation_auc) >= auc)))
        / (1 + permutation_repeats)
        if permutation_repeats
        else np.nan
    )
    predicted = (probability >= 0.5).astype(int)
    performance = pd.DataFrame(
        [
            {
                "validation_scope": artifact["validation_scope"],
                "n_inference_units": len(y),
                "n_healthy": int(np.sum(y == 0)),
                "n_disease": int(np.sum(y == 1)),
                "n_features": len(features),
                "cv_feature_eligibility_filter": "outer_train_fold_only",
                "roc_auc": auc,
                "roc_auc_ci_low": auc_low,
                "roc_auc_ci_high": auc_high,
                "accuracy": float(accuracy_score(y, predicted)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y, predicted)
                ),
                "brier_score": float(brier_score_loss(y, probability)),
                "permutation_repeats": permutation_repeats,
                "permutation_p": permutation_p,
                "permutation_null_replays_nested_tuning": True,
                "external_validation_required": True,
            }
        ]
    )
    scored, _ = _score_with_artifact(phenotype, artifact)
    # Match training-cohort subjects (both baseline and post-treatment rows) to
    # their held-out outer-CV fold models so disease_probability lives on the
    # exact same out-of-fold calibration scale as the OOF anchors: when a drug
    # has zero effect (X_post == X_pre), phenotypic_rescue_score is unbiased (0.0)
    # instead of exhibiting optimistic in-sample shrinkage against OOF anchors.
    scored["disease_probability_insample"] = scored["disease_probability"].to_numpy(float)
    scored["disease_axis_logit_insample"] = scored["disease_axis_logit"].to_numpy(float)
    scoring_sources = np.full(len(scored), "final_full_model", dtype=object)
    if "subject_id" in scored.columns and subject_fold_models:
        subj_series = scored["subject_id"].astype(str).to_numpy()
        oof_probs = scored["disease_probability"].to_numpy(float).copy()
        oof_logits = scored["disease_axis_logit"].to_numpy(float).copy()
        oof_proj = scored["disease_axis_projection"].to_numpy(float).copy()
        oof_off_axis = scored["off_axis_distance"].to_numpy(float).copy()
        oof_overshoot = scored["axis_overshoot_past_healthy"].to_numpy(float).copy()
        for subj_id, (fold_model, fold_feats, fold_hc, fold_dir) in subject_fold_models.items():
            row_positions = np.flatnonzero(subj_series == subj_id)
            if row_positions.size == 0 or not set(fold_feats).issubset(phenotype.columns):
                continue
            sub_x = phenotype.iloc[row_positions][fold_feats].apply(pd.to_numeric, errors="coerce")
            oof_probs[row_positions] = fold_model.predict_proba(sub_x)[:, 1]
            if hasattr(fold_model, "decision_function"):
                oof_logits[row_positions] = fold_model.decision_function(sub_x)
            if fold_dir is not None:
                z_sub = np.asarray(fold_model[:-1].transform(sub_x), dtype=float)
                disp = z_sub - fold_hc
                proj = disp @ fold_dir
                resid = disp - np.outer(proj, fold_dir)
                raw_oa = (
                    np.zeros(len(row_positions), dtype=float)
                    if len(fold_feats) <= 1
                    else np.sqrt(np.mean(resid**2, axis=1))
                )
                oof_proj[row_positions] = proj
                oof_off_axis[row_positions] = np.where(raw_oa < 1e-12, 0.0, raw_oa)
                oof_overshoot[row_positions] = np.where(np.isfinite(proj), np.maximum(0.0, -proj), np.nan)
            else:
                oof_proj[row_positions] = np.nan
                oof_off_axis[row_positions] = np.nan
                oof_overshoot[row_positions] = np.nan
            scoring_sources[row_positions] = "outer_cv_heldout_model"
        scored["disease_probability"] = oof_probs
        scored["disease_axis_logit"] = oof_logits
        scored["disease_axis_projection"] = oof_proj
        scored["off_axis_distance"] = oof_off_axis
        scored["axis_overshoot_past_healthy"] = oof_overshoot
        denom = oof_disease_median - oof_healthy_median
        scored["phenotypic_rescue_score"] = (
            np.nan
            if rescue_anchors_degenerate or not (np.isfinite(denom) and denom > np.finfo(float).eps)
            else (oof_disease_median - oof_probs) / denom
        )
    scored["probability_scoring_source"] = scoring_sources
    train_hb = scored.loc[
        (scored["group"].astype(str) == str(healthy_group))
        & (scored["analysis_label"].astype(str) == str(baseline_label))
    ]
    artifact["healthy_baseline_off_axis_q95"] = (
        float(train_hb["off_axis_distance"].quantile(0.95))
        if len(train_hb) and train_hb["off_axis_distance"].notna().any()
        else float("nan")
    )
    artifact["healthy_baseline_overshoot_q95"] = (
        float(train_hb["axis_overshoot_past_healthy"].quantile(0.95))
        if (
            len(train_hb)
            and "axis_overshoot_past_healthy" in train_hb.columns
            and train_hb["axis_overshoot_past_healthy"].notna().any()
        )
        else 0.0
    )
    intervention_scores = summarize_intervention_scores(
        scored,
        plan,
        artifact,
        off_axis_weight=float(config.get("off_axis_weight", 0.25)),
    )
    return DiseaseSignatureResult(
        model_artifact=artifact,
        cv_predictions=predictions,
        model_performance=performance,
        coefficients=coefficients,
        sample_scores=scored,
        intervention_scores=intervention_scores,
    )


def score_external_signature(
    phenotype: pd.DataFrame,
    model_artifact: Mapping[str, Any],
    *,
    intervention_plan: Mapping[str, Any] | None = None,
    off_axis_weight: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply a frozen signature to an independent cohort without refitting."""
    scored, _ = _score_with_artifact(phenotype, model_artifact)
    if intervention_plan is None:
        summary = pd.DataFrame()
    else:
        summary = summarize_intervention_scores(
            scored,
            intervention_plan,
            model_artifact,
            off_axis_weight=off_axis_weight,
            external_application=True,
        )
        summary["model_training_scope"] = "frozen_external_application"
    scored["model_application_scope"] = "frozen_external_application"
    return scored, summary
