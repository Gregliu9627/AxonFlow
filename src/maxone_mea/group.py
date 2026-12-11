from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .contracts import read_table, validate_analysis_contracts


def _concat_tables(paths: Iterable[str | Path] | None) -> pd.DataFrame:
    selected = list(paths or [])
    return pd.concat([read_table(path) for path in selected], ignore_index=True) if selected else pd.DataFrame()


def _bh_adjust(p_values: pd.Series) -> pd.Series:
    vals = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float, copy=False)
    out = np.full(len(vals), np.nan, dtype=float)
    finite_pos = np.flatnonzero(np.isfinite(vals))
    if finite_pos.size == 0:
        return pd.Series(out, index=p_values.index, dtype=float)
    order = finite_pos[np.argsort(vals[finite_pos], kind="mergesort")]
    n = float(order.size)
    ranks = np.arange(1, order.size + 1, dtype=float)
    adjusted = np.minimum.accumulate((vals[order] * n / ranks)[::-1])[::-1]
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return pd.Series(out, index=p_values.index, dtype=float)


def require_complete_event_grid(
    table: pd.DataFrame,
    events: pd.DataFrame | None,
    *,
    entity_column: str,
    table_name: str,
) -> None:
    """Require one row per event for every entity of each recording.

    "Active units only" exports drop zero-firing rows and silently bias rate
    means and active fractions, so the full entity x event grid must be
    explicit. When ``events`` is None the expected event count falls back to
    the distinct event ids observed in ``table`` itself (a self-consistency
    check that still rejects ragged grids).
    """
    for recording_id, recording_rows in table.groupby("recording_id", observed=True):
        if events is not None:
            n_events = int(
                events.loc[events["recording_id"] == recording_id, "event_id"].nunique()
            )
        else:
            n_events = int(recording_rows["event_id"].nunique())
        n_entities = int(recording_rows[entity_column].nunique())
        if len(recording_rows) != n_events * n_entities:
            raise ValueError(
                f"{table_name} {entity_column}/event grid is incomplete for "
                f"{recording_id}: expected {n_entities} x {n_events} = "
                f"{n_events * n_entities} rows but found {len(recording_rows)}; "
                "zero-firing rows must be explicit ('active only' exports bias "
                "rate and active-fraction features)"
            )


def summarize_experiment(
    recordings: pd.DataFrame,
    events: pd.DataFrame,
    unit_features: pd.DataFrame,
    *,
    network_summary: pd.DataFrame | None = None,
    mua_rates: pd.DataFrame | None = None,
    label_column: str = "phase",
    contrasts: list[dict[str, str]] | None = None,
    minimum_n_for_test: int = 6,
    inference_unit_column: str = "auto",
    inference_unit: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Aggregate MEA endpoints without treating units/electrodes as replicates."""
    if inference_unit is not None:
        inference_unit_column = str(inference_unit)
    recordings, events, issues, report = validate_analysis_contracts(
        recordings, events, require_source_files=False
    )
    if not report["valid"]:
        raise ValueError("Invalid experiment contracts: " + "; ".join(issues["message"]))
    if label_column not in events:
        raise ValueError(f"label_column {label_column!r} is absent from the events table")
    events = events.copy()
    events["recording_id"] = events["recording_id"].astype(str)
    events["event_id"] = events["event_id"].astype(str)
    recordings = recordings.copy()
    recordings["recording_id"] = recordings["recording_id"].astype(str)
    key_cols = ["recording_id", "event_id", "condition"]
    if label_column not in key_cols:
        key_cols.append(label_column)
    event_keys = events[key_cols].drop_duplicates().copy()
    event_keys["analysis_label"] = event_keys[label_column]
    if label_column not in {"recording_id", "event_id", "condition"}:
        event_keys = event_keys.drop(columns=[label_column])

    required_features = {"recording_id", "event_id", "unit_id", "n_spikes", "firing_rate_hz"}
    missing = sorted(required_features - set(unit_features.columns))
    if missing:
        raise ValueError(f"unit feature table is missing: {missing}")
    unit_features = unit_features.copy()
    unit_features["recording_id"] = unit_features["recording_id"].astype(str)
    unit_features["event_id"] = unit_features["event_id"].astype(str)
    if unit_features.duplicated(["recording_id", "event_id", "unit_id"]).any():
        raise ValueError("unit feature table has duplicate recording/event/unit rows")
    if not unit_features.empty:
        require_complete_event_grid(
            unit_features, events, entity_column="unit_id", table_name="unit feature table"
        )
    # Unit feature exports may already carry ``condition``. Rename the event
    # copy before merging so pandas does not silently create
    # ``condition_x``/``condition_y`` and break the downstream grouping key.
    unit_event_keys = event_keys.rename(columns={"condition": "event_condition"})
    unit = unit_features.merge(
        unit_event_keys, on=["recording_id", "event_id"], how="left", validate="many_to_one"
    )
    if "condition" in unit_features and not unit.empty:
        mismatched = unit["condition"].astype(str) != unit["event_condition"].astype(str)
        if mismatched.any():
            raise ValueError("Unit feature condition values disagree with the events table")
        unit = unit.drop(columns="event_condition")
    else:
        unit = unit.rename(columns={"event_condition": "condition"})

    def _observable_active_fraction(rates: pd.Series) -> float:
        vals = pd.to_numeric(rates, errors="coerce").dropna()
        return float((vals > 0.0).mean()) if len(vals) > 0 else float("nan")

    # Anchor recording_level on event_keys so 0-SUA recordings preserve MUA and network endpoints.
    recording_level = event_keys.copy()
    if not unit.empty:
        recording_aggregations: dict[str, tuple] = {
            "n_units": ("unit_id", "nunique"),
            "mean_unit_rate_hz": ("firing_rate_hz", "mean"),
            "median_unit_rate_hz": ("firing_rate_hz", "median"),
            "active_unit_fraction": ("firing_rate_hz", _observable_active_fraction),
        }
        if "valid_duration_s" in unit:
            recording_aggregations["valid_duration_s"] = ("valid_duration_s", "median")
        unit_recording = unit.groupby(
            ["recording_id", "event_id"], observed=True
        ).agg(**recording_aggregations).reset_index()
        recording_level = recording_level.merge(
            unit_recording, on=["recording_id", "event_id"], how="left", validate="one_to_one"
        )
        recording_level["n_units"] = recording_level["n_units"].fillna(0).astype(int)
    else:
        recording_level["n_units"] = 0
        recording_level["mean_unit_rate_hz"] = np.nan
        recording_level["median_unit_rate_hz"] = np.nan
        recording_level["active_unit_fraction"] = np.nan

    if network_summary is not None and not network_summary.empty:
        network = network_summary.copy()
        network["recording_id"] = network["recording_id"].astype(str)
        network["event_id"] = network["event_id"].astype(str)
        drop_net = ["condition"]
        if "valid_duration_s" in recording_level.columns and recording_level["valid_duration_s"].notna().all():
            drop_net.append("valid_duration_s")
        elif "valid_duration_s" in recording_level.columns and "valid_duration_s" in network.columns:
            network = network.rename(columns={"valid_duration_s": "_net_valid_duration_s"})
        network = network.drop(columns=drop_net, errors="ignore")
        recording_level = recording_level.merge(
            network, on=["recording_id", "event_id"], how="left", validate="one_to_one"
        )
        if "_net_valid_duration_s" in recording_level.columns:
            recording_level["valid_duration_s"] = recording_level["valid_duration_s"].where(
                recording_level["valid_duration_s"].notna(),
                recording_level["_net_valid_duration_s"],
            )
            recording_level = recording_level.drop(columns="_net_valid_duration_s")
    if mua_rates is not None and not mua_rates.empty:
        mua_work = mua_rates.copy()
        mua_work["recording_id"] = mua_work["recording_id"].astype(str)
        mua_work["event_id"] = mua_work["event_id"].astype(str)
        if mua_work.duplicated(["recording_id", "event_id", "channel_id"]).any():
            raise ValueError("MUA table has duplicate recording/event/channel rows")
        require_complete_event_grid(
            mua_work, events, entity_column="channel_id", table_name="MUA table"
        )
        mua_ev_keys = event_keys.drop(columns=["condition"], errors="ignore")
        mua = mua_work.merge(
            mua_ev_keys, on=["recording_id", "event_id"], how="left", validate="many_to_one"
        )
        mua_recording = mua.groupby(["recording_id", "event_id"], observed=True).agg(
            mean_channel_mua_rate_hz=("firing_rate_hz", "mean"),
            median_channel_mua_rate_hz=("firing_rate_hz", "median"),
            active_channel_fraction=("firing_rate_hz", _observable_active_fraction),
            n_mua_channels=("channel_id", "nunique"),
        ).reset_index()
        recording_level = recording_level.merge(
            mua_recording, on=["recording_id", "event_id"], how="left", validate="one_to_one"
        )

    has_treatment_arm = (
        "treatment_arm" in recordings.columns
        and recordings["treatment_arm"].notna().any()
    )
    metadata_columns = ["recording_id", "experimental_unit_id", "subject_id", "group"]
    if has_treatment_arm:
        metadata_columns.append("treatment_arm")
    recording_level = recording_level.merge(
        recordings[metadata_columns], on="recording_id", how="left", validate="many_to_one"
    )
    id_columns = {
        "recording_id", "event_id", "condition", "analysis_label",
        "experimental_unit_id", "subject_id", "group", "treatment_arm",
    }
    technical_non_endpoint_columns = {
        "valid_duration_s",
        "declared_duration_s",
        "in_recording_duration_s",
        "excluded_duration_s",
        "start_s",
        "stop_s",
        "n_units",
        "n_nodes",
        "n_nodes_universe",
        "n_all_pairs",
        "n_estimable_pairs",
        "n_mua_channels",
        "descriptive_threshold",
        "n_connected_components",
        "largest_component_nodes",
        "n_edges_at_descriptive_threshold",
        "n_network_bursts",
        "median_burst_participants",
        "sttc_rate_variance_warning",
    }
    metric_columns = [
        column for column in recording_level.columns
        if column not in id_columns
        and column not in technical_non_endpoint_columns
        and not str(column).lower().endswith("_warning")
        and pd.api.types.is_numeric_dtype(recording_level[column])
        and not pd.api.types.is_bool_dtype(recording_level[column])
    ]
    eu_group_cols = ["experimental_unit_id", "subject_id", "group", "analysis_label"]
    if has_treatment_arm:
        eu_group_cols.insert(3, "treatment_arm")
    experimental_unit_level = recording_level.groupby(
        eu_group_cols, observed=True, dropna=False
    )[metric_columns].mean().reset_index()
    multiple_units_per_subject = bool(
        (
            recordings.groupby("subject_id", observed=True)["experimental_unit_id"]
            .nunique()
            > 1
        ).any()
    )
    if inference_unit_column == "auto":
        resolved_inference_unit = (
            "subject_id" if multiple_units_per_subject else "experimental_unit_id"
        )
    elif inference_unit_column == "subject_id":
        resolved_inference_unit = "subject_id"
    elif inference_unit_column == "experimental_unit_id":
        if multiple_units_per_subject:
            raise ValueError(
                "Pseudoreplication violation: multiple experimental_unit_id slices share a "
                "subject_id; refusing slice-level inference. Use inference_unit_column='auto' "
                "or 'subject_id'."
            )
        resolved_inference_unit = "experimental_unit_id"
    else:
        raise ValueError(
            "inference_unit_column must be 'auto', 'subject_id', or "
            "'experimental_unit_id'"
        )
    if resolved_inference_unit == "subject_id":
        inf_group_cols = ["subject_id", "group", "analysis_label"]
        if has_treatment_arm:
            inf_group_cols.insert(2, "treatment_arm")
        inference_unit_level = (
            experimental_unit_level.groupby(
                inf_group_cols, observed=True, dropna=False
            )[metric_columns]
            .mean()
            .reset_index()
        )
        inference_unit_level["inference_unit_id"] = inference_unit_level[
            "subject_id"
        ]
    else:
        inference_unit_level = experimental_unit_level.copy()
        inference_unit_level["inference_unit_id"] = inference_unit_level[
            "experimental_unit_id"
        ]
    inference_unit_level["inference_unit_type"] = resolved_inference_unit
    melt_ids = [
        "inference_unit_id",
        "inference_unit_type",
        "subject_id",
        "group",
        "analysis_label",
    ]
    if has_treatment_arm and "treatment_arm" in inference_unit_level.columns:
        melt_ids.insert(4, "treatment_arm")
    long = inference_unit_level.melt(
        id_vars=melt_ids,
        value_vars=metric_columns,
        var_name="metric",
        value_name="value",
    )
    arm_stratified = has_treatment_arm and "treatment_arm" in long.columns
    desc_group_cols = (
        ["group", "treatment_arm", "analysis_label", "metric"]
        if arm_stratified
        else ["group", "analysis_label", "metric"]
    )
    descriptive = long.groupby(desc_group_cols, observed=True, dropna=False).agg(
        n_inference_units=("value", "count"),
        mean=("value", "mean"),
        sd=("value", "std"),
        median=("value", "median"),
        q25=("value", lambda values: values.quantile(0.25)),
        q75=("value", lambda values: values.quantile(0.75)),
        minimum=("value", "min"),
        maximum=("value", "max"),
    ).reset_index()
    # Backward-compatible column name; inference_unit_type makes its exact
    # meaning explicit and prevents readers from assuming units/slices are N.
    descriptive["n_experimental_units"] = descriptive["n_inference_units"]
    descriptive["inference_unit_type"] = resolved_inference_unit

    contrast_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    available_labels = set(long["analysis_label"].dropna().astype(str).unique())
    pair_group_cols = ["group", "treatment_arm", "metric"] if arm_stratified else ["group", "metric"]
    group_metric_pairs = list(long.groupby(pair_group_cols, observed=True, dropna=False))
    for contrast in contrasts or []:
        reference = str(contrast["reference"])
        comparison = str(contrast["comparison"])
        name = str(contrast.get("name", f"{comparison}_vs_{reference}"))
        # A requested label that never occurs in the data is a specification
        # error (typo or wrong vocabulary), not a null result. Surface it
        # explicitly instead of letting the contrast silently vanish.
        missing = [label for label in (reference, comparison) if label not in available_labels]
        if missing:
            diagnostic_rows.append(
                {
                    "contrast": name,
                    "reference": reference,
                    "comparison": comparison,
                    "status": "label_not_in_data",
                    "detail": (
                        f"{label_column} label(s) absent from the data: {missing}; "
                        f"available labels: {sorted(available_labels)}"
                    ),
                }
            )
            continue
        rows_before = len(contrast_rows)
        for key, values in group_metric_pairs:
            if arm_stratified:
                group, arm_val, metric = key
            else:
                group, metric = key
                arm_val = None
            paired = values.pivot_table(
                index="inference_unit_id",
                columns="analysis_label",
                values="value",
                aggfunc="mean",
            )
            paired.columns = paired.columns.astype(str)
            if reference not in paired or comparison not in paired:
                continue
            paired = paired[[reference, comparison]].dropna()
            differences = paired[comparison] - paired[reference]
            n = len(differences)
            # scipy.wilcoxon discards zero differences, so the exact test's
            # resolution is set by the non-zero pairs. 2 / 2**k is the smallest
            # two-sided p a signed-rank test on k non-zero pairs can ever reach;
            # if it exceeds alpha the contrast cannot be significant by design.
            diffs_arr = differences.to_numpy(float)
            scale_d = max(
                float(np.max(np.abs(paired[reference].to_numpy(float)))) if n else 0.0,
                float(np.max(np.abs(paired[comparison].to_numpy(float)))) if n else 0.0,
                1e-30,
            )
            n_nonzero = int(np.sum(np.abs(diffs_arr) > 1e-12 * scale_d))
            min_achievable_p = float(min(1.0, 2.0 / (2**n_nonzero))) if n_nonzero else np.nan
            p_value = np.nan
            tested = n >= minimum_n_for_test and n_nonzero >= minimum_n_for_test
            if tested:
                from .downstream.inference import _wilcoxon_two_sided_exact_ties

                p_value = _wilcoxon_two_sided_exact_ties(diffs_arr, zero_tol=1e-12 * scale_d)
            row_out: dict[str, Any] = {
                "contrast": name,
                "reference": reference,
                "comparison": comparison,
                "group": group,
                "metric": metric,
                "inference_unit_type": resolved_inference_unit,
                "n_paired_inference_units": n,
                "n_paired_experimental_units": n,
                "n_nonzero_differences": n_nonzero,
                "mean_paired_difference": float(differences.mean()) if n else np.nan,
                "median_paired_difference": float(differences.median()) if n else np.nan,
                "fraction_positive": float(np.mean(differences > 0)) if n else np.nan,
                "wilcoxon_p": p_value,
                "inferential_test_run": bool(tested),
                "minimum_n_for_test": minimum_n_for_test,
                "min_achievable_two_sided_p": min_achievable_p,
                "underpowered_by_design": bool(
                    np.isfinite(min_achievable_p) and min_achievable_p > 0.05
                ),
            }
            if arm_stratified:
                row_out["treatment_arm"] = arm_val
            contrast_rows.append(row_out)
        if len(contrast_rows) == rows_before:
            diagnostic_rows.append(
                {
                    "contrast": name,
                    "reference": reference,
                    "comparison": comparison,
                    "status": "no_paired_experimental_units",
                    "detail": (
                        "both labels exist but no experimental unit carries both "
                        "within the same group; nothing to pair"
                    ),
                }
            )
        else:
            diagnostic_rows.append(
                {
                    "contrast": name,
                    "reference": reference,
                    "comparison": comparison,
                    "status": "ok",
                    "detail": f"{len(contrast_rows) - rows_before} group/metric contrast row(s)",
                }
            )
    contrast_table = pd.DataFrame(contrast_rows)
    if not contrast_table.empty:
        bh_scope = [
            col for col in ("group", "treatment_arm", "contrast") if col in contrast_table.columns
        ]
        contrast_table["wilcoxon_p_bh"] = (
            contrast_table.groupby(bh_scope, observed=True, dropna=False)["wilcoxon_p"].transform(
                _bh_adjust
            )
            if bh_scope
            else _bh_adjust(contrast_table["wilcoxon_p"])
        )
        contrast_table["multiplicity_method"] = (
            f"Benjamini-Hochberg within ({', '.join(bh_scope)})"
            if bh_scope
            else "Benjamini-Hochberg across executed contrasts"
        )
    diagnostics_table = pd.DataFrame(
        diagnostic_rows, columns=["contrast", "reference", "comparison", "status", "detail"]
    )

    return {
        "recording_level": recording_level,
        "experimental_unit_level": experimental_unit_level,
        "inference_unit_level": inference_unit_level,
        "group_descriptive": descriptive,
        "paired_contrasts": contrast_table,
        "contrast_diagnostics": diagnostics_table,
    }


def summarize_experiment_files(
    recordings_path: str | Path,
    events_path: str | Path,
    feature_paths: Iterable[str | Path],
    *,
    network_paths: Iterable[str | Path] | None = None,
    mua_paths: Iterable[str | Path] | None = None,
    **kwargs: Any,
) -> dict[str, pd.DataFrame]:
    return summarize_experiment(
        read_table(recordings_path),
        read_table(events_path),
        _concat_tables(feature_paths),
        network_summary=_concat_tables(network_paths),
        mua_rates=_concat_tables(mua_paths),
        **kwargs,
    )
