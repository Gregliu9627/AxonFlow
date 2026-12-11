"""Modular stage CLI command registration for `maxone_mea.cli`."""

from __future__ import annotations

import typer

from .clustering_commands import (
    cluster_baseline_activity_command,
    cluster_hierarchical_taxonomy_command,
    cluster_waveforms_group_command,
    sua_cluster_downstream_command,
)
from .group_and_signatures import (
    compare_sorters_command,
    group_summary_command,
    phenotype_signatures_command,
    score_phenotype_signature_command,
    validate_command,
)
from .lfp_commands import lfp_command, lfp_pac_command, spike_field_command
from .recording_qc_commands import (
    array_waveform_map_command,
    drift_audit_command,
    inventory_command,
    qc_command,
    scan_artifacts_command,
    vendor_mua_command,
)
from .sorting_sua_commands import (
    network_command,
    postprocess_command,
    prepare_command,
    sort_command,
    sort_prepared_command,
    unit_features_command,
)
from .waveform_review_commands import (
    apply_waveform_curation_command,
    export_waveform_review_command,
)

_STAGE_COMMAND_TABLE = (
    ("validate", validate_command),
    ("group-summary", group_summary_command),
    ("phenotype-signatures", phenotype_signatures_command),
    ("score-phenotype-signature", score_phenotype_signature_command),
    ("cluster-waveforms-group", cluster_waveforms_group_command),
    ("cluster-baseline-activity", cluster_baseline_activity_command),
    ("cluster-hierarchical-taxonomy", cluster_hierarchical_taxonomy_command),
    ("sua-cluster-downstream", sua_cluster_downstream_command),
    ("compare-sorters", compare_sorters_command),
    ("inventory", inventory_command),
    ("qc", qc_command),
    ("scan-artifacts", scan_artifacts_command),
    ("drift-audit", drift_audit_command),
    ("vendor-mua", vendor_mua_command),
    ("array-waveform-map", array_waveform_map_command),
    ("sort", sort_command),
    ("postprocess", postprocess_command),
    ("prepare", prepare_command),
    ("sort-prepared", sort_prepared_command),
    ("unit-features", unit_features_command),
    ("network", network_command),
    ("lfp", lfp_command),
    ("lfp-pac", lfp_pac_command),
    ("spike-field", spike_field_command),
    ("export-waveform-review", export_waveform_review_command),
    ("apply-waveform-curation", apply_waveform_curation_command),
)


def register_stage_commands(app: typer.Typer) -> None:
    """Register all pipeline stage commands onto the root Typer app in canonical order."""
    for name, handler in _STAGE_COMMAND_TABLE:
        app.command(name)(handler)
