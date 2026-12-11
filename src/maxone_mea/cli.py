from __future__ import annotations

# ruff: noqa: E402 -- native thread limits must precede numerical imports.

import os
from typing import Annotated

# This server exposes more CPU cores than the packaged OpenBLAS thread table
# supports.  Bound native pools before NumPy/pandas/Kilosort are imported to
# prevent oversubscription and OpenBLAS crashes during template learning, while
# respecting explicit HPC/scheduler settings when MEA_NATIVE_THREADS is unset.
_EXPLICIT_NATIVE_THREADS = (os.environ.get("MEA_NATIVE_THREADS") or "").strip()
_NATIVE_THREADS = _EXPLICIT_NATIVE_THREADS or "8"
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    if _EXPLICIT_NATIVE_THREADS:
        os.environ[_variable] = _EXPLICIT_NATIVE_THREADS
    else:
        os.environ.setdefault(_variable, _NATIVE_THREADS)

import typer

from .cli_human.commands import register_human_commands
from .cli_stages import register_stage_commands
from .cli_stages.clustering_commands import (
    cluster_baseline_activity_command,
    cluster_hierarchical_taxonomy_command,
    cluster_waveforms_group_command,
    sua_cluster_downstream_command,
)
from .cli_stages.common import (
    DEFAULT_CONFIG_PATH,
    ConfigOption,
    _check_events_binding,
    _default_recording_id,
    _gated_quality_metrics,
    _mkdir,
    _read_many_tables,
    _resolve_cli_config_path,
    _resolve_effective_channel_qc_path,
    _resolve_lfp_siblings,
    _resolve_pulses_path,
    _save_json,
    _stage_config,
    _validate_recording_option,
    _write_table_pair,
)
from .cli_stages.group_and_signatures import (
    compare_sorters_command,
    group_summary_command,
    phenotype_signatures_command,
    score_phenotype_signature_command,
    validate_command,
)
from .cli_stages.lfp_commands import (
    _eligible_lfp_recording,
    _inspect_lfp_eligibility_inputs,
    lfp_command,
    lfp_pac_command,
    spike_field_command,
)
from .cli_stages.recording_qc_commands import (
    array_waveform_map_command,
    drift_audit_command,
    inventory_command,
    qc_command,
    scan_artifacts_command,
    vendor_mua_command,
)
from .cli_stages.sorting_sua_commands import (
    network_command,
    postprocess_command,
    prepare_command,
    sort_command,
    sort_prepared_command,
    unit_features_command,
)
from .cli_stages.waveform_review_commands import (
    _review_layout,
    apply_waveform_curation_command,
    export_waveform_review_command,
)
from .lfp import build_lfp_recording

app = typer.Typer(
    no_args_is_help=True,
    help="Reproducible, adapter-based extracellular MEA spike-analysis pipeline.",
)


def _version_callback(value: bool) -> None:
    if value:
        from . import __version__

        typer.echo(f"axonflow {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    allow_stale_upstream: Annotated[bool, typer.Option(help="Use artifacts bound to different events.")] = False,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Print the pipeline version and exit.",
        ),
    ] = False,
) -> None:
    """Reproducible, adapter-based extracellular MEA spike-analysis pipeline."""


register_stage_commands(app)
register_human_commands(app)

__all__ = [
    "ConfigOption",
    "DEFAULT_CONFIG_PATH",
    "_check_events_binding",
    "_default_recording_id",
    "_eligible_lfp_recording",
    "_gated_quality_metrics",
    "_inspect_lfp_eligibility_inputs",
    "_main",
    "_mkdir",
    "_read_many_tables",
    "_resolve_cli_config_path",
    "_resolve_effective_channel_qc_path",
    "_resolve_lfp_siblings",
    "_resolve_pulses_path",
    "_review_layout",
    "_save_json",
    "_stage_config",
    "_validate_recording_option",
    "_version_callback",
    "_write_table_pair",
    "app",
    "apply_waveform_curation_command",
    "array_waveform_map_command",
    "build_lfp_recording",
    "cluster_baseline_activity_command",
    "cluster_hierarchical_taxonomy_command",
    "cluster_waveforms_group_command",
    "compare_sorters_command",
    "drift_audit_command",
    "export_waveform_review_command",
    "group_summary_command",
    "inventory_command",
    "lfp_command",
    "lfp_pac_command",
    "network_command",
    "phenotype_signatures_command",
    "postprocess_command",
    "prepare_command",
    "qc_command",
    "scan_artifacts_command",
    "score_phenotype_signature_command",
    "sort_command",
    "sort_prepared_command",
    "spike_field_command",
    "sua_cluster_downstream_command",
    "unit_features_command",
    "validate_command",
    "vendor_mua_command",
]

if __name__ == "__main__":
    app()
