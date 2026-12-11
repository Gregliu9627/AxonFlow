"""Central output layout of the MaxOne MEA pipeline.

One ``derivatives/`` tree, grouped by what the data is::

    derivatives/
      metadata/                         reviewed inputs (recordings.csv, events.csv)
      validation/
      recordings/<recording_id>/        everything computed from one recording
        qc/  artifacts/  vendor_mua/  lfp/  lfp_pac/  prepared_ap/
        spikes/<sorter>/                one sorter, one tree
          sorting/  sua/  features/  network/  spike_field/
          array_waveform_map/  sua_detailed/  summary_figures/
        sorter_comparison/              agreement between the sorter trees
      group/<sorter>/                   cross-recording stages
        waveform_review/  waveform_clustering/  baseline_activity_clustering/
        hierarchical_taxonomy/  cluster_downstream/  phenotype_signatures/
      run_provenance.json

The sorter is a directory level, never a name suffix: the primary sorter and
every comparison sorter write the same ``spikes/<sorter>/sorting`` shape, and
changing the primary sorter can never overwrite another sorter's units or the
analyses built on them. Recordings live under ``recordings/`` so a recording id
can never collide with a pipeline-owned directory name.

Every stage directory holds its tables at the top, images in ``figures/`` where
the stage draws any, and one ``run_manifest.json`` with the stage's inputs,
their fingerprints, configuration and versions.

The driver, the CLI commands that locate inputs by convention and the workflow
scripts resolve directories exclusively through this module. A derivatives
root written by the earlier flat layout is refused rather than silently
extended: start a fresh output root and rerun.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "RUN_MANIFEST_NAME",
    "RUN_PROVENANCE_NAME",
    "MANUAL_CURATION_MANIFEST_NAME",
    "AUTOMATIC_METRICS_NAME",
    "CURATED_METRICS_NAME",
    "EFFECTIVE_CHANNEL_QC_NAME",
    "RECORDINGS_DIRNAME",
    "GROUP_DIRNAME",
    "SPIKES_DIRNAME",
    "RECORDING_STAGE_DIRS",
    "GROUP_STAGE_DIRS",
    "ProjectLayout",
    "safe_name",
    "stage_dir",
    "run_manifest_path",
    "run_provenance_path",
    "recording_id_from_path",
    "sorter_from_path",
    "list_recording_ids",
    "detect_sorter",
    "stale_layout_markers",
    "require_current_layout",
]

# Fixed file names.
RUN_MANIFEST_NAME = "run_manifest.json"
RUN_PROVENANCE_NAME = "run_provenance.json"
# Second action inside the review directory (the export owns run_manifest.json).
MANUAL_CURATION_MANIFEST_NAME = "manual_curation_manifest.json"
AUTOMATIC_METRICS_NAME = "unit_quality_metrics.parquet"
CURATED_METRICS_NAME = "unit_quality_metrics_manual_curated.parquet"
EFFECTIVE_CHANNEL_QC_NAME = "channel_qc_effective.parquet"

RECORDINGS_DIRNAME = "recordings"
GROUP_DIRNAME = "group"
SPIKES_DIRNAME = "spikes"

# key -> template relative to the derivatives root. ``{recording}`` and
# ``{sorter}`` are required wherever they appear, so a caller can never fall
# back to an implicit default.
RECORDING_STAGE_DIRS: dict[str, str] = {
    "qc": "recordings/{recording}/qc",
    "artifacts": "recordings/{recording}/artifacts",
    "drift_audit": "recordings/{recording}/drift_audit",
    "pulses": "recordings/{recording}/pulses",
    "vendor_mua": "recordings/{recording}/vendor_mua",
    "lfp": "recordings/{recording}/lfp",
    "lfp_pac": "recordings/{recording}/lfp_pac",
    "prepared_ap": "recordings/{recording}/prepared_ap",
    "sorting": "recordings/{recording}/spikes/{sorter}/sorting",
    "sua": "recordings/{recording}/spikes/{sorter}/sua",
    "features": "recordings/{recording}/spikes/{sorter}/features",
    "network": "recordings/{recording}/spikes/{sorter}/network",
    "spike_field": "recordings/{recording}/spikes/{sorter}/spike_field",
    "array_waveform_map": "recordings/{recording}/spikes/{sorter}/array_waveform_map",
    "sua_detailed": "recordings/{recording}/spikes/{sorter}/sua_detailed",
    "functional_coupling": (
        "recordings/{recording}/spikes/{sorter}/sua_detailed/functional_coupling"
    ),
    "summary_figures": "recordings/{recording}/spikes/{sorter}/summary_figures",
    "sorter_comparison": "recordings/{recording}/sorter_comparison",
}
GROUP_STAGE_DIRS: dict[str, str] = {
    "waveform_review": "group/{sorter}/waveform_review",
    "waveform_clustering": "group/{sorter}/waveform_clustering",
    "baseline_activity_clustering": "group/{sorter}/baseline_activity_clustering",
    "hierarchical_taxonomy": "group/{sorter}/hierarchical_taxonomy",
    "cluster_downstream": "group/{sorter}/cluster_downstream",
    "phenotype_signatures": "group/{sorter}/phenotype_signatures",
}
_FIXED_DIRS: dict[str, str] = {
    "metadata": "metadata",
    "validation": "validation",
}
_ALL_STAGE_DIRS = {**RECORDING_STAGE_DIRS, **GROUP_STAGE_DIRS, **_FIXED_DIRS}

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


def safe_name(value: object, what: str) -> str:
    """Validate a recording id or sorter name used as one directory level."""
    text = str(value).strip() if value is not None else ""
    if not text or not _SAFE_NAME.match(text) or text in {".", ".."}:
        raise ValueError(
            f"{what} {value!r} cannot be used as a directory level; use letters, "
            "digits, '_', '-', '.', '+' and start with a letter or digit"
        )
    return text


def stage_dir(
    derivatives: Path | str,
    key: str,
    *,
    recording: object | None = None,
    sorter: object | None = None,
) -> Path:
    """Directory of one stage under the derivatives root."""
    try:
        template = _ALL_STAGE_DIRS[key]
    except KeyError as exc:
        raise KeyError(
            f"unknown stage-directory key {key!r}; known keys: {sorted(_ALL_STAGE_DIRS)}"
        ) from exc
    fields: dict[str, str] = {}
    if "{recording}" in template:
        if recording is None:
            raise ValueError(f"stage-directory key {key!r} requires a recording id")
        fields["recording"] = safe_name(recording, "recording id")
    if "{sorter}" in template:
        if sorter is None:
            raise ValueError(f"stage-directory key {key!r} requires a sorter name")
        fields["sorter"] = safe_name(sorter, "sorter name")
    return Path(derivatives) / template.format(**fields)


def run_manifest_path(stage_directory: Path | str) -> Path:
    return Path(stage_directory) / RUN_MANIFEST_NAME


def run_provenance_path(derivatives: Path | str) -> Path:
    """Whole-run provenance written by the stage driver."""
    return Path(derivatives) / RUN_PROVENANCE_NAME


@dataclass(frozen=True)
class ProjectLayout:
    """Resolved directories of one recording under one sorter."""

    derivatives: Path
    recording: str
    sorter: str
    # The reviewed events table this run was started with. It is an input the
    # caller names, not a file discovered under the derivatives root.
    events_path: Path | None = None
    config_path: Path | None = None
    ignore_manual_curation: bool = False

    def _dir(self, key: str) -> Path:
        return stage_dir(
            self.derivatives, key, recording=self.recording, sorter=self.sorter
        )

    @property
    def metadata(self) -> Path:
        return stage_dir(self.derivatives, "metadata")

    @property
    def events(self) -> Path:
        return self.events_path if self.events_path is not None else self.metadata / "events.csv"

    @property
    def recording_root(self) -> Path:
        return Path(self.derivatives) / RECORDINGS_DIRNAME / safe_name(self.recording, "recording id")

    @property
    def qc(self) -> Path:
        return self._dir("qc")

    @property
    def artifacts(self) -> Path:
        return self._dir("artifacts")

    @property
    def drift_audit(self) -> Path:
        return self._dir("drift_audit")

    @property
    def pulses(self) -> Path:
        return self._dir("pulses")

    @property
    def vendor_mua(self) -> Path:
        return self._dir("vendor_mua")

    @property
    def lfp(self) -> Path:
        return self._dir("lfp")

    @property
    def lfp_pac(self) -> Path:
        return self._dir("lfp_pac")

    @property
    def spike_field(self) -> Path:
        return self._dir("spike_field")

    @property
    def prepared_ap(self) -> Path:
        return self._dir("prepared_ap")

    @property
    def sorting(self) -> Path:
        return self._dir("sorting")

    @property
    def sua(self) -> Path:
        return self._dir("sua")

    @property
    def features(self) -> Path:
        return self._dir("features")

    @property
    def network(self) -> Path:
        return self._dir("network")

    @property
    def array_waveform_map(self) -> Path:
        return self._dir("array_waveform_map")

    @property
    def sua_detailed(self) -> Path:
        return self._dir("sua_detailed")

    @property
    def functional_coupling(self) -> Path:
        return self._dir("functional_coupling")

    @property
    def summary_figures(self) -> Path:
        return self._dir("summary_figures")

    @property
    def sorter_comparison(self) -> Path:
        return self._dir("sorter_comparison")

    def group(self, key: str) -> Path:
        if key not in GROUP_STAGE_DIRS:
            raise KeyError(
                f"unknown group stage {key!r}; known: {sorted(GROUP_STAGE_DIRS)}"
            )
        return stage_dir(self.derivatives, key, sorter=self.sorter)

    @classmethod
    def resolve(
        cls,
        derivatives: Path | str,
        recording: object,
        sorter: object | None = None,
        events: Path | str | None = None,
    ) -> "ProjectLayout":
        """Build a layout, refusing an old tree and detecting a lone sorter."""
        root = Path(derivatives).expanduser().resolve()
        require_current_layout(root)
        recording_id = safe_name(recording, "recording id")
        sorter_name = (
            safe_name(sorter, "sorter name")
            if sorter
            else detect_sorter(root, recording_id)
        )
        events_path = Path(events).expanduser().resolve() if events is not None else None
        return cls(root, recording_id, sorter_name, events_path)


def _component_after(path: Path | str, marker: str) -> str | None:
    parts = Path(path).parts
    for index in range(len(parts) - 1, 0, -1):
        if parts[index - 1] == marker:
            return parts[index]
    return None


def recording_id_from_path(path: Path | str) -> str | None:
    """Recording id of a path inside ``recordings/<recording_id>/``."""
    return _component_after(path, RECORDINGS_DIRNAME)


def sorter_from_path(path: Path | str) -> str | None:
    """Sorter name of a path inside ``spikes/<sorter>/``."""
    return _component_after(path, SPIKES_DIRNAME)


def list_recording_ids(derivatives: Path | str) -> list[str]:
    root = Path(derivatives) / RECORDINGS_DIRNAME
    if not root.is_dir():
        return []
    return sorted(
        child.name for child in root.iterdir() if child.is_dir() and not child.name.startswith(".")
    )


def detect_sorter(derivatives: Path | str, recording: object | None = None) -> str:
    """Return the only sorter present, or fail and ask for an explicit one."""
    root = Path(derivatives)
    recordings = (
        [safe_name(recording, "recording id")]
        if recording is not None
        else list_recording_ids(root)
    )
    found: set[str] = set()
    for recording_id in recordings:
        spikes = root / RECORDINGS_DIRNAME / recording_id / SPIKES_DIRNAME
        if spikes.is_dir():
            # A sorter tree that only holds sorting/ is a comparison sorter;
            # prefer trees that carry downstream analyses when they exist.
            found.update(
                child.name for child in spikes.iterdir() if child.is_dir() and not child.name.startswith(".")
            )
    if not found:
        raise SystemExit(
            f"no sorter directory under {root / RECORDINGS_DIRNAME}/<recording>/"
            f"{SPIKES_DIRNAME}; run sorting first or pass --sorter"
        )
    if len(found) > 1:
        with_sua = {
            name
            for name in found
            if any(
                (
                    root / RECORDINGS_DIRNAME / recording_id / SPIKES_DIRNAME / name / "sua"
                ).is_dir()
                for recording_id in recordings
            )
        }
        if len(with_sua) == 1:
            return with_sua.pop()
        raise SystemExit(
            f"several sorters are present ({sorted(found)}); pass --sorter explicitly"
        )
    return found.pop()


# --------------------------------------------------------------------------- #
# Earlier (flat) layout detection
# --------------------------------------------------------------------------- #
_STALE_TOP_LEVEL = (
    "waveform_review",
    "group_waveform_clustering",
    "group_baseline_activity_clustering",
    "group_hierarchical_taxonomy",
    "sua_cluster_downstream",
    "phenotype_signatures",
    "figures",
)
_CURRENT_TOP_LEVEL = {
    "metadata",
    "validation",
    RECORDINGS_DIRNAME,
    GROUP_DIRNAME,
    "recipes",
    "custom_analysis",
}
_STALE_RECORDING_CHILDREN = (
    "qc",
    "artifacts",
    "prepared_ap",
    "sorting",
    "sua",
    "features",
    "vendor_mua",
)


def stale_layout_markers(derivatives: Path | str) -> list[str]:
    """Return root-relative paths written by the earlier flat layout.

    Empty means the root is either fresh or already in the current layout.
    """
    root = Path(derivatives)
    if not root.is_dir():
        return []
    found: list[str] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name in _CURRENT_TOP_LEVEL:
            continue
        if child.name in _STALE_TOP_LEVEL:
            found.append(child.name)
        elif any((child / name).is_dir() for name in _STALE_RECORDING_CHILDREN):
            # derivatives/<recording_id>/qc ... of the flat layout.
            found.append(child.name)
    recordings = root / RECORDINGS_DIRNAME
    if recordings.is_dir():
        for recording in sorted(recordings.iterdir()):
            for name in ("sorting", "sua", "features", "network", "sorting_comparisons"):
                if (recording / name).is_dir():
                    found.append(f"{RECORDINGS_DIRNAME}/{recording.name}/{name}")
    return found


def require_current_layout(derivatives: Path | str) -> None:
    """Fail closed when the root still carries the earlier flat layout.

    Writing the current tree beside an old one would leave two half-complete
    cohorts whose manifests disagree, which is worse than stopping.
    """
    markers = stale_layout_markers(derivatives)
    if markers:
        listed = "\n".join(f"  {marker}" for marker in markers)
        raise SystemExit(
            f"{derivatives} was written by an earlier pipeline output layout:\n"
            f"{listed}\n"
            "Results of the two layouts are never mixed: point --output-root at a "
            "new, empty directory and rerun the pipeline."
        )
