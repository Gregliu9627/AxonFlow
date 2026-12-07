"""Central layout, shared manual-review gate, provenance and upstream freshness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PIPELINE_DIR / "scripts"
SKILL_DIR = PIPELINE_DIR
for entry in (PIPELINE_DIR / "src", PIPELINE_DIR / "workflows"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import maxone_mea  # noqa: E402
from maxone_mea import paths, provenance  # noqa: E402
from maxone_mea.waveform_review import (  # noqa: E402
    SOURCE_METRICS_HASH_COLUMN,
    metrics_file_sha256,
    require_bound_manual_decisions,
    resolve_quality_metrics,
)
import run_mea_pipeline as driver  # noqa: E402


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def test_sorter_and_recording_are_directory_levels(tmp_path):
    layout = paths.ProjectLayout(tmp_path, "slice_A", "kilosort4")
    assert layout.qc == tmp_path / "recordings/slice_A/qc"
    assert layout.sorting == tmp_path / "recordings/slice_A/spikes/kilosort4/sorting"
    assert layout.sua == tmp_path / "recordings/slice_A/spikes/kilosort4/sua"
    other = paths.ProjectLayout(tmp_path, "slice_A", "mountainsort5")
    # A second sorter can never overwrite the first one's units or analyses.
    assert other.sorting != layout.sorting and other.features != layout.features
    assert other.qc == layout.qc
    assert layout.group("waveform_clustering") == (
        tmp_path / "group/kilosort4/waveform_clustering"
    )


def test_recording_id_cannot_collide_with_pipeline_directories(tmp_path):
    # In the flat layout a recording called "figures" or "metadata" collided.
    for name in ("figures", "metadata", "group"):
        assert paths.stage_dir(tmp_path, "qc", recording=name).parts[-3] == "recordings"


@pytest.mark.parametrize("bad", ["", "a/b", "..", "has space", None])
def test_unsafe_names_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        paths.stage_dir(tmp_path, "qc", recording=bad)


def test_stage_dir_requires_its_fields(tmp_path):
    with pytest.raises(ValueError):
        paths.stage_dir(tmp_path, "sua", recording="r1")
    with pytest.raises(KeyError):
        paths.stage_dir(tmp_path, "no_such_stage")


def test_path_components_are_recovered(tmp_path):
    table = paths.ProjectLayout(tmp_path, "r1", "ks").sua / "putative.parquet"
    assert paths.recording_id_from_path(table) == "r1"
    assert paths.sorter_from_path(table) == "ks"
    assert paths.recording_id_from_path(tmp_path / "elsewhere" / "x.parquet") is None


def test_old_flat_layout_is_refused(tmp_path):
    (tmp_path / "metadata").mkdir()
    paths.require_current_layout(tmp_path)  # fresh root is fine
    (tmp_path / "rec1" / "qc").mkdir(parents=True)
    (tmp_path / "group_waveform_clustering").mkdir()
    markers = paths.stale_layout_markers(tmp_path)
    assert "rec1" in markers and "group_waveform_clustering" in markers
    with pytest.raises(SystemExit, match="new, empty directory"):
        paths.require_current_layout(tmp_path)


def test_detect_sorter_prefers_the_tree_with_sua(tmp_path):
    paths.ProjectLayout(tmp_path, "r1", "kilosort4").sua.mkdir(parents=True)
    paths.ProjectLayout(tmp_path, "r1", "mountainsort5").sorting.mkdir(parents=True)
    assert paths.detect_sorter(tmp_path, "r1") == "kilosort4"
    paths.ProjectLayout(tmp_path, "r1", "mountainsort5").sua.mkdir(parents=True)
    with pytest.raises(SystemExit, match="--sorter"):
        paths.detect_sorter(tmp_path, "r1")


# --------------------------------------------------------------------------- #
# Shared manual-review gate
# --------------------------------------------------------------------------- #
def _write_metrics(sua_dir: Path, tiers: list[str]) -> Path:
    sua_dir.mkdir(parents=True, exist_ok=True)
    path = sua_dir / paths.AUTOMATIC_METRICS_NAME
    pd.DataFrame(
        {
            "recording_id": "r1",
            "unit_id": [str(index) for index in range(len(tiers))],
            "quality_tier": tiers,
        }
    ).to_parquet(path, index=False)
    return path


def _write_curated(sua_dir: Path) -> Path:
    automatic = sua_dir / paths.AUTOMATIC_METRICS_NAME
    curated = pd.read_parquet(automatic)
    curated[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(automatic)
    path = sua_dir / paths.CURATED_METRICS_NAME
    curated.to_parquet(path, index=False)
    return path


def test_manual_review_is_mandatory(tmp_path):
    """An automatic tier is a metrics screen, not a reviewed unit."""
    automatic = _write_metrics(tmp_path / "sua", ["SUA_strict", "MUA"])
    with pytest.raises(ValueError, match="manual SUA review is required"):
        resolve_quality_metrics(automatic)
    # The bypass is explicit and leaves a trace in the audit.
    resolved, audit = resolve_quality_metrics(automatic, ignore_manual_curation=True)
    assert resolved == automatic
    assert audit["manual_curation_applied"] is False
    assert audit["manual_curation_ignored"] is True
    resolved, audit = resolve_quality_metrics(automatic, require_review=False)
    assert resolved == automatic and audit["manual_curation_ignored"] is False


def test_gate_prefers_fresh_curation_whichever_path_is_passed(tmp_path):
    automatic = _write_metrics(tmp_path / "sua", ["SUA_strict", "MUA"])
    curated = _write_curated(tmp_path / "sua")
    for requested in (automatic, curated):
        resolved, audit = resolve_quality_metrics(requested)
        assert resolved == curated
        assert audit["manual_curation_applied"] is True
        assert audit["source_metrics_sha256"] == metrics_file_sha256(automatic)


def test_gate_refuses_curation_after_postprocess_reran(tmp_path):
    """The plan-time race: curation is fresh when commands are built, then
    postprocess regenerates the automatic table before the consumer runs."""
    sua_dir = tmp_path / "sua"
    automatic = _write_metrics(sua_dir, ["SUA_strict", "MUA"])
    _write_curated(sua_dir)
    resolve_quality_metrics(automatic)  # fresh at planning time
    _write_metrics(sua_dir, ["MUA", "SUA_strict", "SUA_lenient"])  # re-sort
    with pytest.raises(ValueError, match="stale"):
        resolve_quality_metrics(automatic)
    resolved, audit = resolve_quality_metrics(automatic, ignore_manual_curation=True)
    assert resolved == automatic and audit["manual_curation_ignored"] is True


def test_gate_refuses_unhashed_legacy_curation(tmp_path):
    sua_dir = tmp_path / "sua"
    automatic = _write_metrics(sua_dir, ["SUA_strict"])
    pd.read_parquet(automatic).to_parquet(sua_dir / paths.CURATED_METRICS_NAME, index=False)
    with pytest.raises(ValueError, match=SOURCE_METRICS_HASH_COLUMN):
        resolve_quality_metrics(automatic)


def test_manual_decisions_must_be_bound_to_current_metrics(tmp_path):
    sua_dir = tmp_path / "sua"
    _write_metrics(sua_dir, ["SUA_strict", "MUA"])
    with pytest.raises(ValueError, match="apply-waveform-curation"):
        require_bound_manual_decisions([sua_dir])
    _write_curated(sua_dir)
    assert len(require_bound_manual_decisions([sua_dir])) == 1
    _write_metrics(sua_dir, ["MUA", "SUA_strict"])
    with pytest.raises(ValueError, match="stale"):
        require_bound_manual_decisions([sua_dir])


def test_driver_never_chooses_the_quality_table_at_plan_time(tmp_path):
    """unit-features must receive the automatic table and run the gate itself."""
    layout = paths.ProjectLayout(tmp_path, "r1", "kilosort4")
    _write_metrics(layout.sua, ["SUA_strict"])
    _write_curated(layout.sua)
    args = argparse.Namespace(
        output_root=tmp_path,
        python="python",
        events=tmp_path / "events.csv",
        config=tmp_path / "config.yaml",
        quality_tiers="SUA_strict,SUA_lenient",
        baseline_label=None,
        ignore_manual_curation=False,
    )
    config = {"sorting": {"primary_sorter": "kilosort4", "comparison_sorters": ["mountainsort5"]}}
    commands = driver.stage_commands(
        args, "r1", tmp_path / "r1.h5", config, ["postprocess", "unit-features"]
    )
    unit_features = commands["unit-features"][0]
    passed = unit_features[unit_features.index("--quality-metrics") + 1]
    assert passed == str(layout.sua / paths.AUTOMATIC_METRICS_NAME)
    comparison = commands["sort-comparisons"][0]
    assert str(tmp_path / "recordings/r1/spikes/mountainsort5/sorting") in comparison
    # The detailed scripts receive the events table the run was started with.
    assert commands["sua-detailed"][0][-8:] == [
        "--derivatives",
        str(tmp_path),
        "--recording-id",
        "r1",
        "--sorter",
        "kilosort4",
        "--events",
        str(tmp_path / "events.csv"),
    ]
    assert commands["summary-figures"][0][-2:] == ["--events", str(tmp_path / "events.csv")]


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def test_version_has_one_source():
    assert (SKILL_DIR / "VERSION").read_text(encoding="utf-8").strip() == maxone_mea.__version__
    changelog = (SKILL_DIR / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## {maxone_mea.__version__}" in changelog


def test_manifest_records_version_and_fingerprints(tmp_path):
    table = tmp_path / "input.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(table, index=False)
    folder = tmp_path / "sorting"
    folder.mkdir()
    (folder / "spikes.npy").write_bytes(b"abc")
    manifest = tmp_path / "stage" / paths.RUN_MANIFEST_NAME
    provenance.write_run_manifest(manifest, "demo", [table, folder], {"k": 1})
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["pipeline_version"] == maxone_mea.__version__
    assert set(payload["input_fingerprints"]) == {str(table.resolve()), str(folder.resolve())}
    assert provenance.stale_manifest_inputs(manifest) == []

    pd.DataFrame({"a": [1, 3]}).to_parquet(table, index=False)
    changed = provenance.stale_manifest_inputs(manifest)
    assert [record["status"] for record in changed] == ["changed"]
    assert changed[0]["path"] == str(table.resolve())

    (folder / "spikes.npy").write_bytes(b"abcd")
    assert len(provenance.stale_manifest_inputs(manifest)) == 2


def test_removed_input_is_not_reported_as_changed(tmp_path):
    cache = tmp_path / "recording.dat"
    cache.write_bytes(b"x" * 10)
    manifest = tmp_path / "stage" / paths.RUN_MANIFEST_NAME
    provenance.write_run_manifest(manifest, "sort-prepared", [cache], {})
    cache.unlink()  # reproducible cache cleaned after sorting
    assert provenance.stale_manifest_inputs(manifest) == []


def test_missing_or_unfingerprinted_manifest_is_unverifiable(tmp_path):
    missing = provenance.stale_manifest_inputs(tmp_path / paths.RUN_MANIFEST_NAME)
    assert missing[0]["status"] == "unverifiable"
    legacy = tmp_path / paths.RUN_MANIFEST_NAME
    legacy.write_text(json.dumps({"inputs": []}), encoding="utf-8")
    assert provenance.stale_manifest_inputs(legacy)[0]["status"] == "unverifiable"


def test_git_commit_is_not_taken_from_the_working_directory(tmp_path, monkeypatch):
    """A data project's commit must never be recorded as the code version."""
    repo = tmp_path / "data_project"
    repo.mkdir()
    environment = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "PATH": __import__("os").environ["PATH"],
        "HOME": str(tmp_path),
    }
    try:
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=environment)
        (repo / "data.txt").write_text("x", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=environment)
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-q", "-m", "data"], check=True, env=environment
        )
        data_commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, env=environment
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    monkeypatch.chdir(repo)
    assert provenance.pipeline_git_commit() != data_commit


# --------------------------------------------------------------------------- #
# Upstream freshness in the driver
# --------------------------------------------------------------------------- #
CONFIG = {"sorting": {"primary_sorter": "kilosort4", "comparison_sorters": []}}


def test_skipped_intermediate_stage_is_reported():
    gaps = driver.missing_intermediate_stages(["unit-features", "sua-cluster-downstream"])
    assert ("unit-features", "network", "sua-cluster-downstream") in gaps
    assert driver.missing_intermediate_stages(list(driver.DEFAULT_STAGES)) == []
    assert driver.missing_intermediate_stages(["network"]) == []


def _materialize_chain(root: Path, reviewed: bool = True) -> paths.ProjectLayout:
    """qc -> scan-artifacts -> unit-features with real manifests."""
    layout = paths.ProjectLayout(root, "r1", "kilosort4")
    root.mkdir(parents=True, exist_ok=True)
    raw = root.parent / "raw.h5"
    raw.write_bytes(b"raw")
    for directory in (layout.qc, layout.artifacts, layout.prepared_ap, layout.sorting, layout.sua, layout.features):
        directory.mkdir(parents=True)
    channel_qc = layout.qc / "channel_qc.parquet"
    pd.DataFrame({"channel": [1]}).to_parquet(channel_qc, index=False)
    inputs = _driver_inputs(root.parent)
    events = Path(inputs[3])
    provenance.write_run_manifest(paths.run_manifest_path(layout.qc), "qc", [raw, events], CONFIG)
    bad = layout.artifacts / "bad_intervals.parquet"
    pd.DataFrame({"start_s": [0.0]}).to_parquet(bad, index=False)
    provenance.write_run_manifest(
        paths.run_manifest_path(layout.artifacts), "scan-artifacts", [raw, channel_qc, events], CONFIG
    )
    binary = layout.prepared_ap / "recording.dat"
    binary.write_bytes(b"ap")
    provenance.write_run_manifest(
        paths.run_manifest_path(layout.prepared_ap), "prepare", [raw, channel_qc, bad], CONFIG
    )
    saved = layout.sorting / "sorting"
    saved.mkdir()
    (saved / "spikes.npy").write_bytes(b"s1")
    provenance.write_run_manifest(
        paths.run_manifest_path(layout.sorting), "sort-prepared", [binary], CONFIG
    )
    metrics = _write_metrics(layout.sua, ["SUA_strict"])
    provenance.write_run_manifest(
        paths.run_manifest_path(layout.sua), "postprocess", [raw, saved, channel_qc, bad], CONFIG
    )
    spikes = layout.features / "sorted_unit_spikes.parquet"
    pd.DataFrame({"unit_id": ["0"]}).to_parquet(spikes, index=False)
    consumed = _write_curated(layout.sua) if reviewed else metrics
    provenance.write_run_manifest(
        paths.run_manifest_path(layout.features),
        "unit-features",
        [saved, bad, consumed],
        CONFIG,
        extra={"manual_curation": {"manual_curation_applied": reviewed}},
    )
    return layout


def test_fresh_upstream_passes_and_resort_is_detected(tmp_path):
    layout = _materialize_chain(tmp_path)
    assert driver.upstream_problems(["network"], tmp_path, ["r1"], CONFIG) == []
    # Re-sort without rerunning postprocess / unit-features.
    (layout.sorting / "sorting" / "spikes.npy").write_bytes(b"s2-different")
    problems = driver.upstream_problems(["network"], tmp_path, ["r1"], CONFIG)
    assert any("unit-features[r1]" in problem and "changed" in problem for problem in problems)
    assert any("postprocess[r1]" in problem for problem in problems)


def test_curation_applied_after_unit_features_is_detected(tmp_path):
    layout = _materialize_chain(tmp_path, reviewed=False)
    _write_curated(layout.sua)
    problems = driver.upstream_problems(["network"], tmp_path, ["r1"], CONFIG)
    assert any("manual waveform curation was applied" in problem for problem in problems)


def test_unverifiable_upstream_is_reported(tmp_path):
    layout = _materialize_chain(tmp_path)
    paths.run_manifest_path(layout.features).unlink()
    problems = driver.upstream_problems(["network"], tmp_path, ["r1"], CONFIG)
    assert any("unverifiable" in problem for problem in problems)


def _driver_inputs(tmp_path: Path) -> list[str]:
    recordings = tmp_path / "recordings.csv"
    raw = tmp_path / "raw.h5"
    if not raw.exists():
        raw.touch()
    pd.DataFrame({"recording_id": ["r1"], "recording_path": [str(raw)], "experimental_unit_id": ["u1"]}).to_csv(
        recordings, index=False
    )
    events = tmp_path / "events.csv"
    events.write_text("recording_id,event_id,condition,phase,start_s,stop_s\nr1,e1,A,A,0,1\n", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        "sorting:\n  primary_sorter: kilosort4\n  comparison_sorters: []\n", encoding="utf-8"
    )
    return ["--recordings", str(recordings), "--events", str(events), "--config", str(config)]


def test_driver_refuses_to_execute_on_stale_upstream(tmp_path, monkeypatch, capsys):
    derivatives = tmp_path / "derivatives"
    layout = _materialize_chain(derivatives)
    (layout.sorting / "sorting" / "spikes.npy").write_bytes(b"resorted")
    ran: list[list[str]] = []
    monkeypatch.setattr(
        driver, "_run", lambda command, execute: ran.append(command) if execute else None
    )
    arguments = [*_driver_inputs(tmp_path), "--output-root", str(derivatives), "--stages", "network"]
    # A dry run reports the problem and still prints the plan.
    assert driver.main(arguments) == 0
    assert "STALE UPSTREAM" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="out of date"):
        driver.main([*arguments, "--execute"])
    assert ran == []
    assert driver.main([*arguments, "--execute", "--allow-stale-upstream"]) == 0
    assert len(ran) == 1
    record = json.loads(paths.run_provenance_path(derivatives).read_text(encoding="utf-8"))
    assert record["runs"][-1]["status"] == "completed"
    assert record["runs"][-1]["stale_upstream_override"] is True
    assert record["runs"][-1]["pipeline_version"] == maxone_mea.__version__


def _patched_runner(monkeypatch) -> list[list[str]]:
    ran: list[list[str]] = []
    monkeypatch.setattr(
        driver, "_run", lambda command, execute: ran.append(command) if execute else None
    )
    return ran


def test_review_is_in_the_default_workflow():
    assert "export-waveform-review" in driver.DEFAULT_STAGES
    order = driver.STAGE_ORDER
    assert order.index("postprocess") < order.index("export-waveform-review")
    assert order.index("export-waveform-review") < order.index("unit-features")


def test_driver_stops_at_the_manual_review_and_resumes(tmp_path, monkeypatch, capsys):
    derivatives = tmp_path / "derivatives"
    layout = _materialize_chain(derivatives, reviewed=False)
    ran = _patched_runner(monkeypatch)
    arguments = [
        *_driver_inputs(tmp_path),
        "--output-root",
        str(derivatives),
        "--stages",
        "export-waveform-review,unit-features,network",
        "--execute",
    ]
    assert driver.main(arguments) == driver.REVIEW_PENDING_EXIT_CODE
    # Only the review page was rendered; nothing read unreviewed units.
    assert [command[3] for command in ran] == ["export-waveform-review"]
    output = capsys.readouterr().out
    assert "Manual SUA review is pending" in output and "r1: no applied review" in output
    assert "--stages unit-features,network" in output
    record = json.loads(paths.run_provenance_path(derivatives).read_text(encoding="utf-8"))
    assert record["runs"][-1]["status"] == "awaiting_manual_review"

    _write_curated(layout.sua)  # the person reviewed and applied
    ran.clear()
    resumed = [*arguments[:-2], "unit-features,network", "--execute"]
    assert driver.main(resumed) == 0
    assert [command[3] for command in ran] == ["unit-features", "network"]


def test_driver_can_bypass_the_review_only_explicitly(tmp_path, monkeypatch):
    derivatives = tmp_path / "derivatives"
    _materialize_chain(derivatives, reviewed=False)
    ran = _patched_runner(monkeypatch)
    arguments = [
        *_driver_inputs(tmp_path),
        "--output-root",
        str(derivatives),
        "--stages",
        "unit-features",
        "--execute",
        "--ignore-manual-curation",
    ]
    assert driver.main(arguments) == 0
    assert "--ignore-manual-curation" in ran[0]


def test_rerunning_postprocess_cannot_silently_discard_a_review(tmp_path, monkeypatch):
    derivatives = tmp_path / "derivatives"
    _materialize_chain(derivatives, reviewed=True)
    ran = _patched_runner(monkeypatch)
    arguments = [
        *_driver_inputs(tmp_path),
        "--output-root",
        str(derivatives),
        "--stages",
        "postprocess,export-waveform-review,unit-features",
        "--execute",
    ]
    with pytest.raises(SystemExit, match="completed manual review"):
        driver.main(arguments)
    assert ran == []
    assert driver.main([*arguments, "--discard-manual-review"]) == 0
    assert ran[0][3] == "postprocess"


def test_coupling_stages_are_opt_in_and_placed_around_the_review(tmp_path):
    assert "lfp-pac" not in driver.DEFAULT_STAGES and "spike-field" not in driver.DEFAULT_STAGES
    # PAC needs no units; spike-field reads reviewed units.
    assert "lfp-pac" not in driver.POST_REVIEW_RECORDING_STAGES
    assert "spike-field" in driver.POST_REVIEW_RECORDING_STAGES
    assert "unit-features" in driver.STAGE_PRODUCERS["spike-field"]
    layout = paths.ProjectLayout(tmp_path, "r1", "kilosort4")
    assert layout.lfp_pac == tmp_path / "recordings/r1/lfp_pac"
    assert layout.spike_field == tmp_path / "recordings/r1/spikes/kilosort4/spike_field"


def test_driver_refuses_old_layout(tmp_path):
    derivatives = tmp_path / "derivatives"
    (derivatives / "r1" / "qc").mkdir(parents=True)
    with pytest.raises(SystemExit, match="earlier pipeline output layout"):
        driver.main([*_driver_inputs(tmp_path), "--output-root", str(derivatives)])


# --------------------------------------------------------------------------- #
# Workflow scripts
# --------------------------------------------------------------------------- #
def test_workflow_scripts_take_their_location_from_arguments(tmp_path, monkeypatch):
    import analyze_sua_detailed as analyze
    import layout_cli
    import plot_summary

    for variable in ("MEA_PROJECT_ROOT", "MEA_DERIV_DIR", "MEA_RECORDING_NAME"):
        monkeypatch.setenv(variable, "/must/not/be/used")
    paths.ProjectLayout(tmp_path, "r1", "kilosort4").sua.mkdir(parents=True)
    stale_copy = tmp_path / "metadata" / "events.csv"
    stale_copy.parent.mkdir()
    stale_copy.write_text("recording_id,event_id,phase,start_s,stop_s\nr1,old,baseline_x,0,1\n")
    reviewed = tmp_path / "elsewhere" / "events_reviewed.csv"
    reviewed.parent.mkdir()
    reviewed.write_text("recording_id,event_id,phase,start_s,stop_s\nr1,new,baseline_x,0,2\n")
    base = ["--derivatives", str(tmp_path), "--recording-id", "r1"]
    with pytest.raises(SystemExit):
        layout_cli.parse_layout_args("doc", base)  # --events is required
    with pytest.raises(SystemExit, match="not found"):
        layout_cli.parse_layout_args("doc", [*base, "--events", str(tmp_path / "missing.csv")])
    layout = layout_cli.parse_layout_args("doc", [*base, "--events", str(reviewed)])
    assert layout.sorter == "kilosort4"
    # Never the copy that happens to sit under the derivatives root.
    assert layout.events == reviewed.resolve() != stale_copy
    originals = {
        module: {
            name: getattr(module, name)
            for name in ("SUA_DIR", "OUT", "REC_NAME", "DERIV", "EVENTS_PATH")
        }
        for module in (analyze, plot_summary)
    }
    try:
        analyze.configure(layout)
        plot_summary.configure(layout)
        assert analyze.SUA_DIR == layout.sua
        assert analyze.OUT == layout.sua_detailed
        assert analyze.GROUP_WAVEFORM_DIR == tmp_path.resolve() / "group/kilosort4/waveform_clustering"
        assert plot_summary.OUT == layout.summary_figures
        assert plot_summary.REC_NAME == "r1"
        assert analyze.EVENTS_PATH == plot_summary.EVENTS_PATH == reviewed.resolve()
    finally:
        for module, values in originals.items():
            for name, value in values.items():
                setattr(module, name, value)


def test_workflow_refuses_an_events_table_other_than_the_one_upstream_used(tmp_path):
    import layout_cli

    layout = _materialize_chain(tmp_path)
    used = tmp_path / "events_used.csv"
    used.write_text("recording_id,event_id,phase,start_s,stop_s\nr1,e,baseline_x,0,10\n")
    other = tmp_path / "events_other.csv"
    other.write_text("recording_id,event_id,phase,start_s,stop_s\nr1,e,baseline_x,0,99\n")
    saved = layout.sorting / "sorting"
    provenance.write_run_manifest(
        paths.run_manifest_path(layout.features), "unit-features", [saved, used], CONFIG
    )
    base = ["--derivatives", str(tmp_path), "--recording-id", "r1", "--sorter", "kilosort4"]
    layout_cli.parse_layout_args("doc", [*base, "--events", str(used)])
    with pytest.raises(SystemExit, match="not the events table unit-features was computed"):
        layout_cli.parse_layout_args("doc", [*base, "--events", str(other)])


# --------------------------------------------------------------------------- #
# Review findings: group-model inputs, decisions CSV, configuration, empty review
# --------------------------------------------------------------------------- #
from maxone_mea.waveform_review import (  # noqa: E402
    DECISION_DELETE,
    DECISION_PASS,
    applied_review_exclusions,
    curate_quality_metrics,
    require_decisions_match_applied_review,
    verify_manual_curation_freshness,
)


def _apply_review(sua_dir: Path, delete_units: set[str]) -> pd.DataFrame:
    """Write a curated table the way apply-waveform-curation does; return decisions."""
    automatic = sua_dir / paths.AUTOMATIC_METRICS_NAME
    metrics = pd.read_parquet(automatic)
    decisions = pd.DataFrame(
        {
            "unit_key": [f"r1|{unit}" for unit in metrics["unit_id"]],
            "recording_id": "r1",
            "unit_id": metrics["unit_id"],
            "manual_decision": [
                DECISION_DELETE if unit in delete_units else DECISION_PASS
                for unit in metrics["unit_id"]
            ],
        }
    )
    curated = curate_quality_metrics(metrics, decisions)
    curated[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(automatic)
    curated.to_parquet(sua_dir / paths.CURATED_METRICS_NAME, index=False)
    return decisions


def test_decisions_csv_must_match_the_applied_review(tmp_path):
    """A CSV is not trusted because a fresh curated table sits beside it."""
    sua_dir = tmp_path / "sua"
    _write_metrics(sua_dir, ["SUA_strict", "SUA_strict", "SUA_lenient"])
    applied = _apply_review(sua_dir, {"1"})
    assert applied_review_exclusions([sua_dir]) == ({"r1|1"}, {"r1"})
    assert require_decisions_match_applied_review(applied, [sua_dir]) == {"r1|1"}

    retained_again = applied.assign(manual_decision=DECISION_PASS)
    with pytest.raises(ValueError, match="does not match the review that was applied"):
        require_decisions_match_applied_review(retained_again, [sua_dir])
    another_unit = applied.assign(
        manual_decision=[DECISION_DELETE, DECISION_PASS, DECISION_PASS]
    )
    with pytest.raises(ValueError, match="does not match"):
        require_decisions_match_applied_review(another_unit, [sua_dir])
    # Rows of recordings outside the pooled set do not count either way.
    foreign = pd.concat(
        [applied, pd.DataFrame({"unit_key": ["r9|0"], "manual_decision": [DECISION_DELETE]})],
        ignore_index=True,
    )
    assert require_decisions_match_applied_review(foreign, [sua_dir]) == {"r1|1"}


def _group_model_manifest(layout: paths.ProjectLayout, decisions_path: Path) -> None:
    """Manifest with the inputs cluster-waveforms-group records."""
    waveform = layout.sua / "putative_waveform_classes.parquet"
    if not waveform.exists():
        pd.DataFrame({"unit_id": ["0"]}).to_parquet(waveform, index=False)
    provenance.write_run_manifest(
        paths.run_manifest_path(layout.group("waveform_clustering")),
        "cluster-waveforms-group",
        [
            waveform,
            decisions_path,
            layout.sua / paths.AUTOMATIC_METRICS_NAME,
            layout.sua / paths.CURATED_METRICS_NAME,
        ],
        CONFIG,
    )


def test_changed_review_makes_the_shared_waveform_model_stale(tmp_path):
    layout = _materialize_chain(tmp_path)
    decisions_path = layout.group("waveform_review") / "manual_waveform_decisions.csv"
    decisions_path.parent.mkdir(parents=True)
    _apply_review(layout.sua, set()).to_csv(decisions_path, index=False)
    _group_model_manifest(layout, decisions_path)
    selected = ["unit-features", "cluster-hierarchical-taxonomy"]
    assert driver.upstream_problems(selected, tmp_path, ["r1"], CONFIG) == []

    _apply_review(layout.sua, {"0"}).to_csv(decisions_path, index=False)  # reviewer changed their mind
    problems = driver.upstream_problems(selected, tmp_path, ["r1"], CONFIG)
    stale = [problem for problem in problems if problem.startswith("cluster-waveforms-group")]
    assert any("manual_waveform_decisions.csv" in problem for problem in stale)
    assert any(paths.CURATED_METRICS_NAME in problem for problem in stale)


def test_changed_configuration_makes_upstream_stale(tmp_path):
    _materialize_chain(tmp_path)
    assert driver.upstream_problems(["network"], tmp_path, ["r1"], CONFIG) == []
    # Section used by unit-features changed: its output no longer matches.
    changed = {**CONFIG, "features": {"burst_isi_ms": 5}}
    problems = driver.upstream_problems(["network"], tmp_path, ["r1"], changed)
    assert any(
        "unit-features[r1]" in problem and "configuration section 'features'" in problem
        for problem in problems
    )
    assert not any("postprocess[r1]" in problem for problem in problems)
    # A curation threshold reaches postprocess and everything read through it.
    curated = {**CONFIG, "curation": {"strict": {"snr_min": 9}}}
    problems = driver.upstream_problems(["network"], tmp_path, ["r1"], curated)
    assert any("postprocess[r1]" in problem and "'curation'" in problem for problem in problems)
    # A section no upstream stage of `network` reads changes nothing.
    unrelated = {**CONFIG, "lfp_pac": {"n_surrogates": 5}}
    assert driver.upstream_problems(["network"], tmp_path, ["r1"], unrelated) == []


def test_manifest_without_configuration_fingerprint_is_unverifiable(tmp_path):
    layout = _materialize_chain(tmp_path)
    manifest_path = paths.run_manifest_path(layout.features)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    del payload["config_fingerprint"]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    problems = driver.upstream_problems(["network"], tmp_path, ["r1"], CONFIG)
    assert any("no configuration fingerprint" in problem for problem in problems)


def test_group_stage_digest_config_is_fingerprinted_from_the_pipeline_config(tmp_path):
    manifest = tmp_path / paths.RUN_MANIFEST_NAME
    full = {"features": {"a": 1}, "baseline_activity_clustering": {"k": [1, 2]}}
    provenance.write_run_manifest(
        manifest, "cluster-baseline-activity", [], {"baseline_label": "b"}, pipeline_config=full
    )
    assert provenance.stale_manifest_config(manifest, full) == []
    moved = {**full, "baseline_activity_clustering": {"k": [1, 2, 3]}}
    assert [r["status"] for r in provenance.stale_manifest_config(manifest, moved)] == ["changed"]


def test_recording_without_units_has_a_valid_empty_review(tmp_path):
    """Zero rows cannot carry the hash column; that must not read as a conflict."""
    sua_dir = tmp_path / "sua"
    automatic = _write_metrics(sua_dir, [])
    curated = pd.read_parquet(automatic)
    curated[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(automatic)
    curated.to_parquet(sua_dir / paths.CURATED_METRICS_NAME, index=False)
    verify_manual_curation_freshness(sua_dir / paths.CURATED_METRICS_NAME, automatic)
    resolved, audit = resolve_quality_metrics(automatic)
    assert audit["manual_curation_applied"] is True
    # ...but an empty curated table beside a table that HAS units is not a review.
    _write_metrics(sua_dir, ["SUA_strict"])
    with pytest.raises(ValueError):
        resolve_quality_metrics(automatic)


def test_review_commands_complete_when_nothing_is_reviewable(tmp_path):
    """export + apply through the CLI for recordings with no primary-tier unit."""
    from typer.testing import CliRunner

    from maxone_mea.cli import app

    derivatives = tmp_path / "derivatives"
    for recording, tiers in (("r1", ["MUA", "noise"]), ("r2", [])):
        layout = paths.ProjectLayout(derivatives, recording, "kilosort4")
        layout.sua.mkdir(parents=True)
        metrics = pd.DataFrame(
            {
                "recording_id": recording,
                "unit_id": [str(index) for index in range(len(tiers))],
                "quality_tier": tiers,
            }
        )
        metrics.to_parquet(layout.sua / paths.AUTOMATIC_METRICS_NAME, index=False)
        metrics[["recording_id", "unit_id"]].to_parquet(
            layout.sua / "unit_waveform_features.parquet", index=False
        )
    runner = CliRunner()
    exported = runner.invoke(
        app, ["export-waveform-review", "--derivatives", str(derivatives), "--sorter", "kilosort4"]
    )
    assert exported.exit_code == 0, exported.output
    review_dir = paths.stage_dir(derivatives, "waveform_review", sorter="kilosort4")
    recordings = pd.read_csv(review_dir / "waveform_review_recordings.csv", dtype=str)
    assert set(recordings["recording_id"]) == {"r1", "r2"}
    assert set(recordings["n_reviewable_units"]) == {"0"}
    assert (review_dir / "spike_waveform_review.html").exists()

    applied = runner.invoke(
        app, ["apply-waveform-curation", "--derivatives", str(derivatives), "--sorter", "kilosort4"]
    )
    assert applied.exit_code == 0, applied.output
    layouts = [paths.ProjectLayout(derivatives, name, "kilosort4") for name in ("r1", "r2")]
    assert driver.review_pending(layouts) == []
    for layout in layouts:
        resolved, audit = resolve_quality_metrics(layout.sua / paths.AUTOMATIC_METRICS_NAME)
        assert audit["manual_curation_applied"] is True
    # Regenerating a table afterwards still invalidates the empty review.
    _write_metrics(layouts[0].sua, ["SUA_strict"])
    assert driver.review_pending(layouts) == ["r1: stale (re-sorted after the review)"]


def test_resuming_with_separately_revised_events_is_rejected(tmp_path):
    root = tmp_path / "derivatives"
    _materialize_chain(root)
    original = tmp_path / "events.csv"
    revised = tmp_path / "revised.csv"
    revised.write_bytes(original.read_bytes())
    assert not driver.upstream_problems(["vendor-mua"], root, ["r1"], CONFIG, events_path=revised)
    revised.write_text(original.read_text().replace(",0,1", ",0,2"))
    problems = driver.upstream_problems(["vendor-mua"], root, ["r1"], CONFIG, events_path=revised)
    assert any("current --events differs" in problem for problem in problems)


def test_default_sorting_reaches_review_without_comparison_sorters():
    assert "postprocess" in driver.DEFAULT_STAGES and "export-waveform-review" in driver.DEFAULT_STAGES
    assert not {"compare-sorters", "sort-comparisons"}.intersection(driver.DEFAULT_STAGES)


def test_direct_plots_refuse_a_changed_group_review_or_output(tmp_path):
    waveform = tmp_path / "waveforms.parquet"
    review = tmp_path / "review.csv"
    waveform.write_bytes(b"waveforms")
    review.write_text("pass")
    names = ["global_waveform_cluster_assignments.parquet", "global_waveform_cluster_centers.parquet",
             "global_waveform_cluster_selection_summary.parquet"]
    for name in names:
        (tmp_path / name).write_bytes(b"a")
    provenance.write_run_manifest(tmp_path / "run_manifest.json", "cluster-waveforms-group",
                                  [waveform, review], CONFIG, extra={
                                      "manual_decisions_bound_to_current_metrics": True,
                                      "output_fingerprints": {n: provenance.input_fingerprint(tmp_path / n) for n in names},
                                  })
    provenance.require_current_waveform_group(tmp_path, waveform, CONFIG)
    (tmp_path / names[0]).write_bytes(b"b")
    with pytest.raises(ValueError, match="output"):
        provenance.require_current_waveform_group(tmp_path, waveform, CONFIG)
    (tmp_path / names[0]).write_bytes(b"a")
    review.unlink()
    with pytest.raises(ValueError, match="missing input"):
        provenance.require_current_waveform_group(tmp_path, waveform, CONFIG)


def test_driver_passes_rosters_pairing_and_optional_signature_inputs(tmp_path, monkeypatch):
    args = _driver_inputs(tmp_path)
    plan = tmp_path / "plan.yaml"
    plan.write_text("baseline_label: A\n")
    commands = []
    monkeypatch.setattr(driver, "_run", lambda command, execute: commands.append(command))
    stages = "lfp,cluster-baseline-activity,cluster-hierarchical-taxonomy,sua-cluster-downstream,phenotype-signatures"
    assert driver.main([*args, "--output-root", str(tmp_path / "out"), "--stages", stages,
                        "--signature-plan", str(plan), "--paired"]) == 0
    for stage in ("cluster-baseline-activity", "cluster-hierarchical-taxonomy"):
        command = next(c for c in commands if stage in c)
        assert command[command.index("--unit-quality") + 1].endswith(paths.CURATED_METRICS_NAME)
        assert "--quality-tiers" in command
    downstream = next(c for c in commands if "sua-cluster-downstream" in c)
    assert "--paired" in downstream
    signatures = next(c for c in commands if "phenotype-signatures" in c)
    assert "--lfp-band-power" in signatures and "--hierarchical-taxonomy-classes" in signatures
