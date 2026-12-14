"""Preflight capability & feasibility inspector for frozen or in-progress AxonFlow bundles.

Runs in <0.5 s on CPU before launching downstream recipes, playbooks, or custom AI
scripts so researchers and AI agents immediately see exact group/arm/phase strings,
biological replicate counts N, pairing topology, multi-dose structure, 0-SUA slices,
pulse presence, LFP hardware eligibility, and pre-filled ready-to-run commands.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..contracts import read_table
from ..core.bundle import BUNDLE_LOCK_NAME, bundle_lock_path, load_canonical_bundle
from .baseline import BaselineAnchor
from .inference import SubjectInferenceEngine


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def _detect_healthy_and_disease_groups(groups: list[str]) -> tuple[str | None, str | None]:
    """Heuristically identify control/healthy vs disease/model groups when unambiguous."""
    if len(groups) < 2:
        return (groups[0] if groups else None), None
    healthy_tokens = (
        "sham",
        "wt",
        "wildtype",
        "wild_type",
        "healthy",
        "control",
        "ctrl",
        "naive",
        "veh",
        "vehicle",
        "saline",
    )
    healthy: str | None = None
    for tok in healthy_tokens:
        hits = [
            g
            for g in groups
            if g.strip().lower() == tok or g.strip().lower().startswith(f"{tok}_")
        ]
        if hits:
            healthy = hits[0]
            break
    if healthy is None:
        healthy = groups[0]
    disease_candidates = [g for g in groups if g != healthy]
    disease = disease_candidates[0] if disease_candidates else None
    return healthy, disease


def _detect_vehicle_and_reference_arms(arms: list[str]) -> tuple[str | None, str | None]:
    if not arms:
        return None, None
    veh_tokens = ("vehicle", "veh", "saline", "acsf", "dmso", "ctrl", "control", "sham")
    veh: str | None = None
    for tok in veh_tokens:
        hits = [a for a in arms if a.strip().lower() == tok or a.strip().lower().startswith(f"{tok}_")]
        if hits:
            veh = hits[0]
            break
    ref_tokens = ("ketamine", "ket", "positive", "pos_ctrl", "reference", "ref")
    ref: str | None = None
    for tok in ref_tokens:
        hits = [a for a in arms if a != veh and (a.strip().lower() == tok or a.strip().lower().startswith(tok))]
        if hits:
            ref = hits[0]
            break
    return veh, ref


def inspect_bundle_capabilities(
    derivatives_dir: str | Path,
    *,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
) -> dict[str, Any]:
    """Audit a locked (or metadata-initialized) `derivatives/` tree and return feasibility + CLI plan."""
    deriv = Path(derivatives_dir).expanduser().resolve()
    lock_file = bundle_lock_path(deriv)
    bundle_locked = lock_file.is_file()
    bundle_error: str | None = None
    bundle = None

    if bundle_locked:
        try:
            bundle = load_canonical_bundle(deriv, verify_hashes=True)
        except Exception as exc:
            bundle_error = str(exc)

    if bundle is not None:
        rec_df = bundle.recordings.copy()
        ev_df = bundle.events.copy()
        rec_ids = list(bundle.recording_ids)
        sorter_name = bundle.sorter
    else:
        rec_csv = deriv / "metadata" / "recordings.csv"
        ev_csv = deriv / "metadata" / "events.csv"
        if not rec_csv.is_file() or not ev_csv.is_file():
            raise FileNotFoundError(
                f"Neither {BUNDLE_LOCK_NAME} nor metadata/recordings.csv + events.csv found under {deriv}"
            )
        rec_df = read_table(rec_csv)
        ev_df = read_table(ev_csv)
        rec_ids = rec_df["recording_id"].astype(str).tolist()
        sorter_name = None

    engine = SubjectInferenceEngine(rec_df, inference_unit="auto", minimum_n_for_test=6)
    subj_col = engine.unit_source_column
    rec_work = rec_df.copy()
    rec_work["recording_id"] = rec_work["recording_id"].astype(str).str.strip()
    rec_work["group"] = (
        rec_work["group"].astype(str).str.strip() if "group" in rec_work.columns else "all"
    )
    has_arm_col = "treatment_arm" in rec_work.columns and rec_work["treatment_arm"].notna().any()
    if has_arm_col:
        rec_work["treatment_arm"] = rec_work["treatment_arm"].fillna("").astype(str).str.strip()
        arms = sorted({a for a in rec_work["treatment_arm"] if a})
    else:
        rec_work["treatment_arm"] = ""
        arms = []
    groups = sorted({g for g in rec_work["group"] if g})

    # Replicate counts per (group, treatment_arm) cell & pairing topology
    cell_counts: list[dict[str, Any]] = []
    underpowered_lt6: list[str] = []
    underpowered_lt4: list[str] = []
    min_cell_n: int | None = None
    group_cols = ["group", "treatment_arm"] if arms else ["group"]
    for keys, grp_sub in rec_work.groupby(group_cols, sort=True, observed=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        g_val = str(key_tuple[0])
        a_val = str(key_tuple[1]) if len(key_tuple) > 1 else ""
        n_subj = int(grp_sub[subj_col].astype(str).nunique())
        n_recs = int(grp_sub["recording_id"].astype(str).nunique())
        cell_lbl = f"{g_val}:{a_val}" if a_val else g_val
        cell_counts.append(
            {
                "cell": cell_lbl,
                "group": g_val,
                "treatment_arm": a_val or None,
                "n_inference_units": n_subj,
                "n_recordings": n_recs,
            }
        )
        if min_cell_n is None or n_subj < min_cell_n:
            min_cell_n = n_subj
        if n_subj < 6:
            underpowered_lt6.append(f"{cell_lbl} (n={n_subj})")
        if n_subj < 4:
            underpowered_lt4.append(f"{cell_lbl} (n={n_subj})")

    # Detect pairing across groups/arms (whether biological subjects appear in >1 cell)
    subj_cell_counts = (
        rec_work.assign(
            _cell=rec_work["group"] + (":" + rec_work["treatment_arm"] if arms else "")
        )
        .groupby(subj_col, observed=True)["_cell"]
        .nunique()
    )
    n_total_cells = len(cell_counts)
    if n_total_cells <= 1:
        pairing_topology = "single_stratum"
    elif (subj_cell_counts == n_total_cells).all():
        pairing_topology = "within_subject_paired"
    elif (subj_cell_counts > 1).any():
        pairing_topology = "partially_paired"
    else:
        pairing_topology = "independent_groups"

    # Placeholder subject ID detection
    placeholder_subjects = False
    proto_manifest = deriv / "metadata" / "protocol_table_manifest.json"
    if proto_manifest.is_file():
        try:
            placeholder_subjects = bool(
                json.loads(proto_manifest.read_text(encoding="utf-8")).get("placeholder_subject_ids_detected", False)
            )
        except (OSError, json.JSONDecodeError):
            pass

    # Phase, role, and dose inventory
    ev_work = ev_df.copy()
    if "phase" not in ev_work.columns:
        ev_work["phase"] = ev_work["condition"].astype(str)
    else:
        miss_p = ev_work["phase"].isna() | (ev_work["phase"].astype(str).str.strip() == "")
        if miss_p.any() and "condition" in ev_work.columns:
            ev_work.loc[miss_p, "phase"] = ev_work.loc[miss_p, "condition"].astype(str)
    if "role" not in ev_work.columns:
        ev_work["role"] = ""
    ev_sorted = ev_work.sort_values("start_s")

    phase_inventory: list[dict[str, Any]] = []
    drug_phases: list[str] = []
    baseline_phases: list[str] = []
    has_washout = False
    has_challenge_or_viability = False
    has_concentration = (
        "concentration_nM" in ev_work.columns
        and pd.to_numeric(ev_work["concentration_nM"], errors="coerce").gt(0).any()
    )
    for ph_name, p_grp in ev_sorted.groupby("phase", sort=False, observed=True):
        ph_str = _clean_str(ph_name)
        role_vals = sorted({_clean_str(r).lower() for r in p_grp["role"] if _clean_str(r)})
        cond_vals = sorted({_clean_str(c) for c in p_grp["condition"] if _clean_str(c)})
        conc_val = None
        if "concentration_nM" in p_grp.columns:
            c_num = pd.to_numeric(p_grp["concentration_nM"], errors="coerce").dropna()
            if not c_num.empty:
                conc_val = float(c_num.median())
        phase_inventory.append(
            {
                "phase": ph_str,
                "roles": role_vals,
                "conditions": cond_vals,
                "concentration_nM": conc_val,
                "n_recordings": int(p_grp["recording_id"].astype(str).nunique()),
            }
        )
        low_ph = ph_str.lower()
        r_set = set(role_vals)
        if "baseline" in r_set or low_ph.startswith("baseline"):
            baseline_phases.append(ph_str)
        elif r_set & {"washout", "recovery"} or low_ph.startswith(("washout", "recovery")):
            has_washout = True
        elif r_set & {"challenge_depolarizing", "viability_positive_control"} or low_ph.startswith(
            ("high_k", "highk", "kcl", "viability", "challenge")
        ):
            has_challenge_or_viability = True
        elif r_set & {"settle", "equilibration", "pre_baseline_settle"} or low_ph.startswith(
            ("settle", "equilibration", "pre_baseline_settle")
        ):
            pass
        elif r_set & {"drug", "treatment", "intervention", "pretreatment_blocker", "blocker"} or low_ph.startswith(
            ("drug", "treatment", "dose", "ket", "cmpd", "blocker")
        ):
            drug_phases.append(ph_str)

    has_baseline_anchor = False
    try:
        BaselineAnchor.from_events(ev_work)
        has_baseline_anchor = True
    except ValueError:
        has_baseline_anchor = False

    # Per-recording SUA, network, pulse, LFP, waveform inventory
    curated_sua_by_rec: dict[str, int] = {}
    zero_sua_recs: list[str] = []
    single_sua_recs: list[str] = []
    lfp_eligible_recs: list[str] = []
    network_ready_recs: list[str] = []
    waveform_ready_recs: list[str] = []
    total_pulses = 0

    if bundle is not None:
        for rid in rec_ids:
            entry = bundle.entry(rid)
            try:
                cu = bundle.curated_units(rid, quality_tiers=quality_tiers)
                n_u = int(len(cu))
            except FileNotFoundError:
                n_u = int(entry.get("n_curated_sua_units", 0))
            curated_sua_by_rec[rid] = n_u
            if n_u == 0:
                zero_sua_recs.append(rid)
            elif n_u == 1:
                single_sua_recs.append(rid)
            if bool(entry.get("lfp_eligible", False)):
                lfp_eligible_recs.append(rid)
            total_pulses += int(len(bundle.pulses(rid)))
            arts = entry.get("artifacts", {})
            if "network_summary" in arts:
                network_ready_recs.append(rid)
            if "waveform_features" in arts:
                waveform_ready_recs.append(rid)

    healthy_guess, disease_guess = _detect_healthy_and_disease_groups(groups)
    vehicle_guess, ref_arm_guess = _detect_vehicle_and_reference_arms(arms)
    recommended_min_n = 4 if (min_cell_n is not None and 4 <= min_cell_n < 6) else 6
    min_n_flag = f" --minimum-n-for-test {recommended_min_n}" if recommended_min_n != 6 else ""
    min_n_mea = f" --min-n {recommended_min_n}" if recommended_min_n != 6 else ""
    multi_dose = len(drug_phases) > 1
    proj_hint = deriv.parent if deriv.name == "derivatives" else deriv

    # Compute analysis feasibility matrix with exact pre-filled commands
    feasibility: dict[str, dict[str, Any]] = {}
    ready = bundle is not None and len(rec_ids) > 0 and len(zero_sua_recs) < len(rec_ids)

    feasibility["unified_comparison"] = {
        "feasible": bool(ready and has_baseline_anchor),
        "reason": (
            "Ready: locks one uniform methodology (reducer, baseline transform, detrend, test family, FDR) across all groups/arms."
            if (ready and has_baseline_anchor)
            else "Requires locked bundle with curated SUA units and a declared baseline phase."
        ),
        "recommended_cli": (
            f"axonflow-agent compare --derivatives {deriv} --output-dir {proj_hint / 'custom_analysis' / 'unified_comparison'}"
            + (f" --vehicle-arm {vehicle_guess}" if vehicle_guess else "")
            + min_n_flag
        ),
    }

    feasibility["publication_atlas"] = {
        "feasible": bool(ready),
        "reason": (
            "Ready: generates 4-figure 300-DPI publication atlas (Raster+PSTH, Waveform+Array, Multi-Group Dashboard, Network+STTC)."
            if ready
            else "Requires locked bundle with >=1 curated SUA unit."
        ),
        "recommended_cli": (
            f"axonflow-agent plot-atlas --derivatives {deriv} --output-dir {proj_hint / 'custom_analysis' / 'publication_atlas'}"
            + min_n_flag
        ),
    }

    feasibility["washin_washout"] = {
        "feasible": bool(ready and has_baseline_anchor and len(phase_inventory) >= 2),
        "reason": "Standard longitudinal pharmacology recipe." if (ready and has_baseline_anchor) else "Requires locked bundle + baseline + >=1 post phase.",
        "recommended_cli": f"mea analyze {proj_hint} --recipe washin-washout{min_n_mea}",
    }

    feasibility["dose_response"] = {
        "feasible": bool(ready and has_baseline_anchor and (has_concentration or multi_dose)),
        "reason": (
            f"Detected {len(drug_phases)} drug phases (concentration_nM present={has_concentration})."
            if (has_concentration or multi_dose)
            else "Single drug phase without concentration_nM ladder."
        ),
        "recommended_cli": f"mea analyze {proj_hint} --recipe dose-response{min_n_mea}",
    }

    feasibility["blocker_challenge"] = {
        "feasible": bool(ready and (total_pulses > 0 or has_challenge_or_viability)),
        "reason": (
            f"Pulse-evoked mode ready ({total_pulses} pulses)."
            if total_pulses > 0
            else (
                "Chemical challenge kinetics mode ready (High-K+/viability challenge detected)."
                if has_challenge_or_viability
                else "No stimulus pulses or depolarizing challenge phase detected."
            )
        ),
        "recommended_cli": f"mea analyze {proj_hint} --recipe blocker-challenge{min_n_mea}",
    }

    pkpd_phase_flag = " --drug-phase all" if multi_dose else ""
    feasibility["sliding_pkpd"] = {
        "feasible": bool(ready and has_baseline_anchor and len(drug_phases) >= 1),
        "reason": (
            f"Multi-dose cohort ({len(drug_phases)} drug phases: {', '.join(drug_phases)}); pass `--drug-phase all` or a single phase name."
            if multi_dose
            else (
                "Ready for 30 s sliding-window onset/plateau/washout kinetics."
                if len(drug_phases) == 1
                else "No drug phase detected in events.csv."
            )
        ),
        "recommended_cli": (
            f"axonflow-agent sliding-pkpd --derivatives {deriv} --output-dir {proj_hint / 'custom_analysis' / 'pkpd'}"
            f"{pkpd_phase_flag}"
            + (f" --vehicle-arm {vehicle_guess}" if vehicle_guess else "")
            + min_n_flag
        ),
    }

    has_spatial_pairs = any(n >= 2 for n in curated_sua_by_rec.values())
    feasibility["spatial_coupling"] = {
        "feasible": bool(ready and has_spatial_pairs),
        "reason": (
            "Ready for rotation/translation-invariant distance-binned STTC C(d) and active spatial radius."
            if has_spatial_pairs
            else "Requires >=2 curated SUA units in at least one recording."
        ),
        "recommended_cli": (
            f"axonflow-agent spatial-coupling --derivatives {deriv} --output-dir {proj_hint / 'custom_analysis' / 'spatial_coupling'}"
            + min_n_flag
        ),
    }

    rescue_feasible = bool(ready and has_baseline_anchor and len(groups) >= 2 and len(drug_phases) >= 1)
    rescue_cli_parts = [
        f"axonflow-agent rescue-screen --derivatives {deriv} --output-dir {proj_hint / 'custom_analysis' / 'rescue_screen'}"
    ]
    if healthy_guess:
        rescue_cli_parts.append(f"--healthy-group {healthy_guess}")
    if disease_guess:
        rescue_cli_parts.append(f"--disease-group {disease_guess}")
    if vehicle_guess:
        rescue_cli_parts.append(f"--vehicle-arm {vehicle_guess}")
    rescue_cli_parts.append(f"--reference-rescue-arm {ref_arm_guess or 'none'}")
    if multi_dose:
        rescue_cli_parts.append("--post-phase all")
    if min_n_flag:
        rescue_cli_parts.append(min_n_flag.strip())
    feasibility["rescue_screen"] = {
        "feasible": rescue_feasible,
        "reason": (
            f"Ready with healthy={healthy_guess!r}, disease={disease_guess!r}, vehicle={vehicle_guess!r}, reference={ref_arm_guess or 'none'!r}"
            + (f" across {len(drug_phases)} drug phases." if multi_dose else ".")
            if rescue_feasible
            else "Requires >=2 groups (e.g. Healthy vs Disease), baseline phase, and >=1 post-treatment phase."
        ),
        "recommended_cli": " ".join(rescue_cli_parts),
    }

    feasibility["lfp_analysis"] = {
        "feasible": bool(len(lfp_eligible_recs) > 0),
        "reason": (
            f"{len(lfp_eligible_recs)}/{len(rec_ids)} recording(s) pass hardware_hpf_hz <= 5 Hz gate."
            if lfp_eligible_recs
            else "Physically invalid / skipped: 0 recordings pass hardware_hpf_hz <= 5 Hz gate (300 Hz AP HPF)."
        ),
        "recommended_cli": "Standard LFP already generated during `mea precheck` when eligible.",
    }

    warnings_list: list[str] = []
    if not bundle_locked:
        warnings_list.append("bundle_lock.json is not yet frozen; run `mea upstream` + `mea resume` first.")
    if bundle_error:
        warnings_list.append(f"bundle_lock.json verification failed: {bundle_error}")
    if placeholder_subjects:
        warnings_list.append("Placeholder subject_id values (ANIMAL_001..N) detected; verify true donor/animal IDs.")
    if underpowered_lt6:
        warnings_list.append(
            f"Small biological sample size (N < 6) in cells: {', '.join(underpowered_lt6)}. "
            "Inferential p-values default to NaN below N=6 (descriptive effect sizes are always reported; "
            "if N >= 4, you may pass `--minimum-n-for-test 4`)."
        )
    if multi_dose:
        warnings_list.append(
            f"Multi-dose protocol detected ({len(drug_phases)} drug phases: {', '.join(drug_phases)}). "
            "Pass `--drug-phase all` (sliding-pkpd) or `--post-phase all` (rescue-screen), or select a specific phase."
        )
    if zero_sua_recs:
        warnings_list.append(f"{len(zero_sua_recs)} recording(s) have 0 curated SUA units: {zero_sua_recs[:5]}.")
    if bundle is not None and len(network_ready_recs) < len(rec_ids):
        warnings_list.append(
            f"Network burst/STTC summaries precomputed for {len(network_ready_recs)}/{len(rec_ids)} recordings "
            "(downstream playbooks and `mea resume --with-network` compute these automatically)."
        )

    return {
        "derivatives_dir": str(deriv),
        "bundle_locked": bool(bundle_locked and bundle is not None),
        "bundle_error": bundle_error,
        "sorter": sorter_name,
        "inference_unit_type": engine.inference_unit_type,
        "n_recordings": len(rec_ids),
        "n_inference_units": int(rec_work[subj_col].astype(str).nunique()),
        "groups": groups,
        "treatment_arms": arms,
        "detected_healthy_group": healthy_guess,
        "detected_disease_group": disease_guess,
        "detected_vehicle_arm": vehicle_guess,
        "detected_reference_rescue_arm": ref_arm_guess,
        "pairing_topology": pairing_topology,
        "cell_replicate_counts": cell_counts,
        "underpowered_cells_n_lt_6": underpowered_lt6,
        "underpowered_cells_n_lt_4": underpowered_lt4,
        "phases": phase_inventory,
        "baseline_phases": baseline_phases,
        "drug_phases": drug_phases,
        "is_multi_dose": multi_dose,
        "has_washout": has_washout,
        "has_challenge_or_viability": has_challenge_or_viability,
        "has_concentration_nM": bool(has_concentration),
        "total_stim_pulses": int(total_pulses),
        "curated_sua_by_recording": curated_sua_by_rec,
        "zero_sua_recordings": zero_sua_recs,
        "single_sua_recordings": single_sua_recs,
        "lfp_eligible_recordings": lfp_eligible_recs,
        "network_ready_recordings": network_ready_recs,
        "waveform_ready_recordings": waveform_ready_recs,
        "warnings": warnings_list,
        "feasibility": feasibility,
    }


def format_bundle_inspection_markdown(report: dict[str, Any]) -> str:
    """Render a concise, structured Markdown feasibility summary for terminal or chat output."""
    lines = [
        "# AxonFlow Bundle Preflight & Feasibility Audit",
        "",
        f"- **Derivatives**: `{report['derivatives_dir']}`",
        f"- **Bundle Lock**: `{'VERIFIED' if report['bundle_locked'] else 'UNLOCKED / INVALID'}` (sorter: `{report.get('sorter') or 'n/a'}`)",
        f"- **Biological Replicates**: `{report['n_inference_units']}` `{report['inference_unit_type']}`(s) across `{report['n_recordings']}` recording(s) | Pairing: `{report['pairing_topology']}`",
        f"- **Groups**: `{report['groups']}` | **Treatment Arms**: `{report['treatment_arms'] or ['(none)']}`",
        f"- **Phases**: `{[p['phase'] for p in report['phases']]}` | Multi-dose: `{report['is_multi_dose']}` | Pulses: `{report['total_stim_pulses']}` | LFP-eligible: `{len(report['lfp_eligible_recordings'])}/{report['n_recordings']}`",
        "",
        "## Cohort Replicate Matrix",
        "",
        "| Cell (`group:arm`) | Biological N | Recordings |",
        "| :--- | ---: | ---: |",
    ]
    for cell in report["cell_replicate_counts"]:
        lines.append(f"| `{cell['cell']}` | {cell['n_inference_units']} | {cell['n_recordings']} |")

    if report["warnings"]:
        lines.extend(["", "## Preflight Advisories", ""])
        for warn in report["warnings"]:
            lines.append(f"- {warn}")

    lines.extend(["", "## Analysis Feasibility & Pre-Filled Commands", ""])
    lines.append("| Analysis | Status | Notes / Pre-Filled Command |")
    lines.append("| :--- | :--- | :--- |")
    for name, info in report["feasibility"].items():
        badge = "READY" if info["feasible"] else "NOT APPLICABLE"
        lines.append(f"| `{name}` | **{badge}** | {info['reason']} `<br>` `{info['recommended_cli']}` |")
    return "\n".join(lines) + "\n"


__all__ = [
    "format_bundle_inspection_markdown",
    "inspect_bundle_capabilities",
]
