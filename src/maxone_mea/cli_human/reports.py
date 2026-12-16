"""Self-contained offline HTML reports (`qc_report.html`, `summary_report.html`) and `methods_draft.md`.

Generates clean, single-file HTML dashboards with inline CSS and inline SVG
sparklines/figures (zero external CDN requests) so researchers on remote Linux
GPU servers or air-gapped workstations can inspect QC, MUA drift, artifact
triage, statistical tables, and auto-populated publication Methods drafts.
"""

from __future__ import annotations

from html import escape
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from ..contracts import read_table
from ..paths import list_recording_ids, run_manifest_path


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

_SHARED_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
       background: #f8fafc; color: #0f172a; margin: 0; padding: 28px 36px; line-height: 1.55; }
.container { max-width: 1240px; margin: 0 auto; }
h1 { font-size: 24px; margin: 0 0 6px 0; color: #0f172a; }
h2 { font-size: 18px; margin: 28px 0 12px 0; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }
h3 { font-size: 15px; margin: 18px 0 8px 0; color: #1e293b; }
.subtitle { color: #475569; font-size: 13.5px; margin-bottom: 20px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 22px; }
.card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.card .k { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em; }
.card .v { font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }
table { width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; font-size: 13px; margin-bottom: 18px; }
th { background: #f1f5f9; text-align: left; padding: 9px 12px; font-weight: 600; color: #334155; border-bottom: 1px solid #cbd5e1; }
td { padding: 8px 12px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }
tr:last-child td { border-bottom: none; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
.b-ok { background: #dcfce7; color: #166534; }
.b-warn { background: #fef3c7; color: #92400e; }
.b-err { background: #fee2e2; color: #991b1b; }
.b-info { background: #dbeafe; color: #1e40af; }
.b-muted { background: #f1f5f9; color: #475569; }
.alert { padding: 12px 16px; border-radius: 8px; margin: 14px 0; font-size: 13.5px; }
.alert-warn { background: #fffbeb; border-left: 4px solid #f59e0b; color: #78350f; }
.alert-danger { background: #fef2f2; border-left: 4px solid #dc2626; color: #7f1d1d; }
.alert-info { background: #eff6ff; border-left: 4px solid #3b82f6; color: #1e3a8a; }
pre.methods { background: #0f172a; color: #f8fafc; padding: 18px; border-radius: 8px; white-space: pre-wrap; font-size: 12.8px; line-height: 1.6; }
.fig-box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; margin: 12px 0; overflow-x: auto; }
"""


def _read_json_safe(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


_SVG_BLOCKED_TAGS = frozenset(
    {
        "script",
        "foreignobject",
        "iframe",
        "object",
        "embed",
        "audio",
        "video",
        "canvas",
        "applet",
        "meta",
        "link",
        "base",
        "set",
        "animate",
        "animatemotion",
        "animatetransform",
        "animatecolor",
        "handler",
        "listener",
    }
)
_XML_PROLOG_RE = re.compile(
    r"^\s*(?:<\?xml\b[^>]*\?>\s*|<!DOCTYPE\b[^>\[]*(?:\[[^\]]*\])?\s*>\s*)*",
    re.IGNORECASE | re.DOTALL,
)
_URL_CALL_RE = re.compile(r"url\(\s*['\"]?([^)'\"]+)['\"]?\s*\)", re.IGNORECASE)
_UNSAFE_STYLE_RE = re.compile(
    r"(?:expression\s*\(|javascript\s*:|image-set\s*\(|@import|@font-face|@charset|@namespace|behavior\s*:|\\)",
    re.IGNORECASE,
)
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_SAFE_SCOPED_URL_RE = re.compile(r"url\(\s*#[A-Za-z0-9_.-]+\s*\)", re.IGNORECASE)


def _xml_local_name(tag_or_attr: str) -> str:
    if "}" in tag_or_attr:
        return tag_or_attr.rsplit("}", 1)[-1].lower()
    return tag_or_attr.lower()


def _sanitize_and_scope_svg(svg_text: str, prefix: str) -> str:
    """XML-parse, strip unsafe tags/attributes/external URLs, and scope SVG IDs to prevent XSS & collisions."""
    if re.search(r"<!\s*ENTITY\b", svg_text, re.IGNORECASE):
        raise ValueError("Refusing inline SVG containing unsafe XML ENTITY declaration")
    stripped = _XML_PROLOG_RE.sub("", svg_text).strip()
    if not stripped:
        return ""
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError as exc:
        raise ValueError(f"Refusing malformed inline SVG: {exc}") from exc
    if _xml_local_name(root.tag) != "svg":
        raise ValueError(f"Inline SVG root element must be <svg>, found <{_xml_local_name(root.tag)}>")

    safe_prefix = re.sub(r"[^A-Za-z0-9_-]", "_", str(prefix))
    orig_ids: set[str] = {
        str(el.attrib[k])
        for el in root.iter()
        for k in el.attrib
        if _xml_local_name(k) == "id" and str(el.attrib[k]).strip()
    }
    root_orig_id = next(
        (str(root.attrib[k]).strip() for k in root.attrib if _xml_local_name(k) == "id" and str(root.attrib[k]).strip()),
        "",
    )
    svg_root_scoped_id = f"{safe_prefix}_{root_orig_id}" if root_orig_id else f"{safe_prefix}_svg_root"
    id_selector_re = (
        re.compile(
            r"#(" + "|".join(re.escape(i) for i in sorted(orig_ids, key=len, reverse=True)) + r")(?![A-Za-z0-9_-])"
        )
        if orig_ids
        else None
    )

    def _scope_url_refs(val: str) -> tuple[str, bool]:
        """Allow only internal `#id` url(...) references and prefix them; reject external/data/js URLs."""
        if "\\" in val:
            return "", False
        ok = True

        def _repl(match: re.Match[str]) -> str:
            nonlocal ok
            target = match.group(1).strip()
            if not target.startswith("#") or len(target) <= 1 or not re.fullmatch(r"#[A-Za-z0-9_.-]+", target):
                ok = False
                return ""
            return f"url(#{safe_prefix}_{target[1:]})"

        rewritten = _URL_CALL_RE.sub(_repl, val)
        remainder = _SAFE_SCOPED_URL_RE.sub("", rewritten)
        if "url(" in remainder.lower():
            return "", False
        return rewritten, ok

    def _scope_css_block(css_text: str) -> str | None:
        cleaned_css = _CSS_COMMENT_RE.sub("", css_text)
        if _UNSAFE_STYLE_RE.search(cleaned_css):
            return None
        rewritten_css, ok = _scope_url_refs(cleaned_css)
        if not ok:
            return None
        if id_selector_re is not None:
            rewritten_css = id_selector_re.sub(
                lambda m: f"#{safe_prefix}_{m.group(1)}", rewritten_css
            )

        root_sel_prefix_re = re.compile(
            rf"^#{re.escape(svg_root_scoped_id)}(?:$|[\s.:\[>+~])"
        )

        def _scope_rules(block_text: str) -> str | None:
            out_chunks: list[str] = []
            pos = 0
            n = len(block_text)
            while pos < n:
                while pos < n and block_text[pos].isspace():
                    pos += 1
                if pos >= n:
                    break
                brace_open = block_text.find("{", pos)
                brace_close_early = block_text.find("}", pos)
                if brace_close_early != -1 and (brace_open == -1 or brace_close_early < brace_open):
                    return None
                if brace_open == -1:
                    trailing = block_text[pos:].strip()
                    if trailing:
                        return None
                    break
                header = block_text[pos:brace_open].strip()
                if not header:
                    return None
                depth = 1
                idx = brace_open + 1
                in_quote: str | None = None
                while idx < n and depth > 0:
                    ch = block_text[idx]
                    if in_quote is not None:
                        if ch == in_quote:
                            in_quote = None
                    elif ch in {"'", '"'}:
                        in_quote = ch
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                    idx += 1
                if depth != 0 or in_quote is not None:
                    return None
                body = block_text[brace_open + 1 : idx - 1]
                pos = idx
                if header.startswith("@"):
                    if not re.match(r"^@(?:media|supports)\b", header, re.IGNORECASE) or ";" in header:
                        return None
                    inner_scoped = _scope_rules(body)
                    if inner_scoped is None:
                        return None
                    out_chunks.append(f"{header} {{{inner_scoped}}}")
                else:
                    if "@" in header or ";" in header or "{" in body or "}" in body:
                        return None
                    parts: list[str] = []
                    for raw_sel in header.split(","):
                        s = raw_sel.strip()
                        if not s:
                            continue
                        if root_sel_prefix_re.match(s):
                            parts.append(s)
                        else:
                            parts.append(f"#{svg_root_scoped_id} {s}")
                    if not parts:
                        return None
                    out_chunks.append(f"{', '.join(parts)} {{{body}}}")
            return "\n".join(out_chunks)

        return _scope_rules(rewritten_css)

    def _clean_element(elem: ET.Element) -> None:
        # Remove blocked child elements recursively and sanitize inline <style> blocks
        for child in list(elem):
            child_local = _xml_local_name(child.tag)
            if child_local in _SVG_BLOCKED_TAGS:
                elem.remove(child)
            elif child_local == "style":
                css_text = "".join(child.itertext())
                scoped_css = _scope_css_block(css_text)
                if scoped_css is None:
                    elem.remove(child)
                    continue
                for sub in list(child):
                    child.remove(sub)
                child.text = scoped_css
                for attr_name in list(child.attrib.keys()):
                    if _xml_local_name(attr_name).startswith("on") or _xml_local_name(attr_name) in {"href", "src"}:
                        del child.attrib[attr_name]
            else:
                _clean_element(child)

        # Whitelist/sanitize attributes
        for attr_name in list(elem.attrib.keys()):
            local = _xml_local_name(attr_name)
            val = str(elem.attrib[attr_name])
            if local.startswith("on") or local == "src":
                del elem.attrib[attr_name]
                continue
            if local == "href":
                sval = val.strip()
                if sval.startswith("#") and len(sval) > 1:
                    elem.attrib[attr_name] = f"#{safe_prefix}_{sval[1:]}"
                else:
                    del elem.attrib[attr_name]
                continue
            if local == "style":
                cleaned_style = _CSS_COMMENT_RE.sub("", val)
                if _UNSAFE_STYLE_RE.search(cleaned_style):
                    del elem.attrib[attr_name]
                    continue
                rewritten, ok = _scope_url_refs(cleaned_style)
                if not ok:
                    del elem.attrib[attr_name]
                else:
                    elem.attrib[attr_name] = rewritten
                continue
            if local == "id":
                elem.attrib[attr_name] = f"{safe_prefix}_{val}"
                continue
            if "url(" in val.lower():
                rewritten, ok = _scope_url_refs(val)
                if not ok:
                    del elem.attrib[attr_name]
                else:
                    elem.attrib[attr_name] = rewritten
            elif "javascript:" in val.lower():
                del elem.attrib[attr_name]

    _clean_element(root)
    if not any(_xml_local_name(k) == "id" for k in root.attrib):
        root.attrib["id"] = svg_root_scoped_id
    return ET.tostring(root, encoding="unicode")


def _inline_sparkline_svg(values_a: list[float], values_b: list[float] | None = None, width: int = 150, height: int = 36) -> str:
    """Draw a compact normalized inline SVG sparkline for MUA & Spike Amplitude trajectories."""
    arr_a = pd.to_numeric(pd.Series(list(values_a), dtype="object"), errors="coerce").to_numpy(float)
    clean_a = arr_a[np.isfinite(arr_a)]
    if len(clean_a) < 2:
        return '<span style="color:#94a3b8;font-size:11px;">—</span>'

    def _poly(vals: list[float], color: str) -> str:
        arr = pd.to_numeric(pd.Series(list(vals), dtype="object"), errors="coerce").to_numpy(float)
        valid = np.isfinite(arr)
        if np.count_nonzero(valid) < 2:
            return ""
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        span = hi - lo if hi > lo else max(1.0, abs(hi))
        pts = []
        for idx, val in enumerate(arr):
            if not np.isfinite(val):
                continue
            x = 4 + (width - 8) * (idx / max(1, len(arr) - 1))
            y = (height - 5) - (height - 10) * ((val - lo) / span)
            pts.append(f"{x:.1f},{y:.1f}")
        return f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{" ".join(pts)}"/>'

    line_a = _poly(values_a, "#2563eb")
    line_b = _poly(values_b, "#dc2626") if values_b else ""
    return f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">{line_a}{line_b}</svg>'


def _drift_badge(status: str | None) -> str:
    if not status:
        return '<span class="badge b-muted">Not run</span>'
    if status == "STABLE":
        return '<span class="badge b-ok">STABLE</span>'
    if status == "Z_AXIS_COUPLING_DECAY":
        return '<span class="badge b-warn">Z-Axis Coupling Decay</span>'
    if status == "XY_MECHANICAL_SHIFT":
        return '<span class="badge b-err">XY Mechanical Shift</span>'
    if status == "THRESHOLD_NOISE_DRIFT":
        return '<span class="badge b-warn">Noise Threshold Drift</span>'
    if status == "TRUE_ACTIVITY_RUNDOWN_OR_MODULATION":
        return '<span class="badge b-info">Activity Rundown / Modulation</span>'
    return f'<span class="badge b-muted">{escape(str(status))}</span>'


def _has_placeholder_subject_ids(root: Path) -> bool:
    manifest = _read_json_safe(root / "metadata" / "protocol_table_manifest.json")
    return bool(manifest.get("placeholder_subject_ids_detected", False))


def _phase_review_warning(root: Path) -> str:
    from ..core.bundle import _require_reviewed_events

    path = root / "metadata" / "events.csv"
    if not path.is_file():
        return ""
    try:
        _require_reviewed_events(pd.read_csv(path))
    except (ValueError, OSError, KeyError) as exc:
        return f"Exploratory QC only. Phase review incomplete. {exc}"
    return ""


def generate_qc_report_html(
    derivatives: str | Path,
    *,
    output_path: str | Path | None = None,
) -> Path:
    """Build single-file English `qc_report.html` summarizing QC, closed-loop demotion, drift, and LFP gates."""
    root = Path(derivatives).expanduser().resolve()
    out_file = Path(output_path).expanduser().resolve() if output_path else (root / "qc_report.html")
    rec_ids = list_recording_ids(root)

    rows_html: list[str] = []
    candidate_rows_html: list[str] = []
    n_lfp_ok = 0
    n_drift_warn = 0
    total_demoted = 0

    for rid in rec_ids:
        rec_root = root / "recordings" / rid
        qc_sum = _read_json_safe(rec_root / "qc" / "qc_summary.json")
        art_sum = _read_json_safe(rec_root / "artifacts" / "artifact_scan_summary.json")
        drift_sum = _read_json_safe(rec_root / "drift_audit" / "drift_audit_summary.json")
        lfp_elig = _read_json_safe(rec_root / "lfp" / "lfp_eligibility.json")

        dur_s = art_sum.get("scan_duration_s") or qc_sum.get("duration_s") or 0.0
        n_ch = int(qc_sum.get("n_channels", 0) or 0)
        n_good_init = int(qc_sum.get("n_good_channels", 0) or 0)
        demotion = art_sum.get("closed_loop_demotion") or {}
        n_demoted = int(demotion.get("n_demoted_channels", 0))
        total_demoted += n_demoted
        n_good_final = int(demotion.get("n_good_channels_after", n_good_init))
        saved_frac = float(demotion.get("saved_common_recording_fraction", 0.0))

        shared_bad_pct = float(art_sum.get("shared_bad_fraction", 0.0)) * 100.0
        local_bad_pct = float(art_sum.get("additional_local_bad_fraction", 0.0)) * 100.0

        if lfp_elig.get("eligible"):
            n_lfp_ok += 1
            lfp_badge = f'<span class="badge b-ok">Eligible ({escape(str(lfp_elig.get("hardware_hpf_hz", "?")))} Hz)</span>'
        elif lfp_elig:
            lfp_badge = f'<span class="badge b-muted">AP-only ({escape(str(lfp_elig.get("hardware_hpf_hz", "?")))} Hz HPF)</span>'
        else:
            lfp_badge = '<span class="badge b-muted">Not evaluated</span>'

        d_status = drift_sum.get("primary_status")
        if d_status in {"Z_AXIS_COUPLING_DECAY", "XY_MECHANICAL_SHIFT", "THRESHOLD_NOISE_DRIFT"}:
            n_drift_warn += 1

        spark = '<span style="color:#94a3b8;font-size:11px;">—</span>'
        drift_table_path = rec_root / "drift_audit" / "recording_drift_audit.parquet"
        if drift_table_path.is_file():
            ddf = read_table(drift_table_path)
            if not ddf.empty and "offline_mua_fixed_5sigma_hz" in ddf.columns:
                spark = _inline_sparkline_svg(
                    ddf["offline_mua_fixed_5sigma_hz"].tolist(),
                    ddf["spike_amp_p90"].tolist() if "spike_amp_p90" in ddf.columns else None,
                )

        demote_txt = (
            f"-{n_demoted} ch (saved {saved_frac*100:.1f}% time)"
            if n_demoted > 0
            else "0"
        )
        rows_html.append(
            f"<tr>"
            f"<td><b>{escape(rid)}</b></td>"
            f"<td>{float(dur_s)/60.0:.1f} min ({float(dur_s):.1f}s)</td>"
            f"<td>{n_good_final} / {n_ch}</td>"
            f"<td>{escape(demote_txt)}</td>"
            f"<td>{shared_bad_pct:.2f}% / +{local_bad_pct:.2f}%</td>"
            f"<td>{lfp_badge}</td>"
            f"<td>{_drift_badge(d_status)}</td>"
            f"<td>{spark}</td>"
            f"</tr>"
        )

        # Top non-saturating common-mode candidates for human inspection
        cand_path = rec_root / "artifacts" / "artifact_candidate_bins.parquet"
        if cand_path.is_file():
            cdf = read_table(cand_path)
            if not cdf.empty and "source" in cdf.columns:
                vscan = cdf.loc[cdf["source"] == "voltage_scan"].copy()
                if not vscan.empty and "max_common_median_sigma" in vscan.columns:
                    top_v = vscan.sort_values("max_common_median_sigma", ascending=False).head(5)
                    for r in top_v.itertuples(index=False):
                        t_cls = str(getattr(r, "triage_class", "unknown"))
                        cls_badge = (
                            '<span class="badge b-info">Likely Biological Network Burst</span>'
                            if t_cls == "likely_biological_burst"
                            else (
                                '<span class="badge b-warn">Likely Perfusion / Motion Artifact</span>'
                                if t_cls == "likely_non_biological_artifact"
                                else '<span class="badge b-muted">Within one ADC count · uncertain</span>'
                                if t_cls == "adc_resolution_limited"
                                else f'<span class="badge b-muted">{escape(t_cls)}</span>'
                            )
                        )
                        hf_occ = getattr(r, "hf_spike_occupancy", np.nan)
                        hf_str = f"{float(hf_occ)*100:.1f}%" if pd.notna(hf_occ) else "—"
                        candidate_rows_html.append(
                            f"<tr><td>{escape(rid)}</td>"
                            f"<td>{float(r.start_s):.2f} – {float(r.stop_s):.2f} s</td>"
                            f"<td>{float(r.max_common_median_sigma):.1f} σ</td>"
                            f"<td>{hf_str}</td>"
                            f"<td>{cls_badge}</td></tr>"
                        )

    cand_section = (
        "<table><thead><tr><th>Recording ID</th><th>Time Window</th><th>Peak Common-Mode Shift</th>"
        "<th>HF Async Spike Occupancy</th><th>Physical Triage</th></tr></thead><tbody>"
        + "".join(candidate_rows_html)
        + "</tbody></table>"
        if candidate_rows_html
        else '<p style="color:#64748b;font-size:13px;">No high-amplitude non-saturating cross-channel common-mode candidate events detected.</p>'
    )

    placeholder_banner = (
        '<div class="alert alert-warn"><b>Biological Replicate Check (Placeholder Subject IDs):</b> '
        '<code>metadata/recordings.csv</code> still uses sequential default placeholder <code>subject_id</code> values (<code>ANIMAL_001..N</code>). '
        'If multiple slices or recordings come from the same animal/donor, update <code>experiment_sheet.xlsx</code> with true donor IDs to avoid slice-level pseudoreplication.</div>'
        if _has_placeholder_subject_ids(root)
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MaxOne MEA Pre-Sorting QC &amp; Drift Audit Report</title>
<style>{_SHARED_CSS}</style>
</head>
<body>
<div class="container">
  <h1>MaxOne MEA Pre-Sorting QC &amp; Drift Audit Report (Pre-Sorting QC)</h1>
  <div class="subtitle">Output directory: {escape(str(root))} · Verify good-channel yield, closed-loop bad-channel demotion, and MUA drift diagnostics before launching multi-hour GPU spike sorting</div>
  {placeholder_banner}
  <strong style="color:#9a3412">{escape(_phase_review_warning(root))}</strong>

  <div class="cards">
    <div class="card"><div class="k">Scanned Recordings</div><div class="v">{len(rec_ids)}</div></div>
    <div class="card"><div class="k">Closed-Loop Demoted Channels</div><div class="v">{total_demoted}</div></div>
    <div class="card"><div class="k">Standard LFP Eligible</div><div class="v">{n_lfp_ok} / {len(rec_ids)}</div></div>
    <div class="card"><div class="k">Drift / Coupling Alerts</div><div class="v">{n_drift_warn}</div></div>
  </div>

  <div class="alert alert-info">
    <b>Sparkline Legend:</b> In the right-hand trajectory sparkline, <span style="color:#2563eb;font-weight:600;">blue is fixed 5σ offline MUA rate</span> and <span style="color:#dc2626;font-weight:600;">red is spike amplitude p90</span>. Synchronous decay of both with stable half-width suggests Z-axis tissue-coupling drift; consider rundown detrending or time-matched Vehicle DiD downstream.
  </div>

  <h2>1. Per-Recording Channel QC, Masks, and Drift Overview</h2>
  <table>
    <thead>
      <tr>
        <th>Recording ID</th><th>Scanned Duration</th><th>Final Good / Total Ch</th><th>Closed-Loop Demotion</th>
        <th>Shared Mask / Local Mask</th><th>LFP Hardware Gate</th><th>Longitudinal Drift Verdict</th><th>MUA (Blue) / Amp (Red)</th>
      </tr>
    </thead>
    <tbody>{"".join(rows_html) or '<tr><td colspan="8">No recordings found</td></tr>'}</tbody>
  </table>

  <h2>2. Non-Saturating Cross-Channel Candidate Events (Biological Burst vs. Perfusion/Motion Artifact)</h2>
  {cand_section}
</div>
</body>
</html>
"""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_file, html)
    return out_file


def _verify_bundle_integrity(root: Path) -> tuple[bool, bool, str | None]:
    """Verify `bundle_lock.json` and every metadata & required artifact SHA-256 it binds.

    Returns ``(has_lock, lock_verified, integrity_error)``.
    """
    from ..core.bundle import load_canonical_bundle

    lock_file = (root / "bundle_lock.json").resolve()
    if not lock_file.is_file():
        return False, False, None
    try:
        load_canonical_bundle(root, verify_hashes=True)
        return True, True, None
    except Exception as exc:
        return True, False, str(exc)


def _recipe_binding_status(
    root: Path,
    rec_dir: Path,
    *,
    bundle_integrity: tuple[bool, bool, str | None] | None = None,
) -> tuple[bool, str]:
    """Verify whether the canonical bundle passes full hash verification AND `rec_dir` binds it."""
    from ..provenance import full_sha256, read_run_manifest, stale_manifest_inputs

    has_lock, lock_verified, integrity_error = (
        bundle_integrity if bundle_integrity is not None else _verify_bundle_integrity(root)
    )
    lock_file = (root / "bundle_lock.json").resolve()
    if not has_lock:
        return False, "bundle_lock.json is absent"
    if not lock_verified:
        return False, f"bundle_lock.json integrity verification FAILED: {integrity_error}"
    man_path = run_manifest_path(rec_dir)
    man = read_run_manifest(man_path)
    if man is None:
        return False, "missing run_manifest.json"
    fps = man.get("input_fingerprints")
    lock_key = str(lock_file)
    if not isinstance(fps, dict) or lock_key not in fps:
        return False, "run_manifest.json does not bind bundle_lock.json"
    rec_fp = fps.get(lock_key)
    if not isinstance(rec_fp, dict) or rec_fp.get("sha256") != full_sha256(lock_file):
        return False, "bundle_lock.json changed after this recipe ran"
    stale_probs = stale_manifest_inputs(man_path)
    if stale_probs:
        return False, stale_probs[0]["reason"]
    return True, "current"


def _discover_recipes_by_freshness(
    root: Path,
    *,
    bundle_integrity: tuple[bool, bool, str | None] | None = None,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    current: list[Path] = []
    stale: list[tuple[Path, str]] = []
    recipes_root = root / "recipes"
    if not recipes_root.is_dir():
        return current, stale
    resolved_integrity = (
        bundle_integrity if bundle_integrity is not None else _verify_bundle_integrity(root)
    )
    for rec_dir in sorted(p for p in recipes_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if not (rec_dir / "recipe_summary.json").is_file():
            continue
        ok, reason = _recipe_binding_status(root, rec_dir, bundle_integrity=resolved_integrity)
        if ok:
            current.append(rec_dir)
        else:
            stale.append((rec_dir, reason))
    return current, stale


def _discover_custom_analyses_by_freshness(
    root: Path,
    *,
    bundle_integrity: tuple[bool, bool, str | None] | None = None,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    current: list[Path] = []
    stale: list[tuple[Path, str]] = []
    candidate_roots: list[Path] = []
    for cand in (root / "custom_analysis", root.parent / "custom_analysis"):
        if cand.is_dir() and cand.resolve() not in {c.resolve() for c in candidate_roots}:
            candidate_roots.append(cand)
    if not candidate_roots:
        return current, stale
    resolved_integrity = (
        bundle_integrity if bundle_integrity is not None else _verify_bundle_integrity(root)
    )
    seen_dirs: set[Path] = set()
    for custom_root in candidate_roots:
        for c_dir in sorted(p for p in custom_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            c_res = c_dir.resolve()
            if c_res in seen_dirs or not run_manifest_path(c_dir).is_file():
                continue
            seen_dirs.add(c_res)
            ok, reason = _recipe_binding_status(root, c_dir, bundle_integrity=resolved_integrity)
            if ok:
                from ..downstream.validator import validate_custom_analysis_dir

                val_ok, val_issues = validate_custom_analysis_dir(c_dir, root)
                if val_ok:
                    current.append(c_dir)
                else:
                    first = val_issues[0] if val_issues else {"code": "UNKNOWN", "message": "validation failed"}
                    stale.append(
                        (
                            c_dir,
                            f"exit-contract validation failed ({len(val_issues)} issue(s)): "
                            f"{first['code']} — {first['message']}",
                        )
                    )
            else:
                stale.append((c_dir, reason))
    return current, stale


def build_methods_draft(derivatives: str | Path) -> str:
    """Populate an evidence-driven English Methods draft strictly from executed manifests & lock state."""
    from .. import __version__ as _pkg_version
    from ..paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, detect_sorter

    root = Path(derivatives).expanduser().resolve()
    lock_file = root / "bundle_lock.json"
    has_lock, lock_verified, integrity_error = _verify_bundle_integrity(root)
    lock = _read_json_safe(lock_file) if has_lock else {}
    rec_ids = list(lock.get("recordings", {}).keys()) or list_recording_ids(root)
    meta_rec_csv = root / "metadata" / "recordings.csv"
    mdf = read_table(meta_rec_csv) if meta_rec_csv.is_file() else pd.DataFrame()
    if not rec_ids and not mdf.empty and "recording_id" in mdf.columns:
        rec_ids = mdf["recording_id"].astype(str).tolist()

    fs_vals, hpf_vals, n_ch_vals, n_excl_vals, n_sua_vals = [], [], [], [], []
    configured_steps: list[str] = []
    ap_freq_min, ap_freq_max, ap_ref_op = 300.0, 6000.0, "median"
    ap_filter_dir = "forward-backward"
    ap_ref_scope = "global"
    silence_taper_ms = 3.0
    input_reader = "maxwell"
    lfp_max_hpf_hz = 5.0
    seed = "unverified"
    si_ver, ks_ver = "0.103.0", "4.1.1"
    sorter_name = str(lock.get("sorter") or "")
    if not sorter_name and rec_ids:
        try:
            sorter_name = detect_sorter(root, rec_ids[0])
        except (Exception, SystemExit):
            sorter_name = ""

    n_qc_done = 0
    n_art_done = 0
    scan_evidence: list[str] = []
    legacy_reviews = 0
    unknown_reviews = 0
    n_drift_done = 0
    n_sorted = 0
    n_postprocessed = 0
    n_manually_curated = 0
    n_curation_bypassed = 0

    for rid in rec_ids:
        rec_root = root / "recordings" / rid
        qc_s = _read_json_safe(rec_root / "qc" / "qc_summary.json")
        art_m = _read_json_safe(run_manifest_path(rec_root / "artifacts"))
        art_s = _read_json_safe(rec_root / "artifacts" / "artifact_scan_summary.json")
        drift_s = _read_json_safe(rec_root / "drift_audit" / "drift_audit_summary.json")
        if qc_s:
            n_qc_done += 1
            if qc_s.get("sampling_rate_hz"):
                fs_vals.append(float(qc_s["sampling_rate_hz"]) / 1000.0)
            n_ch = int(qc_s.get("n_channels", 0))
            dem = (art_s.get("closed_loop_demotion") or {}).get("n_good_channels_after")
            n_good = int(dem) if dem is not None else int(qc_s.get("n_good_channels", 0))
            n_ch_vals.append(n_ch)
            n_excl_vals.append(max(0, n_ch - n_good))
        if art_s.get("full_recording_scanned") is True:
            n_art_done += 1
            scan_evidence.append(
                f"{rid} (screened channels {art_s.get('n_scan_channels', 'unknown')}, "
                f"rails {art_s.get('n_saturation_scan_channels', 'unknown')}, "
                f"flat-top detection {art_s.get('flat_top_detection_enabled', 'unknown')}, "
                f"RMS {art_s.get('n_rms_scan_channels', 'unknown')})"
            )
        if drift_s and drift_s.get("primary_status") not in {None, "INSUFFICIENT_WINDOWS"}:
            n_drift_done += 1
        lfp_e = _read_json_safe(rec_root / "lfp" / "lfp_eligibility.json")
        if lfp_e.get("hardware_hpf_hz") is not None:
            hpf_vals.append(float(lfp_e["hardware_hpf_hz"]))
        if art_m and isinstance(art_m.get("config"), dict):
            cfg = art_m["config"]
            seed = cfg.get("project", {}).get("random_seed", seed)
            prep_cfg = cfg.get("preprocessing", {})
            if prep_cfg.get("freq_min_hz") is not None:
                ap_freq_min = float(prep_cfg["freq_min_hz"])
            if prep_cfg.get("freq_max_hz") is not None:
                ap_freq_max = float(prep_cfg["freq_max_hz"])
            if prep_cfg.get("common_reference") is not None:
                ap_ref_op = str(prep_cfg["common_reference"])
            if prep_cfg.get("filter_direction") is not None:
                ap_filter_dir = str(prep_cfg["filter_direction"])
            if prep_cfg.get("common_reference_scope") is not None:
                ap_ref_scope = str(prep_cfg["common_reference_scope"])
            if prep_cfg.get("silence_taper_ms") is not None:
                silence_taper_ms = float(prep_cfg["silence_taper_ms"])
            in_cfg = cfg.get("input", {})
            if isinstance(in_cfg, dict) and in_cfg.get("reader") not in {None, "", "auto"}:
                input_reader = str(in_cfg["reader"]).strip().lower()
            if prep_cfg.get("silence_taper_ms") is not None or in_cfg.get("reader"):
                details = [f"reader: {input_reader}"] if in_cfg.get("reader") else []
                if prep_cfg.get("silence_taper_ms") is not None:
                    details.append(f"silence taper {silence_taper_ms:g} ms")
                configured_steps.append(f"{rid} ({', '.join(details)})")
            lfp_cfg_m = cfg.get("lfp", {})
            if isinstance(lfp_cfg_m, dict) and lfp_cfg_m.get("max_hardware_hpf_hz") is not None:
                lfp_max_hpf_hz = min(10.0, float(lfp_cfg_m["max_hardware_hpf_hz"]))
            pkgs = art_m.get("packages") or {}
            si_ver = pkgs.get("spikeinterface") or si_ver
            ks_ver = pkgs.get("kilosort") or ks_ver
        for m_cand in (
            rec_root / "prepared_ap" / "run_manifest.json",
            (rec_root / "spikes" / sorter_name / "sorting" / "run_manifest.json") if sorter_name else None,
            (rec_root / "spikes" / sorter_name / "sua" / "run_manifest.json") if sorter_name else None,
        ):
            if m_cand is not None and m_cand.is_file():
                mm = _read_json_safe(m_cand)
                pkgs_m = mm.get("packages") or {}
                if pkgs_m.get("spikeinterface"):
                    si_ver = str(pkgs_m["spikeinterface"])
                if pkgs_m.get("kilosort"):
                    ks_ver = str(pkgs_m["kilosort"])
                p_cfg = (mm.get("config") or {}).get("preprocessing") if isinstance(mm.get("config"), dict) else None
                if isinstance(p_cfg, dict):
                    if p_cfg.get("freq_min_hz") is not None:
                        ap_freq_min = float(p_cfg["freq_min_hz"])
                    if p_cfg.get("freq_max_hz") is not None:
                        ap_freq_max = float(p_cfg["freq_max_hz"])
                    if p_cfg.get("common_reference") is not None:
                        ap_ref_op = str(p_cfg["common_reference"])
                    if p_cfg.get("filter_direction") is not None:
                        ap_filter_dir = str(p_cfg["filter_direction"])
                    if p_cfg.get("common_reference_scope") is not None:
                        ap_ref_scope = str(p_cfg["common_reference_scope"])
                    if p_cfg.get("silence_taper_ms") is not None:
                        silence_taper_ms = float(p_cfg["silence_taper_ms"])

        if has_lock and rid in lock.get("recordings", {}):
            r_entry = lock["recordings"][rid]
            n_sorted += 1
            n_postprocessed += 1
            n_sua_vals.append(int(r_entry.get("n_curated_sua_units", 0)))
            if bool(r_entry.get("manual_review_bypassed", False)) or bool(lock.get("manual_curation_bypassed", False)):
                n_curation_bypassed += 1
            elif bool(r_entry.get("manual_review_applied", False)):
                n_manually_curated += 1
                override = r_entry.get("review_stale_metrics_override")
                legacy_reviews += int(override is True)
                unknown_reviews += int(override is None)
        elif sorter_name:
            s_dir = rec_root / "spikes" / sorter_name
            if (s_dir / "sorting" / "sorting_summary.json").is_file() or (s_dir / "sorting" / "sorting").is_dir():
                n_sorted += 1
            if (s_dir / "sua" / AUTOMATIC_METRICS_NAME).is_file():
                n_postprocessed += 1
            if (s_dir / "sua" / CURATED_METRICS_NAME).is_file():
                n_manually_curated += 1
                try:
                    c_df = read_table(s_dir / "sua" / CURATED_METRICS_NAME)
                    if "quality_tier" in c_df.columns:
                        n_sua_vals.append(int(c_df["quality_tier"].isin({"SUA_strict", "SUA_lenient"}).sum()))
                except Exception:
                    pass

    if not hpf_vals:
        hw_audit_csv = root / "metadata" / "hardware_audit.csv"
        if hw_audit_csv.is_file():
            try:
                hw_df = read_table(hw_audit_csv)
                for hcol in ("hpf_hz", "hardware_hpf_hz"):
                    if hcol in hw_df.columns:
                        nums = pd.to_numeric(hw_df[hcol], errors="coerce").dropna()
                        if not nums.empty:
                            hpf_vals.extend(float(x) for x in nums.tolist())
                            break
            except Exception:
                pass
    if not hpf_vals and not mdf.empty:
        for hcol in ("hpf_hz", "hardware_hpf_hz"):
            if hcol in mdf.columns:
                nums = pd.to_numeric(mdf[hcol], errors="coerce").dropna()
                if not nums.empty:
                    hpf_vals.extend(float(x) for x in nums.tolist())
                    break

    n_recs = len(rec_ids)
    n_subjects = n_recs
    if not mdf.empty and "subject_id" in mdf.columns:
        n_subjects = int(mdf["subject_id"].astype(str).nunique())

    fs_str = "/".join(f"{v:g}" for v in sorted(set(fs_vals))) or "unverified"
    hpf_str = "/".join(f"{v:g}" for v in sorted(set(hpf_vals))) if hpf_vals else "unspecified"
    ch_str = f"{int(np.median(n_ch_vals))}" if n_ch_vals else "routed"
    excl_str = f"{int(np.sum(n_excl_vals))}" if n_excl_vals else "0"
    sua_total = int(np.sum(n_sua_vals)) if n_sua_vals else 0
    ver_str = str(lock.get("pipeline_version") or _pkg_version)

    lfp_results = sum(
        (root / "recordings" / rid / "lfp" / "lfp_condition_psd.parquet").is_file() for rid in rec_ids
    )
    lfp_note = (f"LFP condition PSD files are available for {lfp_results}/{n_recs} recordings. "
                f"Check eligibility logs and the configured hardware high-pass limit (<={lfp_max_hpf_hz:g} Hz).")
    # 1. QC & Drift section (driven by actual QC / scan-artifacts / drift-audit completion)
    platform_desc = (
        "a MaxWell CMOS HD-MEA"
        if input_reader in {"maxwell", "auto"}
        else f"an extracellular MEA system (reader: {input_reader})"
    )
    filter_dir_desc = (
        "zero-phase"
        if ap_filter_dir == "forward-backward"
        else f"{ap_filter_dir}-direction"
    )
    ref_desc = (
        f"{ap_ref_scope} common-{ap_ref_op} referencing"
        if ap_ref_op and ap_ref_op.lower() != "none"
        else "no cross-channel referencing"
    )
    if n_recs > 0 and n_qc_done == n_recs and n_art_done == n_recs:
        drift_sentence = (
            " Longitudinal background MAD, multi-threshold (-4/-5/-6 sigma) offline MUA, and spike-amplitude "
            "trajectories were audited to distinguish slice-to-electrode Z-axis coupling relaxation from "
            "physiological activity changes."
            if n_drift_done == n_recs
            else f" [PENDING: longitudinal drift audit completed for {n_drift_done}/{n_recs} recording(s).]"
        )
        qc_section = (
            f"Extracellular HD-MEA Recording and Quality Control.\n"
            f"Extracellular recordings ({n_recs} recording(s) across {n_subjects} biological replicate(s)) were "
            f"processed with AxonFlow (v{ver_str}; random seed {seed}). Signals were acquired on {platform_desc} "
            f"(~{ch_str} routed channels per recording, {fs_str} kHz sampling rate, hardware "
            f"high-pass filter {hpf_str} Hz). Explicit half-open experimental phase intervals were validated against "
            f"measured recording frame counts. The QC summaries list {excl_str} excluded channels. "
            f"Full-duration artifact scan coverage by recording: {', '.join(scan_evidence)}. "
            "Only exclusions documented in the artifact tables should be reported. "
            f"{drift_sentence}"
        )
    else:
        qc_section = (
            f"Extracellular HD-MEA Recording and Quality Control.\n"
            f"[PENDING / PARTIAL EXECUTION: channel QC completed for {n_qc_done}/{n_recs} recording(s) and full "
            f"artifact scan completed for {n_art_done}/{n_recs} recording(s) under AxonFlow v{ver_str}. "
            f"Complete `mea precheck` across all recordings before finalizing QC Methods.]"
        )

    if configured_steps:
        qc_section += "\nConfigured parameters only. Verify execution from the stage outputs. " + ", ".join(configured_steps)
    warning = _phase_review_warning(root)
    if warning:
        qc_section = warning + "\n\n" + qc_section

    # 2. Spike Sorting & Curation section (4 explicit evidence-backed states)
    effective_sorter = sorter_name or "configured sorter"
    sorter_detail = (
        f"{effective_sorter} (Kilosort v{ks_ver} via SpikeInterface v{si_ver})"
        if effective_sorter.startswith("kilosort")
        else f"{effective_sorter} (via SpikeInterface v{si_ver})"
    )
    if n_recs == 0 or (n_sorted == 0 and n_postprocessed == 0 and not has_lock):
        # State 1: Precheck-only (zero sorting executed)
        sorting_section = (
            "Spike Sorting and Human Waveform Curation.\n"
            f"[PENDING — NOT YET EXECUTED: whole-recording spike sorting, postprocessing, and mandatory human "
            f"waveform curation have NOT been performed yet (0/{n_recs} recordings sorted; bundle_lock.json absent). "
            "Do not report single-unit (SUA) or pharmacological sorting claims until `mea upstream` and `mea resume` are completed.]"
        )
    elif has_lock and not lock_verified:
        # State 2a: Tampered / invalidated bundle lock (bound metadata or required artifacts no longer match SHA-256)
        sorting_section = (
            "Spike Sorting and Human Waveform Curation.\n"
            f"[INVALID / TAMPERED BUNDLE — VERIFICATION FAILED: files bound by bundle_lock.json no longer pass "
            f"SHA-256 verification ({integrity_error}). Curation and bundle verification statements are withdrawn; "
            "re-freeze the bundle with `mea resume` and re-run downstream recipes before finalizing Methods.]"
        )
    elif not has_lock or n_sorted < n_recs or n_postprocessed < n_recs:
        # State 2b: Partial upstream / unlocked bundle
        sorting_section = (
            "Spike Sorting and Human Waveform Curation.\n"
            f"[PARTIAL / UNLOCKED — NOT READY FOR PUBLICATION: {n_sorted}/{n_recs} recording(s) sorted with "
            f"{sorter_detail}, {n_postprocessed}/{n_recs} postprocessed, and {n_manually_curated}/{n_recs} manually "
            "curated; canonical bundle (`bundle_lock.json`) is not yet locked. Complete manual waveform review and run "
            "`mea resume` across all recordings before finalizing Methods.]"
        )
    elif bool(lock.get("manual_curation_bypassed", False)) or n_curation_bypassed > 0 or n_manually_curated < n_recs:
        # State 3: Locked with manual curation bypassed
        sorting_section = (
            "Spike Sorting and Automated Curation (Manual Review Bypassed).\n"
            f"One whole-recording action-potential stream per preparation ({n_recs}/{n_recs} recordings) was sorted "
            f"across all experimental phases using {sorter_detail}. Waveforms were extracted with {filter_dir_desc} band-pass "
            f"filtering ({ap_freq_min:g}-{ap_freq_max:g} Hz) and {ref_desc}; contamination ratios, SNR, and presence ratios "
            "were recomputed on unmasked valid time. IMPORTANT DISCLOSURE: Mandatory human waveform curation was "
            f"deliberately bypassed (`manual_curation_bypassed=true` on {max(n_curation_bypassed, n_recs - n_manually_curated)}/{n_recs} "
            f"recording(s)); {sua_total} candidate units were retained solely by automated quality-metric thresholds "
            "for exploratory screening and have NOT undergone human waveform inspection."
        )
    elif legacy_reviews or unknown_reviews:
        sorting_section = (
            "Spike Sorting and Human Waveform Curation.\n"
            f"The frozen bundle contains {sua_total} curated putative single units from {n_recs} "
            f"recordings sorted with {effective_sorter}. Review-to-source binding requires verification "
            f"({legacy_reviews} stale_metrics_override=true, {unknown_reviews} unknown). "
            "Verify original review hashes and preprocessing from the acquisition and sorting records."
        )
    else:
        # State 4: Locked, verified, and 100% manually curated across all recordings
        sorting_section = (
            "Spike Sorting and Mandatory Human Curation.\n"
            f"One whole-recording action-potential stream per preparation ({n_recs}/{n_recs} recordings) was sorted "
            f"across all experimental phases using {sorter_detail} to preserve unit identity across conditions. "
            f"Waveforms were extracted with {filter_dir_desc} band-pass filtering ({ap_freq_min:g}-{ap_freq_max:g} Hz) and {ref_desc}; "
            "contamination ratios, SNR, and presence ratios were recomputed on unmasked valid time (and restricted to "
            "non-challenge reference spans when depolarizing challenges were applied). Every candidate single unit "
            "underwent mandatory, SHA-256 hash-bound human waveform inspection before freezing the canonical analysis "
            f"bundle ({sua_total} curated putative single units retained across {n_recs}/{n_recs} reviewed recordings). "
            "Putative waveform classes denote extracellular spike-shape strata rather than confirmed molecular cell types."
        )

    # 3. Downstream & Inference section (reflects ONLY recipes bound to a verified current bundle_lock.json)
    current_recipe_dirs, stale_recipe_entries = _discover_recipes_by_freshness(
        root, bundle_integrity=(has_lock, lock_verified, integrity_error)
    )
    executed_recipes = [p.name for p in current_recipe_dirs]
    stale_note = (
        f" [{'INVALIDATED RECIPES WITHDRAWN' if (has_lock and not lock_verified) else 'STALE RECIPES EXCLUDED — rerun required after bundle re-freeze'}: "
        f"{', '.join(p.name for p, _ in stale_recipe_entries)}.]"
        if stale_recipe_entries
        else ""
    )
    if has_lock and not lock_verified:
        downstream_section = (
            "Downstream Quantification and Statistical Inference.\n"
            f"[INVALID / TAMPERED BUNDLE — VERIFICATION FAILED: bundle_lock.json integrity check failed ({integrity_error}). "
            f"All downstream statistical tables and claims bound to the invalidated lock have been withdrawn.{stale_note} "
            "Re-freeze the canonical bundle with `mea resume` and re-run `mea analyze` before publishing results.]\n"
        )
    elif not has_lock or not executed_recipes:
        downstream_section = (
            "Downstream Quantification and Statistical Inference.\n"
            f"[PENDING: {'canonical bundle not yet locked' if not has_lock else 'no current downstream recipes bound to the latest bundle_lock.json'}; "
            f"planned biological sample size is n = {n_subjects} independent subject(s) across {n_recs} recording(s).{stale_note} "
            f"{lfp_note}]\n"
        )
    else:
        recipe_detail_parts: list[str] = []
        recipe_eval_counts: list[int] = []
        for r_dir in current_recipe_dirs:
            r_man = _read_json_safe(run_manifest_path(r_dir))
            r_sum = _read_json_safe(r_dir / "recipe_summary.json")
            r_cfg = r_man.get("config") if isinstance(r_man.get("config"), dict) else {}
            min_n = r_cfg.get("minimum_n_for_test")
            detr = r_sum.get("rundown_detrend_applied", r_cfg.get("detrend"))
            n_eval_r = r_sum.get("n_inference_units")
            if isinstance(n_eval_r, (int, float)) and np.isfinite(float(n_eval_r)):
                recipe_eval_counts.append(int(n_eval_r))
            tags: list[str] = []
            if min_n is not None:
                tags.append(f"min_n={int(min_n)}")
            if detr is not None and r_dir.name == "washin-washout":
                tags.append("detrend=on" if detr else "detrend=off")
            recipe_detail_parts.append(
                f"{r_dir.name} ({', '.join(tags)})" if tags else r_dir.name
            )
        recipe_list_str = ", ".join(recipe_detail_parts) or ", ".join(executed_recipes)
        curation_qualifier = (
            f"{sua_total} manually curated single units total"
            if (n_curation_bypassed == 0 and n_manually_curated == n_recs)
            else f"{sua_total} automated-tier candidate units [manual review bypassed]"
        )
        # Compute actual zero-SUA subject count directly from bundle_lock.json + metadata/recordings.csv
        # so arm-filtered recipes (e.g. drug-arm subset) are never misreported as "zero-SUA subjects".
        lock_recs_map = lock.get("recordings") if isinstance(lock.get("recordings"), dict) else {}
        if lock_recs_map:
            rec_to_subj_map: dict[str, str] = {}
            if not mdf.empty and {"recording_id", "subject_id"} <= set(mdf.columns):
                for mr in mdf.itertuples(index=False):
                    rec_to_subj_map[str(mr.recording_id)] = str(mr.subject_id)
            subj_sua_totals: dict[str, int] = {}
            for r_id_k, r_entry_v in lock_recs_map.items():
                s_k = rec_to_subj_map.get(str(r_id_k), str(r_id_k))
                n_u_k = int((r_entry_v or {}).get("n_curated_sua_units", 0)) if isinstance(r_entry_v, dict) else 0
                subj_sua_totals[s_k] = subj_sua_totals.get(s_k, 0) + n_u_k
            n_zero_sua_actual = sum(1 for total_u in subj_sua_totals.values() if total_u <= 0)
            n_sua_subjects_actual = max(0, len(subj_sua_totals) - n_zero_sua_actual)
        else:
            n_zero_sua_actual = 0
            n_sua_subjects_actual = n_subjects

        n_eval_max = max(recipe_eval_counts) if recipe_eval_counts else n_sua_subjects_actual
        if n_zero_sua_actual > 0:
            subj_desc = (
                f"n = {n_sua_subjects_actual} SUA-evaluable subjects of {n_subjects} total subjects across {n_recs} recordings; "
                f"{n_zero_sua_actual} zero-SUA subject(s) had no curated single units; {curation_qualifier}"
            )
        else:
            subj_desc = f"n = {n_subjects} subjects across {n_recs} recordings; {curation_qualifier}"
        replication_note = (
            f"Downstream recipes ({recipe_list_str}) were executed on the hash-verified canonical bundle. "
            f"All statistical endpoints were aggregated to the independent biological replicate level "
            f"({subj_desc}); "
            "electrodes, sorted units, and time bins were never treated as independent replicates."
            if n_eval_max >= 2
            else f"Downstream recipes ({recipe_list_str}) were executed on the hash-verified canonical bundle. "
            f"Because this dataset comprises {subj_desc}, "
            "all analyses are reported strictly as descriptive within-slice observations."
        )
        downstream_section = (
            "Downstream Quantification and Statistical Inference.\n"
            f"{replication_note}{stale_note} {lfp_note}\n"
        )

    placeholder_methods_note = (
        "\n\n[WARNING — VERIFY BIOLOGICAL REPLICATE IDS: metadata/recordings.csv still carries sequential "
        "default placeholder subject_id values (ANIMAL_001..N). Verify true animal/donor IDs in "
        "experiment_sheet.xlsx so multiple slices from one donor are not treated as independent subjects.]"
        if _has_placeholder_subject_ids(root)
        else ""
    )
    return f"{qc_section}\n\n{sorting_section}\n\n{downstream_section}{placeholder_methods_note}"


def generate_summary_report_html(
    derivatives: str | Path,
    *,
    output_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Generate `summary_report.html` and `methods_draft.md` from frozen bundle and executed recipes."""
    root = Path(derivatives).expanduser().resolve()
    html_file = Path(output_path).expanduser().resolve() if output_path else (root / "summary_report.html")
    methods_file = html_file.parent / "methods_draft.md"

    methods_text = build_methods_draft(root)
    _atomic_write_text(
        methods_file,
        "# Draft Methods (Auto-populated from Run Manifests)\n\n" + methods_text,
    )

    has_lock, lock_verified, integrity_error = _verify_bundle_integrity(root)
    lock = _read_json_safe(root / "bundle_lock.json") if has_lock else {}
    rec_entries = lock.get("recordings", {})

    integrity_banner = ""
    if has_lock and not lock_verified:
        integrity_banner = (
            f'<div class="alert alert-danger"><b>Bundle Integrity Verification Failed (BUNDLE INTEGRITY FAILED):</b> '
            f'Metadata or required upstream artifacts bound by <code>bundle_lock.json</code> have changed or are missing (<code>{escape(str(integrity_error))}</code>). '
            f'All downstream statistical tables and figures depending on this lock have been withdrawn; re-run <code>mea resume &lt;project&gt;</code> and re-run <code>mea analyze</code>.</div>'
        )

    bundle_rows: list[str] = []
    for rid, info in rec_entries.items():
        rev_badge = (
            '<span class="badge b-err">Lock Verification Failed</span>'
            if (has_lock and not lock_verified)
            else (
                '<span class="badge b-ok">Human Review Signed &amp; Bound</span>'
                if info.get("manual_review_applied")
                else '<span class="badge b-warn">Human Review Explicitly Bypassed</span>'
            )
        )
        bundle_rows.append(
            f"<tr><td><b>{escape(rid)}</b></td>"
            f"<td>{escape(str(info.get('sorter', '')))}</td>"
            f"<td>{int(info.get('n_good_channels', 0) or 0)}</td>"
            f"<td><b>{int(info.get('n_curated_sua_units', 0) or 0)}</b></td>"
            f"<td>{int(info.get('n_stim_pulses', 0) or 0)}</td>"
            f"<td>{rev_badge}</td>"
            f"<td>{_drift_badge(info.get('drift_primary_status'))}</td></tr>"
        )

    svg_counter = 0
    recipe_blocks: list[str] = []
    current_recipe_dirs, stale_recipe_entries = _discover_recipes_by_freshness(
        root, bundle_integrity=(has_lock, lock_verified, integrity_error)
    )
    for rec_dir in current_recipe_dirs:
        r_sum = _read_json_safe(rec_dir / "recipe_summary.json")
        if not r_sum:
            continue
        r_name = r_sum.get("recipe", rec_dir.name)
        block = [
            f"<h3>Recipe: {escape(str(r_name))} (Inference unit: {escape(str(r_sum.get('inference_unit_type')))}, N = {escape(str(r_sum.get('n_inference_units')))})</h3>"
        ]
        for stat_csv in (
            sorted(rec_dir.glob("*statistics.csv"))
            + sorted(rec_dir.glob("*contrasts.csv"))
            + sorted(rec_dir.glob("*subject_kinetics.csv"))
            + sorted(rec_dir.glob("*hill_fits.csv"))
        ):
            try:
                full_sdf = read_table(stat_csv)
            except (pd.errors.EmptyDataError, OSError, ValueError):
                continue
            sdf = full_sdf.head(100)
            if not sdf.empty:
                trunc_note = f" (showing first 100 of {len(full_sdf)} rows)" if len(full_sdf) > 100 else ""
                block.append(f"<p style='font-size:12.5px;color:#475569;'>Table: <code>{escape(stat_csv.name)}</code>{trunc_note}</p>")
                block.append(sdf.to_html(index=False, border=0, float_format=lambda x: f"{x:.4g}"))
        for svg_path in sorted((rec_dir / "figures").glob("*.svg")) if (rec_dir / "figures").is_dir() else []:
            svg_counter += 1
            svg_content = _sanitize_and_scope_svg(svg_path.read_text(encoding="utf-8"), f"fig{svg_counter}")
            block.append(f'<div class="fig-box">{svg_content}</div>')
        recipe_blocks.append("".join(block))
    for stale_dir, stale_reason in stale_recipe_entries:
        if has_lock and not lock_verified:
            recipe_blocks.append(
                f'<div class="alert alert-danger"><b>Withdrawn Analysis Results (INVALID BUNDLE):</b> Recipe <code>{escape(stale_dir.name)}</code> '
                f'depends on a <code>bundle_lock.json</code> that failed verification ({escape(stale_reason)}); prior tables and figures are hidden. '
                f'Re-freeze the bundle and re-run <code>mea analyze &lt;project&gt; --recipe {escape(stale_dir.name)}</code>.</div>'
            )
        else:
            recipe_blocks.append(
                f'<div class="alert alert-warn"><b>Excluded Out-of-Date Analysis (STALE):</b> Recipe <code>{escape(stale_dir.name)}</code> '
                f'is not bound to the current <code>bundle_lock.json</code> ({escape(stale_reason)}); prior tables and figures are hidden. '
                f'Re-run <code>mea analyze &lt;project&gt; --recipe {escape(stale_dir.name)}</code>.</div>'
            )

    # Also discover verified custom_analysis/* runs (AxonFlow-Agent playbooks or custom analyses)
    current_custom_dirs, stale_custom_entries = _discover_custom_analyses_by_freshness(
        root, bundle_integrity=(has_lock, lock_verified, integrity_error)
    )
    for c_dir in current_custom_dirs:
        c_block = [f"<h3>Custom Analysis: {escape(c_dir.name)}</h3>"]
        for stat_csv in sorted(c_dir.glob("*.csv"))[:5]:
            try:
                full_sdf = read_table(stat_csv)
                sdf = full_sdf.head(100)
            except Exception:
                continue
            if not sdf.empty:
                trunc_note = f" (showing first 100 of {len(full_sdf)} rows)" if len(full_sdf) > 100 else ""
                c_block.append(f"<p style='font-size:12.5px;color:#475569;'>Table: <code>{escape(stat_csv.name)}</code>{trunc_note}</p>")
                c_block.append(sdf.to_html(index=False, border=0, float_format=lambda x: f"{x:.4g}"))
        for svg_path in sorted((c_dir / "figures").glob("*.svg")) if (c_dir / "figures").is_dir() else []:
            svg_counter += 1
            svg_content = _sanitize_and_scope_svg(svg_path.read_text(encoding="utf-8"), f"fig{svg_counter}")
            c_block.append(f'<div class="fig-box">{svg_content}</div>')
        recipe_blocks.append("".join(c_block))
    for stale_dir, stale_reason in stale_custom_entries:
        if stale_reason.startswith("exit-contract validation failed"):
            recipe_blocks.append(
                f'<div class="alert alert-danger"><b>Quarantined Custom Analysis (CONTRACT FAILED):</b> '
                f'<code>custom_analysis/{escape(stale_dir.name)}</code> failed scientific exit-contract validation ({escape(stale_reason)}); '
                f'unverified tables and figures are hidden.</div>'
            )
        else:
            recipe_blocks.append(
                f'<div class="alert alert-warn"><b>Excluded Out-of-Date Custom Analysis (STALE):</b> <code>custom_analysis/{escape(stale_dir.name)}</code> '
                f'is not bound to the current <code>bundle_lock.json</code> ({escape(stale_reason)}).</div>'
            )

    lock_status_str = (
        "INVALID / Verification Failed"
        if (has_lock and not lock_verified)
        else (str(lock.get("locked_at", "Unlocked")) if has_lock else "Unlocked")
    )

    n_subj_note = ""
    meta_rec_csv = root / "metadata" / "recordings.csv"
    if meta_rec_csv.is_file():
        mdf = read_table(meta_rec_csv)
        subj_col = "subject_id" if "subject_id" in mdf.columns else "recording_id"
        n_subj = int(mdf[subj_col].astype(str).nunique()) if subj_col in mdf.columns else len(mdf)
        cell_cols = [c for c in ("group", "treatment_arm") if c in mdf.columns and mdf[c].astype(str).nunique() > 1]
        min_cell_n = (
            int(mdf.groupby(cell_cols, observed=True)[subj_col].nunique().min())
            if cell_cols and subj_col in mdf.columns
            else n_subj
        )
        if n_subj < 6 or min_cell_n < 6:
            cell_detail = (
                f" (smallest group/arm cell n = {min_cell_n} &lt; 6)"
                if cell_cols and min_cell_n < 6
                else ""
            )
            n_subj_note = (
                f'<div class="alert alert-warn"><b>Statistical Power Notice:</b> This cohort has N = {n_subj} independent biological replicate(s){cell_detail}. '
                "Tests below N = 6 are reported strictly as descriptive effect sizes (<code>descriptive_underpowered</code>); never report neuron or electrode counts as N.</div>"
            )

    placeholder_banner = (
        '<div class="alert alert-warn"><b>Biological Replicate Check (Placeholder Subject IDs):</b> '
        '<code>metadata/recordings.csv</code> still uses sequential default placeholder <code>subject_id</code> values (<code>ANIMAL_001..N</code>). '
        'If multiple recordings come from the same animal/donor, update <code>experiment_sheet.xlsx</code> and re-run to avoid slice-level pseudoreplication.</div>'
        if _has_placeholder_subject_ids(root)
        else ""
    )

    from .. import __version__ as _pkg_version

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MaxOne MEA Project Summary &amp; Provenance Report</title>
<style>{_SHARED_CSS}</style>
</head>
<body>
<div class="container">
  <h1>MaxOne MEA Project Summary &amp; Provenance Report</h1>
  <div class="subtitle">Pipeline version: {escape(str(lock.get('pipeline_version', _pkg_version)))} · Lock status: {escape(lock_status_str)} · Directory: {escape(str(root))}</div>
  {integrity_banner}
  {placeholder_banner}
  <strong style="color:#9a3412">{escape(_phase_review_warning(root))}</strong>
  {n_subj_note}

  <h2>1. Frozen Canonical MEA Bundle Inventory</h2>
  <table>
    <thead>
      <tr><th>Recording ID</th><th>Primary Sorter</th><th>Good Channels</th><th>Curated SUA Units</th><th>Stimulus Pulses</th><th>Human Waveform Review Gate</th><th>Longitudinal Drift Status</th></tr>
    </thead>
    <tbody>{"".join(bundle_rows) or '<tr><td colspan="7">bundle_lock.json has not been frozen yet</td></tr>'}</tbody>
  </table>

  <h2>2. Downstream Analysis Results &amp; Figures</h2>
  {"".join(recipe_blocks) if recipe_blocks else '<p style="color:#64748b;">No standard downstream recipes have been run yet (run with <code>mea analyze &lt;project&gt; --recipe ...</code>).</p>'}

  <h2>3. Auto-Populated Methods Draft (Saved to <code>methods_draft.md</code>)</h2>
  <pre class="methods">{escape(methods_text)}</pre>
</div>
</body>
</html>
"""
    _atomic_write_text(html_file, html)
    return html_file, methods_file
