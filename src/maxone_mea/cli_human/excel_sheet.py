"""Excel / CSV Experiment Sheet Wizard (`experiment_sheet.xlsx`) with `END` auto-duration alignment.

Eliminates manual per-recording YAML authoring for multi-slice cohorts:
1. ``init_experiment_project`` scans a directory of MaxOne ``.raw.h5`` files,
   inspects exact duration, sampling rate, hardware HPF, LFP eligibility, and
   cache size, and writes a 3-sheet ``experiment_sheet.xlsx`` (`Recordings`,
   `Phases`, `Pulses`) plus ``project.yaml``.
2. ``compile_experiment_sheet`` parses human-friendly time tokens (e.g. ``0``,
   ``20m``, ``1.5h``, ``20:00``, and ``END`` / ``AUTO`` snapped to each H5's
   exact measured ``duration_s``), validates all analysis contracts, and emits
   canonical ``recordings.csv``, ``events.csv``, and optional ``pulses.csv``.

Includes a zero-dependency OpenXML (`.xlsx`) reader/writer fallback using Python's
standard ``zipfile`` + ``xml.etree.ElementTree`` so `.xlsx` files work seamlessly
even when ``openpyxl`` is not installed in the host environment.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import warnings
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
import zipfile

import h5py
import numpy as np
import pandas as pd
import yaml

from ..config import bundled_config_path
from ..contracts import read_table, validate_analysis_contracts
from ..io import _discover_maxwell_datastore, inspect_maxwell_h5, load_recording, split_recording_paths
from ..provenance import full_sha256
from ..stim_blanking import resolve_stimulus_pulses

_MAX_XLSX_MEMBER_BYTES = 64 * 1024 * 1024  # 64 MiB uncompressed zip member safety cap
_MAX_XLSX_TOTAL_BYTES = 4 * _MAX_XLSX_MEMBER_BYTES  # 256 MiB total decompressed archive cap
_DONOR_STEM_RE = re.compile(r"^(.+?)[_-](?:slice|s|well|rec|chip)\d+(?:[_-].*)?$", re.IGNORECASE)
_TEXT_PROTECTED_COLS = {
    "recording_id",
    "subject_id",
    "slice_id",
    "experimental_unit_id",
    "event_id",
    "train_id",
    "group",
    "treatment_arm",
    "start_time",
    "stop_time",
    "pulse_time_s",
}
_TIME_GUARD_COLS = {"start_time", "stop_time", "pulse_time_s", "start_s", "stop_s"}


def _clean_str(value: object, default: str = "") -> str:
    """Safely coerce spreadsheet cells to stripped text, never turning NaN/None into 'nan'/'None'."""
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return default
    return text

VALID_PHASE_ROLES = (
    "baseline",
    "pretreatment_blocker",
    "drug",
    "challenge_depolarizing",
    "evoked_train",
    "washout",
    "viability_positive_control",
)


# --------------------------------------------------------------------------- #
# Flexible human time parser ('0', '1200', '20m', '1.5h', '20:00', 'END')
# --------------------------------------------------------------------------- #
_UNIT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*(ms|s|sec|secs|m|min|mins|h|hr|hrs)?$", re.IGNORECASE)


def parse_flexible_time_spec(
    value: object,
    *,
    duration_s: float | None = None,
    allow_end: bool = True,
) -> float:
    """Convert human-friendly time entry into exact seconds."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("Time value is empty/missing")
    if isinstance(value, (datetime.time, datetime.datetime)):
        raise ValueError(
            f"Refusing Excel clock-time value {value!r}: Excel auto-converts 'MM:SS' (e.g. '20:00') "
            "into 'HH:MM:SS' (20 hours = 72000s!). Enter seconds (e.g. 1200), minutes ('20m'), "
            "or format the cell as Text ('@') before typing."
        )
    if isinstance(value, (int, float, np.integer, np.floating)):
        val = float(value)
        if not np.isfinite(val) or val < 0:
            raise ValueError(f"Invalid numeric time: {value!r}")
        return val

    text = str(value).strip()
    if not text:
        raise ValueError("Time string is empty")
    if text.upper() in {"END", "AUTO", "EOF", "FULL"}:
        if not allow_end:
            raise ValueError(f"{text!r} is only valid for phase/train stop times, not start times")
        if duration_s is None or not np.isfinite(duration_s):
            raise ValueError(f"Cannot resolve {text!r} because H5 duration_s is unavailable")
        return float(duration_s)

    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        raise ValueError(f"Unsupported MM:SS / HH:MM:SS time string: {text!r}")

    match = _UNIT_RE.match(text)
    if not match:
        raise ValueError(
            f"Cannot parse time {text!r}; use seconds (e.g. 1200), minutes ('20m'), hours ('1.5h'), or 'END'"
        )
    number = float(match.group(1))
    if number < 0:
        raise ValueError(f"Negative time {text!r} is not allowed in phase boundaries")
    unit = (match.group(2) or "s").lower()
    if unit == "ms":
        return number / 1000.0
    if unit in {"s", "sec", "secs"}:
        return number
    if unit in {"m", "min", "mins"}:
        return number * 60.0
    if unit in {"h", "hr", "hrs"}:
        return number * 3600.0
    raise ValueError(f"Unsupported unit in time {text!r}")


# --------------------------------------------------------------------------- #
# Multi-sheet .xlsx I/O (openpyxl when present, stdlib OpenXML fallback)
# --------------------------------------------------------------------------- #
def _col_letter(idx_zero_based: int) -> str:
    result = ""
    n = idx_zero_based + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


def _col_index_from_ref(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - 64)
    return max(0, idx - 1)


def write_excel_workbook(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    """Write a multi-sheet `.xlsx` file using openpyxl if installed, else stdlib OpenXML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import openpyxl  # noqa: F401

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name, index=False)
                ws = writer.sheets[name]
                for col_idx, col_name in enumerate(df.columns, start=1):
                    col_letter = _col_letter(col_idx - 1)
                    if str(col_name) in _TEXT_PROTECTED_COLS:
                        for r_idx in range(1, max(len(df) + 52, 60)):
                            ws.cell(row=r_idx, column=col_idx).number_format = "@"
                    max_len = max(
                        [len(str(col_name))]
                        + [len(str(v)) for v in df[col_name].head(50).tolist() if pd.notna(v)]
                    )
                    ws.column_dimensions[col_letter].width = min(48, max(14, max_len + 3))
        return
    except ImportError:
        pass

    # Pure-stdlib OpenXML .xlsx writer fallback
    sheet_names = list(sheets.keys())
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        overrides = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheet_names) + 1)
        )
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"{overrides}</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        )
        wb_sheets = "".join(
            f'<sheet name="{xml_escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, name in enumerate(sheet_names, start=1)
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{wb_sheets}</sheets></workbook>",
        )
        wb_rels = "".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheet_names) + 1)
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{wb_rels}</Relationships>",
        )
        for i, name in enumerate(sheet_names, start=1):
            df = sheets[name]
            rows_xml: list[str] = []
            # Header row
            header_cells = "".join(
                f'<c r="{_col_letter(c_idx)}1" t="inlineStr"><is><t>{xml_escape(str(col))}</t></is></c>'
                for c_idx, col in enumerate(df.columns)
            )
            rows_xml.append(f'<row r="1">{header_cells}</row>')
            # Data rows
            force_text_cols = set(_TEXT_PROTECTED_COLS)
            for r_idx, row in enumerate(df.itertuples(index=False), start=2):
                cells: list[str] = []
                for c_idx, (col_name, val) in enumerate(zip(df.columns, row)):
                    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
                        continue
                    ref = f"{_col_letter(c_idx)}{r_idx}"
                    if (
                        col_name not in force_text_cols
                        and isinstance(val, (int, float, np.integer, np.floating))
                        and not isinstance(val, bool)
                        and np.isfinite(float(val))
                    ):
                        cells.append(f'<c r="{ref}"><v>{val}</v></c>')
                    else:
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(str(val))}</t></is></c>')
                rows_xml.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
            zf.writestr(
                f"xl/worksheets/sheet{i}.xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{"".join(rows_xml)}</sheetData></worksheet>',
            )


def _assert_safe_xml_bytes(member_name: str, data: bytes) -> None:
    """Reject XML DOCTYPE and ENTITY declarations across UTF-8, UTF-16, and UTF-32 encodings."""
    from xml.parsers import expat

    def _reject_doctype(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError(
            f"Refusing to parse .xlsx XML member {member_name!r} containing unsafe DOCTYPE/ENTITY declaration"
        )

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _reject_doctype
    parser.EntityDeclHandler = _reject_doctype
    parser.UnparsedEntityDeclHandler = _reject_doctype
    try:
        parser.Parse(data, True)
    except ValueError:
        raise
    except expat.ExpatError:
        for enc in ("utf-8", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"):
            try:
                txt = data.decode(enc, errors="ignore").lower()
                if "<!doctype" in txt or "<!entity" in txt:
                    raise ValueError(
                        f"Refusing to parse .xlsx XML member {member_name!r} containing unsafe DOCTYPE/ENTITY declaration"
                    )
            except ValueError:
                raise
            except Exception:
                continue


def _read_zip_entry_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_member_bytes: int = _MAX_XLSX_MEMBER_BYTES,
    total_bytes_box: list[int] | None = None,
    max_total_bytes: int = _MAX_XLSX_TOTAL_BYTES,
) -> bytes:
    """Stream-read a zip entry while enforcing ACTUAL decompressed byte caps against forged zip headers."""
    if info.file_size > max_member_bytes:
        raise ValueError(
            f"Refusing to unpack oversized .xlsx XML member {info.filename!r} "
            f"({info.file_size:,} bytes > limit {max_member_bytes:,} bytes)"
        )
    chunks: list[bytes] = []
    member_read = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            n_chunk = len(chunk)
            member_read += n_chunk
            if member_read > max_member_bytes:
                raise ValueError(
                    f"Refusing to unpack oversized .xlsx XML member {info.filename!r} "
                    f"(actual decompressed size > limit {max_member_bytes:,} bytes)"
                )
            if total_bytes_box is not None:
                total_bytes_box[0] += n_chunk
                if total_bytes_box[0] > max_total_bytes:
                    raise ValueError(
                        f"Refusing to unpack oversized .xlsx archive "
                        f"(actual decompressed size > limit {max_total_bytes:,} bytes)"
                    )
            chunks.append(chunk)
    return b"".join(chunks)


def _assert_no_uncached_formulas_xml(member_name: str, data: bytes) -> None:
    """Reject worksheet XML cells containing an Excel formula `<f>` without a cached `<v>` value."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    try:
        ws_root = ET.fromstring(data)
    except ET.ParseError:
        return
    for c_el in ws_root.findall(".//main:sheetData/main:row/main:c", ns):
        f_el = c_el.find("main:f", ns)
        if f_el is not None:
            c_type = c_el.attrib.get("t", "")
            v_el = c_el.find("main:v", ns)
            has_cached = (
                (v_el is not None and v_el.text is not None and v_el.text != "")
                or (c_type == "str" and v_el is not None)
                or (c_type == "inlineStr" and any((t.text or "") != "" for t in c_el.findall(".//main:t", ns)))
            )
            if not has_cached:
                ref = c_el.attrib.get("r", "")
                raise ValueError(
                    f"Worksheet {member_name!r} cell {ref!r} contains an uncached Excel formula without a stored "
                    "result; open and save in Excel/LibreOffice to cache values or enter literal numbers/strings."
                )


def _preflight_audit_xlsx_zip(path: Path) -> None:
    """Enforce true decompressed byte limits, reject XML DOCTYPE/ENTITY, and catch uncached formulas."""
    total_box = [0]
    xml_heads = (
        b"<",
        b"\xef\xbb\xbf<",
        b"\xff\xfe<\x00",
        b"\xfe\xff\x00<",
        b"\xff\xfe\x00\x00",
        b"\x00\x00\xfe\xff",
        b"<\x00\x00\x00",
        b"\x00\x00\x00<",
    )
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                low_name = info.filename.lower()
                data = _read_zip_entry_bounded(
                    zf,
                    info,
                    max_member_bytes=_MAX_XLSX_MEMBER_BYTES,
                    total_bytes_box=total_box,
                    max_total_bytes=_MAX_XLSX_TOTAL_BYTES,
                )
                head = data.lstrip()[:8]
                is_xml_member = low_name.endswith((".xml", ".rels")) or head.startswith(xml_heads)
                if is_xml_member:
                    _assert_safe_xml_bytes(info.filename, data)
                    if low_name.startswith("xl/worksheets/") and low_name.endswith(".xml"):
                        _assert_no_uncached_formulas_xml(info.filename, data)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Corrupt or tampered .xlsx zip archive {path.name!r}: {exc}") from exc


def read_excel_workbook(path: Path | str) -> dict[str, pd.DataFrame]:
    """Read all sheets of `.xlsx` as string-preserving DataFrames (openpyxl or stdlib fallback)."""
    path = Path(path)
    _preflight_audit_xlsx_zip(path)
    try:
        import openpyxl

        wb_check = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            for sheet_name in ("Phases", "Pulses"):
                if sheet_name not in wb_check.sheetnames:
                    continue
                ws_check = wb_check[sheet_name]
                rows_iter = ws_check.iter_rows(values_only=True)
                header_row = next(rows_iter, None)
                if not header_row:
                    continue
                time_col_indices = [
                    (idx, str(col).strip())
                    for idx, col in enumerate(header_row)
                    if col is not None and str(col).strip() in _TIME_GUARD_COLS
                ]
                for row_num, r_vals in enumerate(rows_iter, start=2):
                    for col_idx, col_name in time_col_indices:
                        if col_idx < len(r_vals):
                            cell_val = r_vals[col_idx]
                            if isinstance(cell_val, (datetime.time, datetime.datetime)):
                                raise ValueError(
                                    f"Worksheet {sheet_name!r} row {row_num} column {col_name!r} contains an "
                                    f"Excel clock-time object ({cell_val!r}). Excel silently converts '20:00' "
                                    "into 20:00:00 (20 hours!). Enter seconds (1200) or minutes ('20m'), "
                                    "or format the column as Text ('@') before typing."
                                )
        finally:
            wb_check.close()

        raw_sheets = pd.read_excel(path, sheet_name=None, dtype=str, keep_default_na=False, engine="openpyxl")
        cleaned: dict[str, pd.DataFrame] = {}
        for name, df in raw_sheets.items():
            # Convert empty strings to None on non-ID columns while preserving '001' strings
            df = df.replace("", pd.NA).dropna(how="all").reset_index(drop=True)
            cleaned[name] = df
        return cleaned
    except ImportError:
        pass

    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    result: dict[str, pd.DataFrame] = {}
    total_fallback_box = [0]

    def _read_zip_member(zf: zipfile.ZipFile, member: str) -> bytes:
        info = zf.getinfo(member)
        data = _read_zip_entry_bounded(
            zf,
            info,
            max_member_bytes=_MAX_XLSX_MEMBER_BYTES,
            total_bytes_box=total_fallback_box,
            max_total_bytes=_MAX_XLSX_TOTAL_BYTES,
        )
        _assert_safe_xml_bytes(member, data)
        return data

    with zipfile.ZipFile(path, "r") as zf:
        time_style_indices: set[int] = set()
        if "xl/styles.xml" in zf.namelist():
            st_root = ET.fromstring(_read_zip_member(zf, "xl/styles.xml"))
            custom_time_fmts: set[int] = set()
            for nf in st_root.findall(".//main:numFmts/main:numFmt", ns):
                try:
                    nf_id = int(nf.attrib.get("numFmtId", "-1"))
                except ValueError:
                    continue
                code = str(nf.attrib.get("formatCode", "")).lower()
                if any(tok in code for tok in ("h:mm", "mm:ss", "hh:mm", "yyyy", "dd/mm", "mm/dd")):
                    custom_time_fmts.add(nf_id)
            builtin_time_fmts = set(range(14, 23)) | {45, 46, 47}
            xfs_el = st_root.find("main:cellXfs", ns)
            if xfs_el is not None:
                for xf_idx, xf in enumerate(xfs_el.findall("main:xf", ns)):
                    try:
                        nf_id = int(xf.attrib.get("numFmtId", "0"))
                    except ValueError:
                        continue
                    if nf_id in builtin_time_fmts or nf_id in custom_time_fmts:
                        time_style_indices.add(xf_idx)

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(_read_zip_member(zf, "xl/sharedStrings.xml"))
            for si in ss_root.findall("main:si", ns):
                texts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(texts))

        wb_root = ET.fromstring(_read_zip_member(zf, "xl/workbook.xml"))
        rels_root = ET.fromstring(_read_zip_member(zf, "xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        for sheet_el in wb_root.findall(".//main:sheet", ns):
            s_name = sheet_el.attrib["name"]
            r_id = sheet_el.attrib[rel_ns]
            target = rel_map[r_id].lstrip("/")
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            ws_root = ET.fromstring(_read_zip_member(zf, target))
            parsed_rows: list[dict[int, str]] = []
            max_col = -1
            for row_el in ws_root.findall(".//main:sheetData/main:row", ns):
                row_dict: dict[int, str] = {}
                for c_el in row_el.findall("main:c", ns):
                    c_idx = _col_index_from_ref(c_el.attrib.get("r", "A1"))
                    max_col = max(max_col, c_idx)
                    c_type = c_el.attrib.get("t", "")
                    if c_type == "inlineStr":
                        val = "".join(t.text or "" for t in c_el.findall(".//main:t", ns))
                    elif c_type == "s":
                        v_el = c_el.find("main:v", ns)
                        if v_el is not None and v_el.text is not None:
                            s_idx = int(v_el.text)
                            if s_idx < 0 or s_idx >= len(shared_strings):
                                raise ValueError(
                                    f"Malformed .xlsx sharedStrings index {s_idx} (table size {len(shared_strings)})"
                                )
                            val = shared_strings[s_idx]
                        else:
                            val = ""
                    else:
                        v_el = c_el.find("main:v", ns)
                        if c_el.find("main:f", ns) is not None and (
                            v_el is None or v_el.text is None or v_el.text == ""
                        ):
                            raise ValueError(
                                f"Sheet {s_name!r} cell {c_el.attrib.get('r', '')!r} contains an uncached Excel formula "
                                "without a stored result; save calculated values or enter literal numbers/strings."
                            )
                        val = v_el.text if v_el is not None and v_el.text is not None else ""
                        s_attr = c_el.attrib.get("s")
                        if val != "" and s_attr is not None and s_attr.isdigit() and int(s_attr) in time_style_indices:
                            raise ValueError(
                                f"Sheet {s_name!r} cell {c_el.attrib.get('r', '')!r} contains an Excel date/time "
                                f"serial ({val!r}). Excel converts unquoted '20:00' into 20 hours (0.8333 days); "
                                "enter plain seconds (e.g. '1200') or suffixed minutes (e.g. '20m') in a Text (@) cell."
                            )
                    row_dict[c_idx] = val
                parsed_rows.append(row_dict)

            if not parsed_rows or max_col < 0:
                result[s_name] = pd.DataFrame()
                continue
            headers = [parsed_rows[0].get(i, f"col_{i}") for i in range(max_col + 1)]
            records: list[list[Any]] = []
            for r_dict in parsed_rows[1:]:
                row_vals = [r_dict.get(i) if r_dict.get(i, "") != "" else pd.NA for i in range(max_col + 1)]
                if any(pd.notna(v) for v in row_vals):
                    records.append(row_vals)
            result[s_name] = pd.DataFrame(records, columns=headers)
    return result


# --------------------------------------------------------------------------- #
# Project Initialization & Sheet Compilation
# --------------------------------------------------------------------------- #
def _measure_h5_quick(path: str | Path) -> dict[str, Any]:
    """Inspect MaxOne/MaxTwo H5 (or `;`-separated multi-H5) or fallback raw HDF5 dimensions safely."""
    parts = split_recording_paths(path)
    joined_path = ";".join(str(p) for p in parts)
    try:
        info = inspect_maxwell_h5(joined_path, hash_mode="none")
        lfp_ok = (not info.spike_only) and (info.hardware_hpf_hz <= 5.0)
        est_gib = (info.n_channels * info.n_frames * 2) / (1024.0**3)
        return {
            "recording_id": info.recording_id,
            "recording_path": joined_path,
            "duration_s": round(float(info.duration_s), 4),
            "sampling_rate_hz": float(info.sampling_rate_hz),
            "hpf_hz": float(info.hardware_hpf_hz),
            "lfp_eligible": "yes" if lfp_ok else "no_high_hpf",
            "n_channels": int(info.n_channels),
            "events_in_h5": int(info.events_in_h5),
            "estimated_cache_gib": round(est_gib, 3),
        }
    except Exception:
        try:
            total_frames = 0
            n_ch = 0
            fs = 0.0
            hpf = 300.0
            for seg_path in parts:
                with h5py.File(seg_path, "r") as handle:
                    ds = _discover_maxwell_datastore(handle)
                    raw = handle[f"{ds}/groups/routed/raw"]
                    fs = float(handle[f"{ds}/settings/sampling"][0])
                    hpf = float(handle[f"{ds}/settings/hpf"][0]) if f"{ds}/settings/hpf" in handle else 300.0
                    seg_ch, seg_fr = map(int, raw.shape)
                    n_ch = seg_ch
                    total_frames += seg_fr
            return {
                "recording_id": parts[0].stem,
                "recording_path": joined_path,
                "duration_s": round(total_frames / fs, 4),
                "sampling_rate_hz": fs,
                "hpf_hz": hpf,
                "lfp_eligible": "yes" if hpf <= 5.0 else "no_high_hpf",
                "n_channels": n_ch,
                "events_in_h5": 0,
                "estimated_cache_gib": round((n_ch * total_frames * 2) / (1024.0**3), 3),
            }
        except Exception:
            rec = load_recording(joined_path, reader="auto")
            fs = float(rec.sampling_frequency)
            n_ch = int(rec.get_num_channels())
            n_fr = int(rec.get_num_frames())
            return {
                "recording_id": parts[0].stem,
                "recording_path": joined_path,
                "duration_s": round(n_fr / fs, 4),
                "sampling_rate_hz": fs,
                "hpf_hz": float("nan"),
                "lfp_eligible": "unknown",
                "n_channels": n_ch,
                "events_in_h5": 0,
                "estimated_cache_gib": round((n_ch * n_fr * 2) / (1024.0**3), 3),
            }


def _default_phase_rows_for_recording(rec_id: str, duration_s: float, template: str) -> list[dict[str, Any]]:
    t_str = str(template).strip().lower()
    if t_str == "blocker-challenge":
        t1 = round(min(600.0, duration_s / 3.0), 2)
        t2 = round(min(1200.0, 2.0 * duration_s / 3.0), 2)
        return [
            {"recording_id": rec_id, "event_id": "phase_01", "role": "baseline", "phase": "baseline_ACSF", "condition": "ACSF", "concentration_uM": 0.0, "start_time": "0", "stop_time": f"{t1}"},
            {"recording_id": rec_id, "event_id": "phase_02", "role": "pretreatment_blocker", "phase": "blocker_INHIBITOR", "condition": "INHIBITOR", "concentration_uM": 10.0, "start_time": f"{t1}", "stop_time": f"{t2}"},
            {"recording_id": rec_id, "event_id": "phase_03", "role": "challenge_depolarizing", "phase": "challenge_high_KCl", "condition": "KCl_25mM", "concentration_uM": 25000.0, "start_time": f"{t2}", "stop_time": "END"},
        ]
    if t_str == "dose-response":
        q1 = round(duration_s * 0.25, 2)
        q2 = round(duration_s * 0.50, 2)
        q3 = round(duration_s * 0.75, 2)
        return [
            {"recording_id": rec_id, "event_id": "phase_01", "role": "baseline", "phase": "baseline_VEHICLE", "condition": "VEHICLE", "concentration_uM": 0.0, "start_time": "0", "stop_time": f"{q1}"},
            {"recording_id": rec_id, "event_id": "phase_02", "role": "drug", "phase": "drug_DOSE_1", "condition": "DRUG", "concentration_uM": 0.1, "start_time": f"{q1}", "stop_time": f"{q2}"},
            {"recording_id": rec_id, "event_id": "phase_03", "role": "drug", "phase": "drug_DOSE_2", "condition": "DRUG", "concentration_uM": 1.0, "start_time": f"{q2}", "stop_time": f"{q3}"},
            {"recording_id": rec_id, "event_id": "phase_04", "role": "drug", "phase": "drug_DOSE_3", "condition": "DRUG", "concentration_uM": 10.0, "start_time": f"{q3}", "stop_time": "END"},
        ]
    if t_str == "cohort-compare":
        return [
            {"recording_id": rec_id, "event_id": "phase_01", "role": "baseline", "phase": "baseline_ACSF", "condition": "ACSF", "concentration_uM": 0.0, "start_time": "0", "stop_time": "END"},
        ]
    # Default: washin-washout
    t1 = round(min(1200.0, duration_s / 3.0), 2)
    t2 = round(min(3000.0, 2.0 * duration_s / 3.0), 2)
    return [
        {"recording_id": rec_id, "event_id": "phase_01", "role": "baseline", "phase": "baseline_VEHICLE", "condition": "VEHICLE", "concentration_uM": 0.0, "start_time": "0", "stop_time": f"{t1}"},
        {"recording_id": rec_id, "event_id": "phase_02", "role": "drug", "phase": "drug_DRUG", "condition": "DRUG", "concentration_uM": 1.0, "start_time": f"{t1}", "stop_time": f"{t2}"},
        {"recording_id": rec_id, "event_id": "phase_03", "role": "washout", "phase": "washout_after_DRUG", "condition": "VEHICLE", "concentration_uM": 0.0, "start_time": f"{t2}", "stop_time": "END"},
    ]


def init_experiment_project(
    h5_dir: str | Path,
    project_dir: str | Path,
    *,
    protocol_template: str = "washin-washout",
    config_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Scan `.h5` files and create a ready-to-edit `experiment_sheet.xlsx` + `project.yaml`."""
    src_dir = Path(h5_dir).expanduser().resolve()
    proj = Path(project_dir).expanduser().resolve()
    if not src_dir.exists():
        raise FileNotFoundError(f"H5 directory not found: {src_dir}")

    h5_files = sorted(
        [p for p in ( [src_dir] if src_dir.is_file() else list(src_dir.rglob("*.h5")) + list(src_dir.rglob("*.hdf5")) ) if p.is_file()]
    )
    if not h5_files:
        raise ValueError(f"No .h5 / .hdf5 files found under {src_dir}")

    sheet_path = proj / "experiment_sheet.xlsx"
    proj_yaml = proj / "project.yaml"
    if (sheet_path.exists() or proj_yaml.exists()) and not overwrite:
        raise FileExistsError(
            f"Project files already exist in {proj} ({sheet_path.name}). Pass --overwrite to regenerate."
        )

    rec_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    skipped_h5: list[str] = []
    seen_ids: set[str] = set()

    for idx, h5_file in enumerate(h5_files, start=1):
        try:
            info = _measure_h5_quick(h5_file)
        except Exception as exc:
            warnings.warn(
                f"Skipping unreadable/non-MEA HDF5 file {h5_file}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            skipped_h5.append(str(h5_file))
            continue
        raw_rec_id = str(info["recording_id"]).replace(".raw", "")
        rec_id = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_rec_id).strip("._-") or f"rec_{idx:03d}"
        if rec_id in seen_ids:
            rec_id = f"{rec_id}_{idx:02d}"
        seen_ids.add(rec_id)

        rec_rows.append(
            {
                "recording_id": rec_id,
                "subject_id": f"ANIMAL_{idx:03d}",
                "slice_id": f"SLICE_{idx:03d}",
                "experimental_unit_id": f"SLICE_{idx:03d}",
                "group": "Group_A",
                "treatment_arm": "Drug",
                "duration_s": info["duration_s"],
                "hpf_hz": info["hpf_hz"],
                "lfp_eligible": info["lfp_eligible"],
                "estimated_cache_gib": info["estimated_cache_gib"],
                "events_in_h5": info["events_in_h5"],
                "recording_path": info["recording_path"],
            }
        )
        phase_rows.extend(_default_phase_rows_for_recording(rec_id, float(info["duration_s"]), protocol_template))

    if not rec_rows:
        raise ValueError(
            f"No readable MEA .h5 recordings found under {src_dir} "
            f"(skipped {len(skipped_h5)} unreadable file(s): {skipped_h5[:5]})"
        )

    # Auto-infer shared donor/animal subject_id when >=2 filenames share `<donor>_(slice|s|well|rec|chip)<N>`
    prefix_counts: dict[str, int] = {}
    inferred_prefixes: list[str | None] = []
    for r in rec_rows:
        m = _DONOR_STEM_RE.match(str(r["recording_id"]))
        pref = m.group(1).strip("._-") if m else None
        inferred_prefixes.append(pref if pref else None)
        if pref:
            prefix_counts[pref] = prefix_counts.get(pref, 0) + 1
    shared_prefixes = {p for p, cnt in prefix_counts.items() if cnt >= 2}
    if shared_prefixes:
        for r, pref in zip(rec_rows, inferred_prefixes):
            if pref in shared_prefixes:
                r["subject_id"] = pref

    pulses_df = pd.DataFrame(
        columns=[
            "recording_id",
            "train_id",
            "stim_type",
            "pulse_time_s",
            "start_time",
            "stop_time",
            "frequency_hz",
            "n_pulses",
            "pulse_duration_ms",
            "blank_before_ms",
            "blank_after_ms",
        ]
    )
    proj.mkdir(parents=True, exist_ok=True)
    write_excel_workbook(
        sheet_path,
        {
            "Recordings": pd.DataFrame(rec_rows),
            "Phases": pd.DataFrame(phase_rows),
            "Pulses": pulses_df,
        },
    )

    default_cfg = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else bundled_config_path("maxwell_pharmacology.yaml")
    )
    project_meta = {
        "schema_version": "2.0",
        "project_dir": str(proj),
        "sheet_path": str(sheet_path),
        "derivatives_dir": str(proj / "derivatives"),
        "config_path": str(default_cfg),
        "default_recipe": protocol_template,
        "primary_sorter": "kilosort4",
        "n_recordings_discovered": len(rec_rows),
        "total_estimated_cache_gib": round(sum(float(r["estimated_cache_gib"]) for r in rec_rows), 3),
    }
    proj_yaml.write_text(yaml.safe_dump(project_meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return project_meta


_PLACEHOLDER_SUBJECT_RE = re.compile(r"^ANIMAL_\d{3,}$")


def _detect_sequential_placeholder_subjects(recordings_df: pd.DataFrame) -> bool:
    """Detect untouched default `ANIMAL_001..ANIMAL_N` placeholders in multi-recording cohorts."""
    if recordings_df is None or len(recordings_df) < 2 or "subject_id" not in recordings_df.columns:
        return False
    sids = recordings_df["subject_id"].astype(str).str.strip().tolist()
    return any(_PLACEHOLDER_SUBJECT_RE.match(s) for s in sids)


def compile_experiment_sheet(
    sheet_path: str | Path,
    output_metadata_dir: str | Path,
    *,
    duration_tolerance_s: float = 2.0,
    allow_partial_coverage: bool = False,
    strict_subject_ids: bool = False,
    auto_read_h5_pulses: bool = True,
    default_blank_before_ms: float = 0.2,
    default_blank_after_ms: float = 1.5,
) -> dict[str, Any]:
    """Validate `experiment_sheet.xlsx` (or CSV folder), snap `END` to H5 duration, and emit CSV contracts."""
    src = Path(sheet_path).expanduser().resolve()
    if src.is_dir():
        rec_raw = read_table(src / "Recordings.csv")
        ph_raw = read_table(src / "Phases.csv")
        pul_raw = read_table(src / "Pulses.csv") if (src / "Pulses.csv").is_file() else pd.DataFrame()
    elif src.suffix.lower() == ".xlsx":
        wb = read_excel_workbook(src)
        if "Recordings" not in wb or "Phases" not in wb:
            raise ValueError(f"{src} must contain 'Recordings' and 'Phases' worksheets (found: {list(wb.keys())})")
        rec_raw = wb["Recordings"]
        ph_raw = wb["Phases"]
        pul_raw = wb.get("Pulses", pd.DataFrame())
    else:
        raise ValueError(f"Unsupported experiment sheet path: {src} (provide .xlsx or folder of CSVs)")

    if rec_raw.empty or ph_raw.empty:
        raise ValueError("Recordings and Phases sheets must not be empty")

    # Normalize Recordings table
    rec_records: list[dict[str, Any]] = []
    duration_by_rec: dict[str, float] = {}
    h5_parts_by_rec: dict[str, list[Path]] = {}

    for row in rec_raw.to_dict(orient="records"):
        rec_id = _clean_str(row.get("recording_id"))
        if not rec_id:
            raise ValueError("Recordings sheet contains a row with missing recording_id")
        raw_path_str = _clean_str(row.get("recording_path"))
        if not raw_path_str:
            raise ValueError(f"Recordings sheet is missing recording_path for {rec_id!r}")
        r_parts = split_recording_paths(raw_path_str, base_dir=src.parent)
        joined_r_path = ";".join(str(p) for p in r_parts)
        h5_parts_by_rec[rec_id] = r_parts

        hpf_val: float | None = None
        if all(p.is_file() for p in r_parts):
            measured = _measure_h5_quick(joined_r_path)
            dur_s = float(measured["duration_s"])
            if measured.get("hpf_hz") is not None and np.isfinite(float(measured["hpf_hz"])):
                hpf_val = float(measured["hpf_hz"])
        elif _clean_str(row.get("duration_s")):
            dur_s = float(row["duration_s"])
        else:
            raise FileNotFoundError(
                f"H5 file does not exist and duration_s is missing for {rec_id!r}: {joined_r_path}"
            )
        if hpf_val is None and _clean_str(row.get("hpf_hz")):
            try:
                cand_hpf = float(row["hpf_hz"])
                if np.isfinite(cand_hpf):
                    hpf_val = cand_hpf
            except (TypeError, ValueError):
                hpf_val = None
        duration_by_rec[rec_id] = dur_s

        subj = (
            _clean_str(row.get("subject_id"))
            or _clean_str(row.get("experimental_unit_id"))
            or rec_id
        )
        slice_id = (
            _clean_str(row.get("slice_id"))
            or _clean_str(row.get("experimental_unit_id"))
            or subj
        )
        exp_unit = _clean_str(row.get("experimental_unit_id")) or slice_id
        grp = _clean_str(row.get("group"), default="all")
        arm = _clean_str(row.get("treatment_arm"), default="all")
        rec_entry: dict[str, Any] = {
            "recording_id": rec_id,
            "recording_path": joined_r_path,
            "experimental_unit_id": exp_unit,
            "subject_id": subj,
            "slice_id": slice_id,
            "group": grp,
            "treatment_arm": arm,
            "duration_s": dur_s,
        }
        if hpf_val is not None:
            rec_entry["hpf_hz"] = hpf_val
        rec_records.append(rec_entry)

    recordings_df = pd.DataFrame(rec_records)
    placeholder_subjects = _detect_sequential_placeholder_subjects(recordings_df)
    if placeholder_subjects:
        if strict_subject_ids:
            raise ValueError(
                "Refusing to compile untouched default placeholder subject_id values (ANIMAL_001..N) "
                "under strict_subject_ids=True (--strict-subject-ids); fill true animal/donor IDs in "
                "Recordings.subject_id to prevent slice-level pseudoreplication."
            )
        warnings.warn(
            "Recordings sheet still uses sequential default placeholder subject_id values (ANIMAL_001..N). "
            "Verify true animal/donor IDs in experiment_sheet.xlsx if multiple slices share a donor.",
            UserWarning,
            stacklevel=2,
        )

    # Normalize Phases table with flexible time + 'END' auto-alignment
    event_records: list[dict[str, Any]] = []
    ph_raw = ph_raw.copy()
    ph_raw["recording_id"] = ph_raw["recording_id"].astype(str).str.strip()

    for rec_id, grp in ph_raw.groupby("recording_id", sort=False):
        if rec_id not in duration_by_rec:
            raise ValueError(f"Phases sheet references unknown recording_id={rec_id!r}")
        h5_dur = duration_by_rec[rec_id]
        rec_meta = recordings_df.loc[recordings_df["recording_id"] == rec_id].iloc[0]

        prev_stop: float | None = None
        for idx, p_row in enumerate(grp.to_dict(orient="records"), start=1):
            start_raw = p_row.get("start_time") if "start_time" in p_row and pd.notna(p_row.get("start_time")) else p_row.get("start_s")
            stop_raw = p_row.get("stop_time") if "stop_time" in p_row and pd.notna(p_row.get("stop_time")) else p_row.get("stop_s")
            start_s = parse_flexible_time_spec(start_raw, duration_s=h5_dur, allow_end=False)
            stop_s = parse_flexible_time_spec(stop_raw, duration_s=h5_dur, allow_end=True)

            if prev_stop is not None and not allow_partial_coverage and abs(start_s - prev_stop) > 1e-4:
                raise ValueError(
                    f"Recording {rec_id!r} phase {idx} is not contiguous: expected start={prev_stop:g}s, got {start_s:g}s"
                )
            if stop_s <= start_s:
                raise ValueError(f"Recording {rec_id!r} phase {idx} has stop_s ({stop_s}) <= start_s ({start_s})")
            prev_stop = stop_s

            cond = _clean_str(p_row.get("condition"), default="UNKNOWN")
            role = _clean_str(p_row.get("role"), default="custom").lower()
            phase = _clean_str(p_row.get("phase"), default=f"{role}_{cond}")
            ev_id = _clean_str(p_row.get("event_id"), default=f"condition_{idx:02d}")

            conc_um_txt = _clean_str(p_row.get("concentration_uM"))
            conc_nm_txt = _clean_str(p_row.get("concentration_nM"))
            conc_nm = (
                float(conc_um_txt) * 1000.0
                if conc_um_txt
                else (float(conc_nm_txt) if conc_nm_txt else np.nan)
            )
            event_records.append(
                {
                    "recording_id": rec_id,
                    "animal_id": str(rec_meta["subject_id"]),
                    "slice_id": str(rec_meta["slice_id"]),
                    "experimental_unit": "slice",
                    "event_id": ev_id,
                    "event_class": "condition",
                    "role": role,
                    "condition": cond,
                    "phase": phase,
                    "concentration_nM": conc_nm,
                    "start_s": start_s,
                    "stop_s": stop_s,
                    "source": f"experiment_sheet:{src}",
                    "semantics": "explicit_half_open_intervals_seconds",
                    "confirm_status": "confirmed",
                }
            )

        if prev_stop is not None and not allow_partial_coverage:
            diff = abs(prev_stop - h5_dur)
            if diff > float(duration_tolerance_s):
                raise ValueError(
                    f"Recording {rec_id!r} last phase stops at {prev_stop:.3f}s, which differs from H5 duration "
                    f"{h5_dur:.3f}s by {diff:.3f}s (> tolerance {duration_tolerance_s}s). "
                    "Tip: write 'END' in stop_time to align automatically."
                )

    events_df = pd.DataFrame(event_records)
    require_files = all(all(p.is_file() for p in parts) for parts in h5_parts_by_rec.values())
    _, _, issues, report = validate_analysis_contracts(
        recordings_df, events_df, require_source_files=require_files
    )
    if not report["valid"]:
        raise ValueError("Experiment sheet contract errors:\n" + issues.to_string(index=False))

    # Resolve optional Pulses sheet (individual timestamps, train specs, and/or H5 internal events)
    all_pulses: list[pd.DataFrame] = []
    for rec_id in recordings_df["recording_id"].astype(str):
        h5_dur = duration_by_rec[rec_id]
        h5_parts = h5_parts_by_rec[rec_id]
        h5_spec = ";".join(str(p) for p in h5_parts)
        explicit_rows: list[dict[str, Any]] = []
        train_rows: list[dict[str, Any]] = []
        if pul_raw is not None and not pul_raw.empty and "recording_id" in pul_raw.columns:
            sub_p = pul_raw.loc[pul_raw["recording_id"].astype(str).str.strip() == rec_id]
            for pr in sub_p.to_dict(orient="records"):
                pt_txt = _clean_str(pr.get("pulse_time_s"))
                st_txt = _clean_str(pr.get("start_time"))
                b_pre_txt = _clean_str(pr.get("blank_before_ms"))
                b_post_txt = _clean_str(pr.get("blank_after_ms"))
                p_dur_txt = _clean_str(pr.get("pulse_duration_ms"))
                if pt_txt:
                    exp_row: dict[str, Any] = {
                        "recording_id": rec_id,
                        "train_id": _clean_str(pr.get("train_id"), default="sheet_ttl"),
                        "stim_type": _clean_str(pr.get("stim_type"), default="electrical"),
                        "pulse_time_s": parse_flexible_time_spec(pt_txt, duration_s=h5_dur, allow_end=False),
                        "blank_before_ms": float(b_pre_txt) if b_pre_txt else float(default_blank_before_ms),
                        "blank_after_ms": float(b_post_txt) if b_post_txt else float(default_blank_after_ms),
                    }
                    if p_dur_txt:
                        exp_row["pulse_duration_ms"] = float(p_dur_txt)
                    explicit_rows.append(exp_row)
                elif st_txt:
                    s_val = parse_flexible_time_spec(st_txt, duration_s=h5_dur, allow_end=False)
                    stop_txt = _clean_str(pr.get("stop_time"))
                    e_val = (
                        parse_flexible_time_spec(stop_txt, duration_s=h5_dur, allow_end=True)
                        if stop_txt
                        else np.nan
                    )
                    freq_txt = _clean_str(pr.get("frequency_hz"))
                    npul_txt = _clean_str(pr.get("n_pulses"))
                    tr_row: dict[str, Any] = {
                        "recording_id": rec_id,
                        "train_id": _clean_str(pr.get("train_id"), default="train_01"),
                        "stim_type": _clean_str(pr.get("stim_type"), default="electrical"),
                        "start_s": s_val,
                        "stop_s": e_val,
                        "frequency_hz": float(freq_txt) if freq_txt else np.nan,
                        "n_pulses": int(float(npul_txt)) if npul_txt else None,
                        "blank_before_ms": float(b_pre_txt) if b_pre_txt else float(default_blank_before_ms),
                        "blank_after_ms": float(b_post_txt) if b_post_txt else float(default_blank_after_ms),
                    }
                    if p_dur_txt:
                        tr_row["pulse_duration_ms"] = float(p_dur_txt)
                    train_rows.append(tr_row)

        resolved_p = resolve_stimulus_pulses(
            recording_id=rec_id,
            duration_s=h5_dur,
            h5_path=h5_spec if (auto_read_h5_pulses and all(p.is_file() for p in h5_parts)) else None,
            pulses_table=pd.DataFrame(explicit_rows) if explicit_rows else None,
            train_specs=pd.DataFrame(train_rows) if train_rows else None,
            auto_read_h5_events=auto_read_h5_pulses,
            default_blank_before_ms=float(default_blank_before_ms),
            default_blank_after_ms=float(default_blank_after_ms),
        )
        if not resolved_p.empty:
            all_pulses.append(resolved_p)

    out_dir = Path(output_metadata_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_csv = out_dir / "recordings.csv"
    ev_csv = out_dir / "events.csv"

    def _atomic_write_text(target: Path, text: str) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    _atomic_write_text(rec_csv, recordings_df.to_csv(index=False))
    _atomic_write_text(ev_csv, events_df.to_csv(index=False))

    pulses_csv: Path | None = None
    n_total_pulses = 0
    stale_pulses_csv = out_dir / "pulses.csv"
    if all_pulses:
        pulses_merged = pd.concat(all_pulses, ignore_index=True)
        n_total_pulses = len(pulses_merged)
        pulses_csv = stale_pulses_csv
        _atomic_write_text(pulses_csv, pulses_merged.to_csv(index=False))
    elif stale_pulses_csv.exists():
        stale_pulses_csv.unlink()

    manifest = {
        "source_sheet": str(src),
        "source_sheet_sha256": full_sha256(src) if src.is_file() else None,
        "recordings_csv": str(rec_csv),
        "events_csv": str(ev_csv),
        "pulses_csv": str(pulses_csv) if pulses_csv else None,
        "n_recordings": len(recordings_df),
        "n_events": len(events_df),
        "n_pulses": n_total_pulses,
        "allow_partial_coverage": bool(allow_partial_coverage),
        "placeholder_subject_ids_detected": bool(placeholder_subjects),
    }
    _atomic_write_text(out_dir / "protocol_table_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest
