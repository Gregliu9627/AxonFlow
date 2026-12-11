#!/usr/bin/env python3
"""Wheel-safe cache inventory and cleanup for `prepared_ap/recording.dat`."""

from __future__ import annotations

import argparse
import json
import math
import stat as stat_mod
from pathlib import Path
from typing import Any, Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Exact derivatives root to inspect")
    parser.add_argument("--minimum-gib", type=float, default=1.0)
    parser.add_argument("--apply", action="store_true", help="Delete listed cache files")
    parser.add_argument(
        "--confirm-root",
        help="Required with --apply; must exactly equal the resolved root path.",
    )
    return parser.parse_args(argv)


def candidates(root: Path, minimum_bytes: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    root_resolved = root.resolve()
    for path in root_resolved.rglob("recording.dat"):
        # Check symlink status BEFORE resolving so a symlink inside prepared_ap/
        # cannot trick cleanup into unlinking an external target file.
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != root_resolved and parent.is_relative_to(root_resolved)):
            continue
        if path.parent.name != "prepared_ap":
            continue
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(root_resolved)
        except ValueError:
            continue
        if resolved.parent.name != "prepared_ap":
            continue
        st = resolved.lstat()
        if not stat_mod.S_ISREG(st.st_mode):
            continue
        if st.st_size < minimum_bytes:
            continue
        rows.append(
            {
                "path": str(resolved),
                "relative_path": str(relative),
                "size_bytes": st.st_size,
                "size_gib": st.st_size / 1024**3,
                "inode": st.st_ino,
                "hardlink_count": st.st_nlink,
                "reclaimable_bytes_estimate": st.st_size if st.st_nlink == 1 else 0,
            }
        )
    return sorted(rows, key=lambda item: item["path"])


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"root is not a directory: {root}")
    if not math.isfinite(args.minimum_gib) or args.minimum_gib < 0:
        raise SystemExit(f"--minimum-gib must be finite and >= 0, got {args.minimum_gib!r}")
    rows = candidates(root, int(args.minimum_gib * 1024**3))
    deleted: list[str] = []
    if args.apply:
        if (
            args.confirm_root is None
            or not str(args.confirm_root).strip()
            or Path(args.confirm_root).expanduser().resolve() != root
        ):
            raise SystemExit("--apply requires --confirm-root equal to the resolved root")
        for item in rows:
            path = Path(item["path"])
            resolved = path.resolve()
            has_symlink_ancestor = False
            cur = path.parent
            while cur != cur.parent and cur != root:
                if cur.is_symlink():
                    has_symlink_ancestor = True
                    break
                cur = cur.parent
            if (
                path.parent.name != "prepared_ap"
                or path.name != "recording.dat"
                or path.is_symlink()
                or has_symlink_ancestor
                or not resolved.is_relative_to(root)
                or not path.is_file()
            ):
                raise RuntimeError(f"safety contract failed for {path}")
            path.unlink()
            deleted.append(item["path"])
    candidate_bytes = sum(item["size_bytes"] for item in rows)
    reclaimable_bytes = sum(item["reclaimable_bytes_estimate"] for item in rows)
    summary = {
        "root": str(root),
        "mode": "apply" if args.apply else "dry_run",
        "applied": bool(args.apply),
        "n_candidates": len(rows),
        "candidate_bytes": candidate_bytes,
        "reclaimable_bytes_estimate": reclaimable_bytes,
        "total_gib": float(reclaimable_bytes) / float(1024**3),
        "preservation_rule": "Only exact prepared_ap/recording.dat files are eligible.",
        "files": rows,
        "deleted": deleted,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
