#!/usr/bin/env python3
"""Inventory or explicitly remove reproducible prepared_ap/recording.dat caches."""

from __future__ import annotations

from maxone_mea.cli_human.cache_cleaner import candidates, main, parse_args

__all__ = ["candidates", "main", "parse_args"]

if __name__ == "__main__":
    raise SystemExit(main())
