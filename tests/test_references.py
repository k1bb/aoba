"""Integrity and textbook-synchronization tests for docs/references.csv."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCES_CSV = REPO_ROOT / "docs" / "references.csv"
TEXTBOOK_MD = REPO_ROOT / "docs" / "textbook" / "ESM_Textbook_AOBA.md"
SYNC_SCRIPT = REPO_ROOT / "scripts" / "sync_references.py"

YEAR_RE = re.compile(r"^\d{4}[a-z]?(?:/\d{4}[a-z]?)?$")


def _load_sync_module():
    spec = importlib.util.spec_from_file_location("sync_references", SYNC_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_references_csv_schema_and_integrity() -> None:
    sync_mod = _load_sync_module()
    assert REFERENCES_CSV.is_file(), f"Missing {REFERENCES_CSV}"
    rows = sync_mod.load_references(REFERENCES_CSV)
    assert len(rows) >= 400, f"Unexpectedly few rows in {REFERENCES_CSV}: {len(rows)}"

    seen_ids: set[str] = set()
    seen_cite_keys: set[str] = set()
    for idx, row in enumerate(rows, start=2):
        ref_id = row["ref_id"].strip()
        cite_key = row["cite_key"].strip()
        assert ref_id.startswith("ref-"), f"Row {idx}: ref_id must start with 'ref-': {ref_id!r}"
        assert ref_id not in seen_ids, f"Row {idx}: duplicate ref_id {ref_id!r}"
        seen_ids.add(ref_id)

        assert "|" in cite_key, f"Row {idx}: cite_key must be 'author|year': {cite_key!r}"
        assert cite_key not in seen_cite_keys, f"Row {idx}: duplicate cite_key {cite_key!r}"
        seen_cite_keys.add(cite_key)

        assert row["authors"].strip(), f"Row {idx} ({ref_id}): empty authors"
        assert row["title"].strip(), f"Row {idx} ({ref_id}): empty title"
        assert YEAR_RE.match(row["year"].strip()), f"Row {idx} ({ref_id}): invalid year {row['year']!r}"
        assert row["in_textbook"].strip().lower() in {"true", "false"}, (
            f"Row {idx} ({ref_id}): in_textbook must be 'true' or 'false'"
        )

        modules_raw = row["modules"].strip()
        if modules_raw:
            for mod_path in modules_raw.split(";"):
                p = mod_path.strip()
                assert p and (REPO_ROOT / p).is_file(), (
                    f"Row {idx} ({ref_id}): referenced module does not exist: {p!r}"
                )


def test_textbook_references_in_sync_with_csv() -> None:
    sync_mod = _load_sync_module()
    ok, msg = sync_mod.sync_textbook(REFERENCES_CSV, TEXTBOOK_MD, check_only=True)
    assert ok, msg
