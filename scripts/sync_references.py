#!/usr/bin/env python3
"""Synchronize the ESM textbook bibliography from docs/references.csv.

`docs/references.csv` is the single source of truth for citations used across
AOBA model modules, formulation documents, and the `## 参考文献` section of
`docs/textbook/ESM_Textbook_AOBA.md`.

Usage:
    python scripts/sync_references.py          # Regenerate textbook bibliography
    python scripts/sync_references.py --check  # Exit non-zero if out of sync
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO_ROOT / "docs" / "references.csv"
DEFAULT_TEXTBOOK = REPO_ROOT / "docs" / "textbook" / "ESM_Textbook_AOBA.md"

CSV_COLUMNS = [
    "ref_id",
    "cite_key",
    "authors",
    "year",
    "title",
    "venue",
    "doi",
    "url",
    "in_textbook",
    "component",
    "modules",
    "equation_tags",
    "notes",
]

REFS_HEADER_RE = re.compile(r"^## 参考文献\s*$", re.MULTILINE)
TEXTBOOK_INTRO = (
    "第 0 章〜第 14 章で引用した全文献を第一著者姓のアルファベット順（同一第一著者は出版年順）に収録する。"
)


def _format_doi_label(doi: str) -> str:
    """Escape HTML and Markdown-link brackets inside `[DOI: ...]` display text."""
    return html.escape(doi, quote=False).replace("[", "&#91;").replace("]", "&#93;")


def _format_doi_url(doi: str) -> str:
    """Percent-encode DOI characters that can break Markdown link delimiters."""
    return "https://doi.org/" + quote(doi, safe="/:.,-_~")


def _sort_key(row: dict[str, str]) -> tuple[str, str, str]:
    ck = row["cite_key"].strip()
    if "|" in ck:
        a_part, y_part = ck.split("|", 1)
    else:
        a_part, y_part = ck, row["year"].strip()
    a_ascii = unicodedata.normalize("NFKD", a_part).encode("ascii", "ignore").decode("ascii").lower()
    return (a_ascii, y_part, row["ref_id"].strip())


def format_reference_line(row: dict[str, str]) -> str:
    """Render one CSV row into the HTML-anchored Markdown format consumed by build_textbook_site.py."""
    ref_id = row["ref_id"].strip()
    cite_key = row["cite_key"].strip()
    authors = row["authors"].strip()
    year = row["year"].strip()
    title = row["title"].strip()
    venue = row["venue"].strip()
    doi = row["doi"].strip()
    url = row["url"].strip()

    parts = [
        f'- <span id="{ref_id}" class="ref-anchor" data-cite-key="{cite_key}"></span>'
        f"**{authors} ({year})**, *{title}*"
    ]
    if venue:
        parts.append(f", {venue}")

    line = "".join(parts)
    if doi:
        if not line.endswith("."):
            line += "."
        line += f" [DOI: {_format_doi_label(doi)}]({_format_doi_url(doi)})"
    elif url:
        if not line.endswith("."):
            line += "."
        line += f" [Link]({url})"
    return line


def load_references(csv_path: Path = DEFAULT_CSV) -> list[dict[str, str]]:
    """Load `docs/references.csv` and validate its header columns."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError(
                f"Expected columns {CSV_COLUMNS} in {csv_path}, got {reader.fieldnames}"
            )
        return list(reader)


def render_textbook_refs_section(rows: list[dict[str, str]]) -> str:
    """Render the complete `## 参考文献` section for `in_textbook == 'true'` rows."""
    selected = [r for r in rows if r["in_textbook"].strip().lower() == "true"]
    selected.sort(key=_sort_key)
    lines = ["## 参考文献", "", TEXTBOOK_INTRO, ""]
    lines.extend(format_reference_line(r) for r in selected)
    return "\n".join(lines) + "\n"


def sync_textbook(
    csv_path: Path = DEFAULT_CSV,
    textbook_path: Path = DEFAULT_TEXTBOOK,
    *,
    check_only: bool = False,
) -> tuple[bool, str]:
    """Synchronize (or check) the textbook bibliography section.

    Returns ``(in_sync, message)``.
    """
    rows = load_references(csv_path)
    expected_section = render_textbook_refs_section(rows)

    text = textbook_path.read_text(encoding="utf-8")
    match = REFS_HEADER_RE.search(text)
    if match is None:
        raise ValueError(f"Could not find '## 参考文献' heading in {textbook_path}")

    prefix = text[: match.start()]
    current_section = text[match.start() :]
    if current_section == expected_section:
        n_tb = sum(1 for r in rows if r["in_textbook"].strip().lower() == "true")
        return True, f"In sync: {n_tb} textbook entries ({len(rows)} total in {csv_path.name})."

    if check_only:
        cur_lines = current_section.splitlines()
        exp_lines = expected_section.splitlines()
        first_diff = None
        for idx, (a, b) in enumerate(zip(cur_lines, exp_lines), start=1):
            if a != b:
                first_diff = f"line +{idx}:\n  textbook: {a}\n  expected: {b}"
                break
        if first_diff is None:
            first_diff = f"line count differs: textbook={len(cur_lines)} vs expected={len(exp_lines)}"
        return False, f"Out of sync with {csv_path.name} ({first_diff}). Run: python scripts/sync_references.py"

    textbook_path.write_text(prefix + expected_section, encoding="utf-8")
    n_tb = sum(1 for r in rows if r["in_textbook"].strip().lower() == "true")
    return True, f"Updated {textbook_path.name}: wrote {n_tb} entries from {csv_path.name}."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to references.csv")
    parser.add_argument("--textbook", type=Path, default=DEFAULT_TEXTBOOK, help="Path to ESM_Textbook_AOBA.md")
    parser.add_argument("--check", action="store_true", help="Check synchronization without modifying files")
    args = parser.parse_args(argv)

    ok, msg = sync_textbook(args.csv, args.textbook, check_only=args.check)
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
