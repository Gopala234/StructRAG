"""
Problem 1 Fix: Ghost Row Cleaner for MinerU HTML Tables
========================================================
MinerU exports PDF tables as raw HTML <table> blocks. Many of these
contain dozens of completely empty <tr> rows that:
  - Inflate token count (pushing real context out of the LLM window)
  - Confuse the LLM with a wall of blank cells
  - Dilute embedding quality (empty rows are noise)

This module strips those ghost rows and optionally converts
the cleaned HTML to compact markdown pipe-tables.
"""

import re
from html.parser import HTMLParser


# ──────────────────────────────────────────────────────────
# STEP 1: Remove empty <tr> rows from an HTML table string
# ──────────────────────────────────────────────────────────

def _is_row_empty(row_html: str) -> bool:
    """Return True if every <td> cell in this row is blank/whitespace."""
    cells = re.findall(r'<td[^>]*>(.*?)</td>', row_html, re.DOTALL)
    return all(c.strip() == '' for c in cells)


def clean_ghost_rows(html_table: str) -> str:
    """
    Given a single <table>...</table> HTML string, return it with
    all completely-empty <tr> rows removed.
    """
    def replace_empty_row(match):
        row = match.group(0)
        if _is_row_empty(row):
            return ''  # Drop the row entirely
        return row

    cleaned = re.sub(r'<tr>(.*?)</tr>', replace_empty_row, html_table, flags=re.DOTALL)
    # Collapse resulting double newlines
    cleaned = re.sub(r'\n{3,}', '\n', cleaned)
    return cleaned


# ──────────────────────────────────────────────────────────
# STEP 2: Convert a cleaned HTML table to markdown pipe-table
# ──────────────────────────────────────────────────────────

class _TableExtractor(HTMLParser):
    """Simple parser that extracts rows of cells from an HTML table."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self._current_row = None
        self._current_cell = None
        self._in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self._current_row = []
        elif tag in ('td', 'th'):
            self._current_cell = []
            self._in_cell = True

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self._current_row is not None:
            text = ''.join(self._current_cell).strip()
            # Collapse internal whitespace
            text = ' '.join(text.split())
            self._current_row.append(text)
            self._in_cell = False
        elif tag == 'tr' and self._current_row is not None:
            self.rows.append(self._current_row)
            self._current_row = None

    def handle_data(self, data):
        if self._in_cell and self._current_cell is not None:
            self._current_cell.append(data)


def _merge_partial_rows(rows: list[list[str]]) -> list[list[str]]:
    """
    Merge consecutive rows where one row has values the other lacks.

    MinerU often splits a single logical row across two <tr> elements:
        Row A: ["28 days", "",   ""]
        Row B: ["",        "",   "1.6"]
    This merges them into: ["28 days", "", "1.6"]

    Strategy: if two consecutive rows are "complementary" (non-overlapping
    non-empty cells), merge the second into the first and drop it.
    """
    if len(rows) <= 1:
        return rows

    merged = [rows[0]]

    for row in rows[1:]:
        prev = merged[-1]

        # Ensure same number of columns
        if len(prev) != len(row):
            merged.append(row)
            continue

        # Check if rows are complementary (no column has data in BOTH)
        can_merge = True
        for p, r in zip(prev, row):
            if p.strip() and r.strip():
                can_merge = False
                break

        if can_merge:
            # Merge: fill empty cells in prev with data from current row
            merged[-1] = [
                p if p.strip() else r
                for p, r in zip(prev, row)
            ]
        else:
            merged.append(row)

    return merged


def html_table_to_markdown(html_table: str) -> str:
    """
    Convert a <table>...</table> HTML string to a markdown pipe table.
    Returns the original HTML string if parsing fails or table is empty.
    """
    parser = _TableExtractor()
    try:
        parser.feed(html_table)
    except Exception:
        return html_table  # Fallback: return as-is

    rows = parser.rows
    if not rows:
        return html_table

    # Determine max columns
    max_cols = max(len(r) for r in rows)

    # Pad short rows
    for row in rows:
        while len(row) < max_cols:
            row.append('')

    # Merge partial rows (MinerU split-row fix)
    rows = _merge_partial_rows(rows)

    # Build markdown
    lines = []
    for i, row in enumerate(rows):
        line = '| ' + ' | '.join(row) + ' |'
        lines.append(line)
        if i == 0:
            # Separator after header
            lines.append('| ' + ' | '.join(['---'] * max_cols) + ' |')

    return '\n'.join(lines)


# ──────────────────────────────────────────────────────────
# STEP 3: Process an entire markdown document
# ──────────────────────────────────────────────────────────

def clean_all_tables_in_markdown(md_text: str, convert_to_pipe: bool = True) -> str:
    """
    Find every <table>...</table> in the markdown, clean ghost rows,
    and optionally convert to markdown pipe format.

    Args:
        md_text: Full markdown text of a document.
        convert_to_pipe: If True, convert HTML tables to markdown pipe tables.
                         If False, just strip ghost rows but keep HTML format.

    Returns:
        The cleaned markdown text.
    """
    def process_table(match):
        original = match.group(0)
        cleaned = clean_ghost_rows(original)

        # Check if table is now empty (all rows were ghosts)
        remaining_rows = re.findall(r'<tr>', cleaned)
        if not remaining_rows:
            return ''  # Drop entirely empty tables

        if convert_to_pipe:
            return html_table_to_markdown(cleaned)
        return cleaned

    return re.sub(r'<table>.*?</table>', process_table, md_text, flags=re.DOTALL)


# ──────────────────────────────────────────────────────────
# CLI: Run standalone to test on a single file
# ──────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    from pathlib import Path

    # Test on IS 456
    test_file = Path(__file__).parent.parent.parent / "data" / "raw" / "parsed_output" / "output" / "is456" / \
        "456_2000_amd5_reff2021 (1)" / "auto" / "456_2000_amd5_reff2021 (1).md"

    content = test_file.read_text(encoding='utf-8')

    # Count tables before
    tables_before = re.findall(r'<table>.*?</table>', content, re.DOTALL)
    total_rows_before = sum(len(re.findall(r'<tr>', t)) for t in tables_before)

    # Clean
    cleaned = clean_all_tables_in_markdown(content, convert_to_pipe=True)

    # Count pipe tables in result
    pipe_tables = re.findall(r'(\|.+\|\n\|[-\s|]+\|\n(?:\|.+\|\n)*)', cleaned)

    # Count remaining HTML tables (should be zero)
    remaining_html = re.findall(r'<table>', cleaned)

    print(f"IS 456 — Table Cleaning Results")
    print(f"{'='*50}")
    print(f"HTML tables found:        {len(tables_before)}")
    print(f"Total <tr> rows before:   {total_rows_before}")
    print(f"Converted pipe tables:    {len(pipe_tables)}")
    print(f"Remaining HTML tables:    {len(remaining_html)}")
    print()

    # Show a sample cleaned table
    if pipe_tables:
        print("SAMPLE CLEANED TABLE (first one):")
        print(pipe_tables[0][:500])
        print()

    # Now test the Creep Coefficient table specifically (the worst offender)
    # Find it by looking for "Creep Coefficient" in vicinity
    creep_idx = content.find('Creep Coefficient')
    if creep_idx > 0:
        # Find the table near it
        table_start = content.find('<table>', creep_idx)
        table_end = content.find('</table>', table_start) + len('</table>')
        if table_start > 0 and table_end > 0:
            original_table = content[table_start:table_end]
            original_rows = len(re.findall(r'<tr>', original_table))
            cleaned_table = clean_ghost_rows(original_table)
            cleaned_rows = len(re.findall(r'<tr>', cleaned_table))
            md_table = html_table_to_markdown(cleaned_table)

            print(f"CREEP COEFFICIENT TABLE:")
            print(f"  Original rows: {original_rows}")
            print(f"  After cleaning: {cleaned_rows}")
            print(f"  Markdown result:")
            print(md_table)
