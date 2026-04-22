"""
Problem 2 Fix: OCR Decimal Fixer for SP 16 Design Tables
==========================================================
MinerU's OCR engine misreads decimal points in scanned SP 16 tables as
hyphens or colons:
    0-138   → 0.138   (hyphen as decimal)
    0:456   → 0.456   (colon as decimal)
    391:3   → 391.3
    288-7   → 288.7
    0:001 44 → 0.00144 (space-separated crammed values)

This module fixes these patterns ONLY inside table cells, to avoid
accidentally corrupting non-table text (like IS 456-1978, d-d', times).
"""

import re


def fix_ocr_decimals_in_cell(cell_text: str) -> str:
    """
    Fix OCR-mangled decimal points in a single table cell value.

    Rules (applied in order):
    1. Colon between digits → period: 391:3 → 391.3
    2. Hyphen between digits → period: 288-7 → 288.7
    3. Space-crammed decimal sequences cleaned up:
       0:001 44 → 0.00144

    Safety: Only replaces when pattern is clearly a number (digit-separator-digit),
    NOT when letters are adjacent (to preserve d-d', IS 456-1978, N/mm², etc.)
    """
    text = cell_text.strip()
    if not text:
        return text

    # Skip cells that are clearly text descriptions (contain multiple words)
    # But DO process mixed cells that have numbers in them
    # We'll do targeted replacements on numeric substrings

    # STEP 1: Fix space-crammed decimal values
    # Pattern: "0:001 44" or "0-001 44" → these are two fragments of one number
    # Only when the left part starts with a digit and contains : or -
    # and the right part is purely digits
    text = re.sub(
        r'(\d+[:\-]\d+)\s+(\d+)',
        lambda m: _try_merge_fragments(m.group(1), m.group(2)),
        text
    )

    # STEP 2: Fix colon-as-decimal ONLY in numeric context
    # Pattern: digits:digits where NOT preceded by letter/time-format
    # Match: 391:3, 0:456, 0:002
    # Don't match: 21:30 (could be page ref, but in SP 16 tables these are
    #              actually decimals like 21.30, so we fix them too)
    text = re.sub(
        r'(?<![a-zA-Z])(\d+):(\d+)(?![a-zA-Z])',
        r'\1.\2',
        text
    )

    # STEP 3: Fix hyphen-as-decimal ONLY between digits
    # Match: 0-138, 288-7, 9-807
    # Don't match: d-d', fek-20, IS-456 (letter before/after hyphen)
    text = re.sub(
        r'(?<![a-zA-Z])(\d+)-(\d+)(?![a-zA-Z])',
        r'\1.\2',
        text
    )

    return text


def _try_merge_fragments(left: str, right: str) -> str:
    """
    Merge two fragments like "0:001" + "44" → "0.00144"
    Replace the separator in left with a period, then concatenate.
    """
    # Replace colon or hyphen with period
    merged_left = re.sub(r'[:\-]', '.', left, count=1)
    return merged_left + right


def fix_decimals_in_pipe_table(pipe_table: str) -> str:
    """
    Apply decimal fixes to all cells in a markdown pipe table.

    Input is a markdown pipe table (the output of clean_html_tables.py).
    """
    lines = pipe_table.split('\n')
    fixed_lines = []

    for line in lines:
        if not line.strip().startswith('|'):
            fixed_lines.append(line)
            continue

        # Check if this is the separator row (| --- | --- |)
        if re.match(r'^\|[\s\-|]+\|$', line.strip()):
            fixed_lines.append(line)
            continue

        # Split into cells, fix each, rejoin
        cells = line.split('|')
        fixed_cells = []
        for cell in cells:
            if cell.strip():
                fixed_cells.append(' ' + fix_ocr_decimals_in_cell(cell.strip()) + ' ')
            else:
                fixed_cells.append(cell)

        fixed_lines.append('|'.join(fixed_cells))

    return '\n'.join(fixed_lines)


def fix_decimals_in_markdown(md_text: str) -> str:
    """
    Find all markdown pipe tables in a document and fix OCR decimals
    in their cell values. Non-table text is left untouched.
    """
    # Match pipe tables: lines starting with | that have at least a header + separator
    table_pattern = re.compile(
        r'((?:^\|.+\|$\n?)+)',
        re.MULTILINE
    )

    def fix_table_match(match):
        table_text = match.group(0)
        # Only fix if it has the separator row (it's actually a pipe table)
        if re.search(r'^\|[\s\-|]+\|$', table_text, re.MULTILINE):
            return fix_decimals_in_pipe_table(table_text)
        return table_text

    return table_pattern.sub(fix_table_match, md_text)


# ──────────────────────────────────────────────────────────
# CLI: Test on SP 16
# ──────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from pathlib import Path

    # First apply Problem 1 fix to get pipe tables, then apply Problem 2 fix
    from clean_html_tables import clean_all_tables_in_markdown

    sp16_path = Path(__file__).parent.parent.parent / "data" / "raw" / "parsed_output" / "output" / "sp16" / \
        "is.sp.16.1980 (1)" / "auto" / "is.sp.16.1980 (1).md"

    content = sp16_path.read_text(encoding='utf-8')

    # Step 1: Clean ghost rows + convert to pipe tables
    step1 = clean_all_tables_in_markdown(content, convert_to_pipe=True)

    # Step 2: Fix decimals
    step2 = fix_decimals_in_markdown(step1)

    # Count fixes
    hyphens_before = len(re.findall(r'(?<![a-zA-Z])\d+-\d+(?![a-zA-Z])', step1))
    hyphens_after = len(re.findall(r'(?<![a-zA-Z])\d+-\d+(?![a-zA-Z])', step2))

    colons_before = len(re.findall(r'(?<![a-zA-Z])\d+:\d+(?![a-zA-Z])', step1))
    colons_after = len(re.findall(r'(?<![a-zA-Z])\d+:\d+(?![a-zA-Z])', step2))

    print(f"SP 16 — Decimal Fix Results")
    print(f"{'='*50}")
    print(f"Hyphen-decimals: {hyphens_before} → {hyphens_after}")
    print(f"Colon-decimals:  {colons_before} → {colons_after}")
    print()

    # Show a specific table example: the stress-strain table (Table A)
    # Find a pipe table that had the mangled values
    pipe_tables = re.findall(r'((?:^\|.+\|$\n?){3,})', step2, re.MULTILINE)
    for i, pt in enumerate(pipe_tables[:5]):
        if any(c in pt for c in ['0.138', '288.7', '342.8', 'STRESS']):
            print(f"SAMPLE TABLE (index {i}):")
            lines = pt.strip().split('\n')
            for line in lines[:8]:
                print(f"  {line}")
            print()
            break
    else:
        # Show the first table with actual decimal values
        for i, pt in enumerate(pipe_tables):
            if re.search(r'\d+\.\d+', pt):
                print(f"SAMPLE TABLE WITH FIXED DECIMALS (index {i}):")
                lines = pt.strip().split('\n')
                for line in lines[:8]:
                    print(f"  {line}")
                print()
                break
