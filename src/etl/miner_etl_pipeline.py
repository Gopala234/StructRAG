"""
MinerU ETL Pipeline: MinerU Markdown → Clean Parquet → Qdrant
===============================================================
Chains the 3 data quality fixes, applies semantic chunking, and outputs
the exact same 7-column Parquet schema used by build_db.py.

Usage:
    python miner_etl_pipeline.py

Output:
    semantic_structural_corpus_MINERU.parquet  (in DB/ directory)
"""

import re
import sys
from pathlib import Path

# Import the 3 fix modules
from clean_html_tables import clean_all_tables_in_markdown
from fix_ocr_decimals import fix_decimals_in_markdown
from inject_image_captions import inject_image_captions


# ════════════════════════════════════════════════════════════
# SOURCE FILE REGISTRY
# ════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "parsed_output" / "output"

SOURCE_FILES = [
    {
        "path": BASE_DIR / "is456" / "456_2000_amd5_reff2021 (1)" / "auto" / "456_2000_amd5_reff2021 (1).md",
        "source": "IS 456:2000",
        "category": "is_standard",
    },
    {
        "path": BASE_DIR / "sp16" / "is.sp.16.1980 (1)" / "auto" / "is.sp.16.1980 (1).md",
        "source": "SP 16:1980",
        "category": "is_standard",
    },
    {
        "path": BASE_DIR / "krishna_raju_advanced" / "advanced-reinforced-concrete-design-krishna-raju (1)" / "auto" / "advanced-reinforced-concrete-design-krishna-raju (1).md",
        "source": "Krishna Raju - Advanced RCC Design",
        "category": "textbook",
    },
    {
        "path": BASE_DIR / "krishna_raju_design" / "pdfcoffee.com_design-of-reinforced-concrete-structures-by-krishna-raju-pdf-free (1)" / "auto" / "pdfcoffee.com_design-of-reinforced-concrete-structures-by-krishna-raju-pdf-free (1).md",
        "source": "Krishna Raju - Design of RCC",
        "category": "textbook",
    },
]


# ════════════════════════════════════════════════════════════
# STEP 1: APPLY ALL 3 DATA QUALITY FIXES
# ════════════════════════════════════════════════════════════

def apply_fixes(raw_md: str) -> str:
    """Chain all 3 fixes in the correct order."""
    # Fix 1: Ghost rows → pipe tables
    step1 = clean_all_tables_in_markdown(raw_md, convert_to_pipe=True)
    # Fix 2: OCR decimal mangling (operates on pipe tables from Fix 1)
    step2 = fix_decimals_in_markdown(step1)
    # Fix 3: Inject image captions
    step3 = inject_image_captions(step2)
    return step3


# ════════════════════════════════════════════════════════════
# STEP 2: SEMANTIC CHUNKER (adapted for MinerU headers)
# ════════════════════════════════════════════════════════════

MAX_CHUNK_CHARS = 1500
MIN_CHUNK_CHARS = 20


def semantic_chunk(cleaned_md: str, source: str, category: str) -> list[dict]:
    """
    Split markdown into semantic chunks using MinerU's ## headers.
    Assigns structural metadata (type, identifier) to each chunk.

    Returns list of dicts with the 7 Parquet columns.
    """
    chunks = []

    # Split on ## headers (MinerU uses ## for all section boundaries)
    # Keep the header attached to its block
    raw_blocks = re.split(r'(?=^## )', cleaned_md, flags=re.MULTILINE)

    # Also handle # (h1) headers as major section dividers
    expanded_blocks = []
    for block in raw_blocks:
        # If a block contains a # (h1) header mid-block, split there too
        sub_blocks = re.split(r'(?=^# (?!#))', block, flags=re.MULTILINE)
        expanded_blocks.extend(sub_blocks)

    for block in expanded_blocks:
        block = block.strip()
        if len(block) < MIN_CHUNK_CHARS:
            continue

        # Extract the section header from the first line
        header_match = re.match(r'^(#{1,2})\s+(.+)', block)
        section_header = header_match.group(2).strip() if header_match else ""

        # Classify the chunk
        chunk_type, identifier = _classify_chunk(block, section_header, category)

        # If chunk is too large, try sub-splitting on paragraph breaks
        if len(block) > MAX_CHUNK_CHARS:
            sub_chunks = _subsplit_large_block(block, MAX_CHUNK_CHARS)
            for i, sub in enumerate(sub_chunks):
                if len(sub.strip()) < MIN_CHUNK_CHARS:
                    continue
                chunk_id = f"{source}_{identifier}_pt{i+1}" if len(sub_chunks) > 1 else f"{source}_{identifier}"
                chunks.append({
                    "page_content": sub.strip(),
                    "source": source,
                    "category": category,
                    "type": chunk_type,
                    "identifier": identifier,
                    "section_header": section_header,
                    "chunk_id": chunk_id,
                })
        else:
            chunks.append({
                "page_content": block,
                "source": source,
                "category": category,
                "type": chunk_type,
                "identifier": identifier,
                "section_header": section_header,
                "chunk_id": f"{source}_{identifier}",
            })

    return chunks


def _classify_chunk(block: str, header: str, category: str) -> tuple[str, str]:
    """
    Determine the type and identifier for a chunk based on its header
    and content.

    Returns (type, identifier) tuple.
    """
    header_lower = header.lower()

    # ── TABLES (any category) ──
    # Check if the block contains a pipe table or explicitly says "Table"
    if re.search(r'(?i)^##?\s*Table\s', header) or "Table " in header:
        table_match = re.search(r'(?i)Table\s*([A-Z0-9][\w.\-]*)', header)
        identifier = table_match.group(1) if table_match else "unnamed_table"
        return ("table", f"Table_{identifier}")

    # Also tag as table if the block is predominantly a pipe table
    pipe_lines = [l for l in block.split('\n') if l.strip().startswith('|')]
    total_lines = [l for l in block.split('\n') if l.strip()]
    if total_lines and len(pipe_lines) / len(total_lines) > 0.5:
        # Mostly table content — use the section header as identifier
        return ("table", header[:40] if header else "unnamed_table")

    # ── IS STANDARD LOGIC ──
    if category == "is_standard":
        # Match clause numbers: 38.1, 5.2.1.1, B-1.3, etc.
        clause_match = re.search(
            r'(?:Clause\s*)?([A-Z]?\-?\d+(?:\.\d+)*(?:\([a-z]\))?)',
            header, re.IGNORECASE
        )
        if clause_match:
            return ("clause", clause_match.group(1).strip())

        # SP 16 examples
        example_match = re.search(r'(?i)Example\s*([\d.]+)', header)
        if example_match:
            return ("solved_example", f"Ex_{example_match.group(1)}")

        # SP 16 design aids (CHARTS, etc.)
        if re.search(r'(?i)(chart|design\s*aid|interaction)', header_lower):
            return ("design_aid", header[:40])

        return ("clause", "unknown")

    # ── TEXTBOOK LOGIC ──
    elif category == "textbook":
        # Solved examples
        example_match = re.search(r'(?i)(?:DESIGN\s+)?EXAMPLE\s*([\d.]+)?', header)
        if example_match:
            ex_num = example_match.group(1) or "unknown"
            return ("solved_example", f"Ex_{ex_num}")

        # Formulas
        if any(kw in header_lower for kw in ("equation", "formula")):
            return ("formula", header[:40])

        # Section numbers as identifiers
        sec_match = re.search(r'(\d+(?:\.\d+)*)', header)
        if sec_match:
            return ("theory", sec_match.group(1))

        return ("theory", "unknown")

    return ("theory", "unknown")


def _subsplit_large_block(block: str, max_chars: int) -> list[str]:
    """
    Sub-split a block that exceeds max_chars.
    Strategy: split on double-newlines (paragraph breaks), then merge
    adjacent paragraphs until we approach max_chars.
    """
    paragraphs = re.split(r'\n{2,}', block)

    sub_chunks = []
    current = []
    current_len = 0

    for para in paragraphs:
        para_len = len(para)
        if current_len + para_len > max_chars and current:
            sub_chunks.append('\n\n'.join(current))
            current = [para]
            current_len = para_len
        else:
            current.append(para)
            current_len += para_len

    if current:
        sub_chunks.append('\n\n'.join(current))

    return sub_chunks


# ════════════════════════════════════════════════════════════
# STEP 3: RUN THE FULL PIPELINE
# ════════════════════════════════════════════════════════════

def run_pipeline():
    """Main entry point: read → fix → chunk → export Parquet."""
    import pandas as pd

    all_chunks = []

    for file_info in SOURCE_FILES:
        path = file_info["path"]
        source = file_info["source"]
        category = file_info["category"]

        print(f"\n{'='*60}")
        print(f"📄 Processing: {source}")
        print(f"   Path: {path}")

        if not path.exists():
            print(f"   ❌ FILE NOT FOUND — skipping")
            continue

        # Read raw markdown
        raw_md = path.read_text(encoding='utf-8')
        print(f"   Raw size: {len(raw_md):,} chars")

        # Apply all 3 fixes
        print(f"   🔧 Applying data quality fixes...")
        cleaned = apply_fixes(raw_md)
        print(f"   Cleaned size: {len(cleaned):,} chars")

        # Semantic chunking
        print(f"   ✂️  Semantic chunking...")
        chunks = semantic_chunk(cleaned, source, category)
        print(f"   Chunks produced: {len(chunks)}")

        # Chunk size stats
        sizes = [len(c["page_content"]) for c in chunks]
        if sizes:
            avg = sum(sizes) / len(sizes)
            print(f"   Avg chunk size: {avg:.0f} chars (min={min(sizes)}, max={max(sizes)})")

        # Type distribution
        type_counts = {}
        for c in chunks:
            t = c["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        print(f"   Types: {type_counts}")

        all_chunks.extend(chunks)

    # Export to Parquet
    print(f"\n{'='*60}")
    print(f"📦 Total chunks: {len(all_chunks)}")

    df = pd.DataFrame(all_chunks)

    # Add helper columns (matching old schema)
    df["char_length"] = df["page_content"].str.len()
    df["approx_tokens"] = df["char_length"] / 4.0

    output_path = Path(__file__).parent.parent.parent / "data" / "processed" / "semantic_structural_corpus_MINERU.parquet"
    df.to_parquet(output_path, index=False)
    print(f"✅ Saved to: {output_path}")
    print(f"   Columns: {df.columns.tolist()}")
    print(f"   Shape: {df.shape}")

    # Quick validation
    print(f"\n📊 Validation Summary:")
    print(f"   Sources: {df['source'].value_counts().to_dict()}")
    print(f"   Categories: {df['category'].value_counts().to_dict()}")
    print(f"   Types: {df['type'].value_counts().to_dict()}")
    print(f"   Chunk size: mean={df['char_length'].mean():.0f}, "
          f"median={df['char_length'].median():.0f}, "
          f"max={df['char_length'].max()}")


if __name__ == "__main__":
    run_pipeline()
