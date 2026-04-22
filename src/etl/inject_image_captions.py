"""
Problem 3 Fix: Image Caption Injector for MinerU Markdown
==========================================================
MinerU exports all figures, charts, and diagrams as bare image references:
    ![](images/e24050339a...jpg)

This has zero semantic value for embeddings and retrieval. The LLM can't
read images, and the vector search has nothing to match against.

This module injects descriptive alt text into every image reference by
extracting context from:
    1. The nearest markdown header above the image (section context)
    2. Any Fig/Chart/Table/Diagram caption within ±3 lines (specific label)

Result: ![Chart 5 - Interaction Diagram for Rectangular Column | Section: 3.2 COLUMNS SUBJECTED TO AXIAL LOAD](images/hash.jpg)

This gives the embedding model and the LLM meaningful text to work with,
even though the actual image data isn't accessible.
"""

import re


def inject_image_captions(md_text: str) -> str:
    """
    Process a full markdown document and inject descriptive alt text
    into every bare image reference.

    Transforms:
        ![](images/hash.jpg)
    Into:
        ![Fig 5 - Interaction Diagram | Section: 3.2 COLUMNS](images/hash.jpg)
    """
    lines = md_text.split('\n')
    current_header = ''
    result_lines = []

    for i, line in enumerate(lines):
        # Track the current section header
        header_match = re.match(r'^(#{1,4})\s+(.+)', line)
        if header_match:
            current_header = header_match.group(2).strip()

        # Check if this line has an image reference with empty alt text
        img_match = re.search(r'!\[\s*\]\(([^)]+)\)', line)
        if img_match:
            img_path = img_match.group(1)

            # Find a nearby caption (Fig, Chart, Table, Diagram mentions)
            caption = _find_nearby_caption(lines, i)

            # Build the descriptive alt text
            alt_text = _build_alt_text(caption, current_header)

            # Replace the bare image reference with the annotated one
            old_ref = img_match.group(0)
            new_ref = f'![{alt_text}]({img_path})'
            line = line.replace(old_ref, new_ref, 1)

        result_lines.append(line)

    return '\n'.join(result_lines)


def _find_nearby_caption(lines: list, img_line_idx: int) -> str:
    """
    Search for a Fig/Chart/Table/Diagram caption within ±3 lines
    of the image reference.

    Returns the caption text if found, or empty string.
    """
    search_range = range(
        max(0, img_line_idx - 3),
        min(len(lines), img_line_idx + 4)
    )

    for j in search_range:
        if j == img_line_idx:
            continue
        line = lines[j].strip()

        # Look for explicit caption patterns:
        # "Fig. 5", "FIG.5", "Chart 12", "Figure 3.2", "Table A",
        # "CHART 28 COLUMN", "Diagram 2"
        cap_match = re.search(
            r'(?i)((?:fig(?:ure)?|chart|table|diagram)\s*\.?\s*[\dA-Z][\w.\-]*(?:\s*[\-:—]\s*[^\n]{0,100})?)',
            line
        )
        if cap_match:
            return cap_match.group(1).strip()

    return ''


def _build_alt_text(caption: str, header: str) -> str:
    """
    Build a descriptive alt text string from caption and header.

    Priority:
    - If both caption and header exist: "Caption | Section: Header"
    - If only caption: "Caption"
    - If only header: "Figure in Section: Header"
    - If neither: "Figure (no caption available)"
    """
    # Clean up the header (remove leading ##, numbering artifacts)
    header_clean = re.sub(r'^#+\s*', '', header).strip()
    # Limit length to avoid bloating
    if len(header_clean) > 80:
        header_clean = header_clean[:77] + '...'

    # Clean up caption
    caption_clean = caption.strip()
    if len(caption_clean) > 100:
        caption_clean = caption_clean[:97] + '...'

    if caption_clean and header_clean:
        return f'{caption_clean} | Section: {header_clean}'
    elif caption_clean:
        return caption_clean
    elif header_clean:
        return f'Figure in Section: {header_clean}'
    else:
        return 'Figure (no caption available)'


# ──────────────────────────────────────────────────────────
# CLI: Test on all files
# ──────────────────────────────────────────────────────────

if __name__ == '__main__':
    from pathlib import Path

    files = {
        'IS 456': Path(r'parsed_output/output/is456/456_2000_amd5_reff2021 (1)/auto/456_2000_amd5_reff2021 (1).md'),
        'SP 16': Path(r'parsed_output/output/sp16/is.sp.16.1980 (1)/auto/is.sp.16.1980 (1).md'),
        'Adv RCC': Path(r'parsed_output/output/krishna_raju_advanced/advanced-reinforced-concrete-design-krishna-raju (1)/auto/advanced-reinforced-concrete-design-krishna-raju (1).md'),
        'Design RCC': Path(r'parsed_output/output/krishna_raju_design/pdfcoffee.com_design-of-reinforced-concrete-structures-by-krishna-raju-pdf-free (1)/auto/pdfcoffee.com_design-of-reinforced-concrete-structures-by-krishna-raju-pdf-free (1).md'),
    }

    for name, path in files.items():
        content = path.read_text(encoding='utf-8')

        # Count bare images before
        bare_before = len(re.findall(r'!\[\s*\]\(', content))

        # Fix
        fixed = inject_image_captions(content)

        # Count after
        bare_after = len(re.findall(r'!\[\s*\]\(', fixed))

        # Count images with real alt text
        all_imgs = re.findall(r'!\[([^\]]*)\]\(', fixed)
        with_caption = sum(1 for alt in all_imgs if 'Section:' in alt or 'Fig' in alt or 'Chart' in alt or 'Table' in alt)
        with_fallback = sum(1 for alt in all_imgs if 'Figure in Section:' in alt)
        no_info = sum(1 for alt in all_imgs if 'no caption available' in alt)

        print(f'{name}:')
        print(f'  Bare images: {bare_before} -> {bare_after}')
        print(f'  With specific caption: {with_caption - with_fallback}')
        print(f'  With section-only fallback: {with_fallback}')
        print(f'  No info available: {no_info}')

        # Show 3 sample alt texts
        samples = [(alt, path_) for alt, path_ in re.findall(r'!\[([^\]]+)\]\(([^)]+)\)', fixed) if alt.strip()]
        print(f'  Samples:')
        for alt, _ in samples[:3]:
            print(f'    "{alt[:100]}"')
        print()
