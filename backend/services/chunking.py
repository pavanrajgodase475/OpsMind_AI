import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


HEADING_PATTERN = re.compile(
    r"(?m)^\s*(\d+\.\s+[^\n]+)\s*$"
)

CHUNK_SIZE = 700
CHUNK_OVERLAP = 80


def split_document(pages: list[dict]) -> list[dict]:
    """Split document pages using section-aware chunking."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks = []

    for page in pages:
        page_content = page["content"].strip()
        page_number = page.get("page_number")

        if not page_content:
            continue

        headings = list(
            HEADING_PATTERN.finditer(page_content)
        )

        sections = []

        if headings:
            # Preserve introductory text with the first section.
            preamble = page_content[:headings[0].start()].strip()

            for index, heading in enumerate(headings):
                start = heading.start()

                end = (
                    headings[index + 1].start()
                    if index + 1 < len(headings)
                    else len(page_content)
                )

                section_text = page_content[start:end].strip()

                if index == 0 and preamble:
                    section_text = (
                        preamble + "\n\n" + section_text
                    )

                sections.append(section_text)

        else:
            # Fallback for documents without numbered headings.
            sections = [page_content]

        for section in sections:
            section_chunks = splitter.split_text(section)

            for chunk_text in section_chunks:
                cleaned_text = chunk_text.strip()

                if not cleaned_text:
                    continue

                chunks.append({
                    "chunk_index": len(chunks),
                    "page_number": page_number,
                    "content": cleaned_text,
                })

    return chunks
