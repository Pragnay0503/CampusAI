
import pymupdf
import json
import re
from pathlib import Path

PDF_PATH = Path("data/Curriculum.pdf")
OUTPUT_PATH = Path("data/chunks_v4.json")

CHUNK_SIZE = 200
OVERLAP = 40

chunks = []

semester_pattern = re.compile(
    r"^[IVX]+\s+YEAR\s+[IVX]+\s+SEMESTER$",
    re.IGNORECASE
)

course_pattern = re.compile(
    r"^(?:[A-Z]{2}\d{3}[A-Z]{2}|\*?MC\d{3})\s*:",
    re.IGNORECASE
)

elective_pattern = re.compile(
    r"^(Professional|Open)\s+Elective\s*"
    r"[-–—]?\s*[IVX]+\s*:?$",
    re.IGNORECASE
)

section_pattern = re.compile(
    r"^(UNIT\s*[-–—]?\s*[IVX]+\b|"
    r"TEXT\s*BOOKS?\s*:|"
    r"REFERENCE\s*BOOKS?\s*:|"
    r"PRE[- ]?REQUISITES?\s*:|"
    r"COURSE OBJECTIVES?\s*:|"
    r"COURSE OUTCOMES?\s*:)",
    re.IGNORECASE
)


# Store a chunk with its source page
def add_chunk(text, page):

    if not text.strip():
        return

    chunks.append({
        "chunk_id": len(chunks) + 1,
        "page": page,
        "text": text.strip()
    })


# Split long sections while retaining their headings
def split_section(text, page, heading):

    words = text.split()

    if not words:
        return

    if len(words) <= CHUNK_SIZE:
        add_chunk(
            f"{heading}\n{text}",
            page
        )
        return

    start = 0

    while start < len(words):

        end = min(
            start + CHUNK_SIZE,
            len(words)
        )

        content = " ".join(words[start:end])

        add_chunk(
            f"{heading}\n{content}",
            page
        )

        if end == len(words):
            break

        start = end - OVERLAP


# Extract structured credit tables
def extract_tables(page, page_number):

    extracted = set()

    tables = page.find_tables()

    for table in tables.tables:

        rows = table.extract()

        if not rows:
            continue

        header = " ".join(
            str(cell or "")
            for row in rows[:2]
            for cell in row
        ).lower()

        if "credits" not in header:
            continue

        # Identify the semester heading above the table
        area = pymupdf.Rect(
            0, 0,
            page.rect.width,
            table.bbox[1]
        )

        preceding_text = page.get_text(
            clip=area
        )

        semester = ""

        for line in preceding_text.splitlines():

            line = line.strip()

            if semester_pattern.match(line):
                semester = line.upper()

        records = []

        for row in rows:

            cells = [
                " ".join(str(cell or "").split())
                for cell in row
            ]

            if len(cells) < 5:
                continue

            values = cells[-4:]

            if not all(
                re.fullmatch(r"\d+(?:\.\d+)?", v)
                for v in values
            ):
                continue

            title = " ".join(
                cell for cell in cells[:-4]
                if cell
            )

            lecture, tutorial, practical, credits = values

            records.append(
                f"{title} | "
                f"Lecture hours: {lecture} | "
                f"Tutorial hours: {tutorial} | "
                f"Practical hours: {practical} | "
                f"Credits: {credits}"
            )

        if records:

            heading = semester or "Course credit table"

            add_chunk(
                heading + "\n" + "\n".join(records),
                page_number
            )

            if semester:
                extracted.add(semester)

            print(
                f"Structured table: Page {page_number}"
                f" - {heading}"
            )

    return extracted


# Process sections and preserve course metadata
def process_page(page, page_number, current_course):

    text = page.get_text()

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    extracted_semesters = set()

    if page_number <= 4:

        extracted_semesters = extract_tables(
            page, page_number
        )

    current_section = ""
    buffer = []

    def flush():

        if not buffer:
            return

        if current_section.upper() in extracted_semesters:
            buffer.clear()
            return

        heading = "\n".join(
            value for value in [
                current_course,
                current_section
            ] if value
        )

        split_section(
            "\n".join(buffer),
            page_number,
            heading
        )

        buffer.clear()

    for line in lines:

        # Remove repeated headers and footers
        if re.fullmatch(
            r"Page\s+\d+\s+of\s+\d+",
            line,
            re.IGNORECASE
        ):
            continue

        if line.startswith("R22 B.Tech. AI & DS Syllabus"):
            continue

        if line == "JNTU Hyderabad":
            continue

        # Detect a new course
        if course_pattern.match(line):

            flush()

            current_course = line
            current_section = ""
            continue

        # Detect elective, semester and unit headings
        if (
            semester_pattern.match(line)
            or elective_pattern.match(line)
            or section_pattern.match(line)
        ):

            flush()
            current_section = line

        else:

            buffer.append(line)

    flush()

    return current_course


def main():

    current_course = ""

    with pymupdf.open(PDF_PATH) as doc:

        for page_number, page in enumerate(
            doc, start=1
        ):

            current_course = process_page(
                page,
                page_number,
                current_course
            )

        total_pages = len(doc)

    with open(
        OUTPUT_PATH, "w", encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nV4 processing completed!")
    print("PDF pages:", total_pages)
    print("Total chunks:", len(chunks))
    print("Pages represented:",
          len({c["page"] for c in chunks}))
    print("Saved to:", OUTPUT_PATH)

    print("\nSample chunk:")
    print(chunks[0])


if __name__ == "__main__":
    main()
