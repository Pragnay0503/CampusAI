
import pymupdf
import json
from pathlib import Path

PDF_PATH = Path("data/Curriculum.pdf")
OUTPUT_PATH = Path("data/chunks.json")

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40


def extract_pages(pdf_path):
    pages = []

    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text().strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


def create_chunks(pages):
    chunks = []
    chunk_id = 1

    for page in pages:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))
            chunk_text = " ".join(words[start:end])

            chunks.append({
                "chunk_id": chunk_id,
                "page": page["page"],
                "text": chunk_text
            })

            chunk_id += 1

            if end == len(words):
                break

            start = end - CHUNK_OVERLAP

    return chunks


def main():
    pages = extract_pages(PDF_PATH)
    chunks = create_chunks(pages)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("PDF processing completed!")
    print("Pages extracted:", len(pages))
    print("Total chunks:", len(chunks))
    print("Saved to:", OUTPUT_PATH)

    if chunks:
        print("\nSample chunk:")
        print(chunks[0])


if __name__ == "__main__":
    main()
