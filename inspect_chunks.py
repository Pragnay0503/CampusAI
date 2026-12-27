import json

with open(
    "data/chunks_v4.json",
    encoding="utf-8"
) as file:
    chunks = json.load(file)

for chunk in chunks:

    if chunk["page"] in [3, 4]:

        print("\nChunk:", chunk["chunk_id"])
        print("Page:", chunk["page"])
        print(chunk["text"])
        print("-" * 60)