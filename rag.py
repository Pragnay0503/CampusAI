import re
import json
import requests
import time
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "qwen2.5:1.5b"
OLLAMA_URL = "http://localhost:11434/api/generate"
CHUNKS_PATH = Path("data/chunks.json")
TOP_K = 4


# 1. Load document chunks
with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

documents = [chunk["text"] for chunk in chunks]


# 2. Convert chunks into numerical vectors
vectorizer = TfidfVectorizer(
    stop_words=None,
    token_pattern=r"(?u)\b\w+\b",
    ngram_range=(1, 2),
    sublinear_tf=True
)

document_vectors = vectorizer.fit_transform(documents)


# 3. Retrieve relevant chunks
def retrieve_chunks(question, top_k=TOP_K):

    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector, document_vectors
    ).flatten()

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:
        if scores[index] > 0:
            results.append({
                "chunk_id": chunks[index]["chunk_id"],
                "page": chunks[index]["page"],
                "text": chunks[index]["text"],
                "score": float(scores[index])
            })

    return results


# 4. Generate an answer using Ollama
def generate_answer(question, retrieved_chunks):

    context = "\n\n".join(
        f"[Page {chunk['page']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    )

    prompt = f"""
You are a university curriculum assistant.

Answer the question using only the provided context.

Rules:
1. Do not invent information.
2. Mention the source page number for each answer.
3. If the context does not contain sufficient information,
   say "I could not find the answer in the provided context."
4. Keep the answer clear and concise.

Context:
{context}

Question:
{question}

Answer:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 300
            }
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["response"].strip()

def normalize(text):
    return " ".join(
        re.findall(r"[a-z0-9]+", text.lower())
    )


def structured_credit_lookup(question):

    q = normalize(question)

    if not re.search(r"\bcredits?\b", q):
        return None

    semester_totals = {}
    course_records = []

    # Read structured credit tables
    for chunk in chunks:

        semester_match = re.match(
            r"^(I|II|III|IV)\s+YEAR\s+"
            r"(I|II)\s+SEMESTER\b",
            chunk["text"],
            re.IGNORECASE
        )

        if not semester_match:
            continue

        semester = semester_match.group(0).upper()

        for line in chunk["text"].splitlines():

            match = re.match(
                r"^(.*?)\s*\|\s*Lecture hours:.*?"
                r"\|\s*Credits:\s*(\d+(?:\.\d+)?)",
                line
            )

            if not match:
                continue

            title = match.group(1).strip()
            credits = float(match.group(2))

            if normalize(title) == "total":

                semester_totals.setdefault(
                    semester, []
                ).append((credits, chunk))

            else:

                course_records.append({
                    "title": title,
                    "credits": credits,
                    "source": chunk
                })

    # Calculate total degree credits
    if "total" in q and any(
        phrase in q for phrase in [
            "all eight semesters",
            "all 8 semesters",
            "entire degree",
            "all semesters",
            "entire program",
            "entire programme"
        ]
    ):

        if len(semester_totals) != 8:
            return None

        values = {}
        sources = []

        for semester, records in semester_totals.items():

            unique_values = {
                value for value, _ in records
            }

            if len(unique_values) != 1:
                return None

            values[semester] = records[0][0]
            sources.append(records[0][1])

        total = sum(values.values())

        breakdown = "\n".join(
            f"- {semester}: {value:g} credits"
            for semester, value in values.items()
        )

        return {
            "answer": (
                f"The total degree credits are "
                f"{total:g}.\n\n{breakdown}"
            ),
            "sources": sources
        }

    # Find individual course credits
    matches = []

    for record in course_records:

        title = normalize(record["title"])

        title = re.sub(
            r"^\d+\s+", "", title
        )

        course_codes = re.findall(
            r"\b[a-z]{2}\d{3}[a-z]{2}\b",
            title
        )

        course_name = re.sub(
            r"\b[a-z]{2}\d{3}[a-z]{2}\b",
            "",
            title
        ).strip()

        name_match = (
            bool(course_name)
            and f" {course_name} " in f" {q} "
        )

        code_match = any(
            code in q.split()
            for code in course_codes
        )

        if name_match or code_match:
            matches.append(record)

    if matches:

        unique_credits = {
            record["credits"] for record in matches
        }

        if len(unique_credits) == 1:

            record = matches[0]

            return {
                "answer": (
                    f"{record['title']} carries "
                    f"{record['credits']:g} credits. "
                    f"[Page {record['source']['page']}]"
                ),
                "sources": [record["source"]]
            }

    return None



# 5. Complete RAG pipeline
def ask_question(question):

    start_time = time.perf_counter()

    retrieved_chunks = retrieve_chunks(question)

    if not retrieved_chunks:
        answer = "I could not find the answer in the provided context."
    else:
        answer = generate_answer(
            question, retrieved_chunks
        )

    response_time = time.perf_counter() - start_time

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks,
        "response_time": round(response_time, 2)
    }


# 6. Terminal chatbot
if __name__ == "__main__":

    print("CampusAI Assistant")
    print("Model:", MODEL_NAME)
    print("Total chunks:", len(chunks))
    print("Type 'exit' to quit.")

    while True:

        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            result = ask_question(question)

            print("\nAnswer:")
            print("Answer method:", result["method"])
            print(result["answer"])

            print("\nRetrieved Sources:")

            for source in result["sources"]:
                print(
                    f"Page {source['page']} | "
                    f"Chunk {source['chunk_id']} | "
                    f"Similarity: {source['score']:.4f}"
                )

            print(
                "\nResponse time:",
                result["response_time"],
                "seconds"
            )

        except requests.exceptions.RequestException as error:
            print("Ollama connection or generation error:", error)
            