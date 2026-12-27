
import re
import time
import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import rag_v5 as base

MODEL_NAME = base.MODEL_NAME
OLLAMA_URL = base.OLLAMA_URL

chunks = base.chunks
vectorizer = base.vectorizer
document_vectors = base.document_vectors

TOP_K = 8
CANDIDATE_POOL = 50
MMR_WEIGHT = 0.75


# Extract course titles from section headings
def extract_course_title(text):

    first_line = text.splitlines()[0]

    match = re.match(
        r"^[A-Z]{2}\d{3}[A-Z]{2}\s*:\s*(.+)",
        first_line,
        re.IGNORECASE
    )

    if not match:
        return ""

    title = match.group(1)

    title = re.sub(
        r"\s*\((?:Professional|Open)\s+Elective.*",
        "",
        title,
        flags=re.IGNORECASE
    )

    return base.normalize(title)


course_titles = [
    extract_course_title(chunk["text"])
    for chunk in chunks
]


# Improved retrieval
def retrieve_chunks(question, top_k=TOP_K):

    q = base.normalize(question)

    question_vector = vectorizer.transform(
        [question]
    )

    scores = cosine_similarity(
        question_vector,
        document_vectors
    ).flatten()

    if scores.max() <= 0:
        return []

    relevance = scores / scores.max()

    # Identify explicitly mentioned course titles
    matching_titles = {
        title for title in course_titles
        if title and f" {title} " in f" {q} "
    }

    # Boost chunks from explicitly mentioned courses
    for index, title in enumerate(course_titles):

        if title and title in matching_titles:
            relevance[index] += 0.25

    candidates = [
        int(index)
        for index in relevance.argsort()[::-1]
        if scores[index] > 0
    ][:CANDIDATE_POOL]

    selected = []

    # Include curriculum catalogue evidence
    # for questions about course metadata
    metadata_query = bool(re.search(
        r"\b(code|credits?|semester|elective|group)\b",
        q
    ))

    if metadata_query and matching_titles:

        catalogue_matches = []

        for index, chunk in enumerate(chunks):

            first_line = base.normalize(
                chunk["text"].splitlines()[0]
            )

            is_catalogue = bool(re.fullmatch(
                r"(?:(?:professional|open) elective "
                r"[ivx]+|[ivx]+ year [ivx]+ semester)",
                first_line
            ))

            if not is_catalogue:
                continue

            content = base.normalize(chunk["text"])

            if any(
                f" {title} " in f" {content} "
                for title in matching_titles
            ):
                catalogue_matches.append(index)

        if catalogue_matches:

            best = max(
                catalogue_matches,
                key=lambda i: relevance[i]
            )

            selected.append(best)

            if best in candidates:
                candidates.remove(best)

    # Diverse retrieval using MMR
    while candidates and len(selected) < top_k:

        if not selected:

            best = candidates[0]

        else:

            similarities = cosine_similarity(
                document_vectors[candidates],
                document_vectors[selected]
            )

            redundancy = similarities.max(axis=1)

            mmr_scores = (
                MMR_WEIGHT * relevance[candidates]
                - (1 - MMR_WEIGHT) * redundancy
            )

            best = candidates[
                int(np.argmax(mmr_scores))
            ]

        selected.append(best)
        candidates.remove(best)

    results = []

    for index in selected:

        results.append({
            **chunks[index],
            "score": float(scores[index])
        })

    return results


# Strict evidence-based generation
def generate_answer(question, retrieved_chunks):

    context = "\n\n".join(
        f"[Page {chunk['page']} | "
        f"Chunk {chunk['chunk_id']}]\n"
        f"{chunk['text']}"
        for chunk in retrieved_chunks
    )

    prompt = f"""
You are CampusAI, a university curriculum assistant.

Answer using ONLY the supplied document evidence.

STRICT RULES:

1. Answer exactly what the question asks.
2. Do not add unrelated facts, examples or topics.
3. Do not use outside knowledge to fill missing facts.
4. Preserve the distinction between a theory course
   and its laboratory course.
5. Respect course, unit and elective group boundaries.
6. Do not combine items from neighboring sections
   unless the question explicitly asks for both.
7. For list questions, include all supported items
   belonging to the requested category, and no others.
8. For comparison questions, examine evidence
   from all relevant sections.
9. If sources contradict each other, report both
   statements with their respective page numbers.
   Do not silently select one.
10. If the requested information is unavailable,
    say "I could not find the answer in the
    provided context."
    Do not speculate or provide unrelated information.
11. Cite supporting pages using [Page N], where N
    comes from the supplied source labels.
12. Be concise. Do not reproduce entire source
    passages unless necessary.

DOCUMENT EVIDENCE:
{context}

QUESTION:
{question}

FINAL ANSWER:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": 6144,
                "num_predict": 300
            }
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["response"].strip()


# Complete V6 question-answering pipeline
def ask_question(question):

    start_time = time.perf_counter()

    # Reuse working V5 structured lookup
    structured = base.structured_credit_lookup(
        question
    )

    if structured is None:

        structured = base.elective_group_lookup(
            question
        )

    if structured:

        question_vector = vectorizer.transform(
            [question]
        )

        sources = []

        for chunk in structured["sources"]:

            vector = vectorizer.transform(
                [chunk["text"]]
            )

            score = cosine_similarity(
                question_vector, vector
            )[0][0]

            sources.append({
                **chunk,
                "score": float(score)
            })

        return {
            "question": question,
            "answer": structured["answer"],
            "sources": sources,
            "response_time": round(
                time.perf_counter() - start_time, 3
            ),
            "method": "Structured lookup"
        }

    # Use improved RAG for other questions
    retrieved_chunks = retrieve_chunks(question)

    if not retrieved_chunks:

        answer = (
            "I could not find the answer "
            "in the provided context."
        )

    else:

        answer = generate_answer(
            question,
            retrieved_chunks
        )

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks,
        "response_time": round(
            time.perf_counter() - start_time, 3
        ),
        "method": "Diverse RAG"
    }


# Terminal chatbot
if __name__ == "__main__":

    print("CampusAI Assistant V6")
    print("Model:", MODEL_NAME)
    print("Dataset:", base.CHUNKS_PATH)
    print("Total chunks:", len(chunks))
    print("Retrieval: Diverse TF-IDF")
    print("Type 'exit' to quit.")

    while True:

        question = input(
            "\nAsk a question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:

            result = ask_question(question)

            print("\nAnswer:")
            print(result["answer"])

            print(
                "\nAnswer method:",
                result["method"]
            )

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

            print("Ollama error:", error)
