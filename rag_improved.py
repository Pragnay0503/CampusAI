
import json
import requests
import time
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "granite3.3:2b"
OLLAMA_URL = "http://localhost:11434/api/generate"
CHUNKS_PATH = Path("data/chunks_v4.json")
TOP_K = 4


# 1. Load document chunks
with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

documents = [chunk["text"] for chunk in chunks]


# 2. Convert chunks into numerical vectors
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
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
