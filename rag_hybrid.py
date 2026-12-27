import numpy as np
import hashlib
import json
import requests
import time
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "granite3.3:2b"
OLLAMA_URL = "http://localhost:11434/api/generate"
CHUNKS_PATH = Path("data/chunks.json")
TOP_K = 4
EMBEDDING_MODEL = "all-minilm:22m"
EMBEDDING_URL = "http://localhost:11434/api/embed"

ALPHA = 0.5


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

def get_embeddings(texts):

    response = requests.post(
        EMBEDDING_URL,
        json={
            "model": EMBEDDING_MODEL,
            "input": texts
        },
        timeout=300
    )

    response.raise_for_status()

    return np.array(
        response.json()["embeddings"],
        dtype=np.float32
    )


def load_or_create_embeddings():

    fingerprint = hashlib.sha256(
        CHUNKS_PATH.read_bytes()
        + EMBEDDING_MODEL.encode()
    ).hexdigest()[:12]

    cache_path = Path(
        f"data/embeddings_{fingerprint}.npy"
    )

    if cache_path.exists():

        print("Loading saved embeddings...")

        return np.load(cache_path)

    print("Generating document embeddings...")

    all_embeddings = []
    batch_size = 16

    for start in range(
        0, len(documents), batch_size
    ):

        batch = documents[start:start + batch_size]

        embeddings = get_embeddings(batch)

        all_embeddings.append(embeddings)

        print(
            f"Processed "
            f"{min(start + batch_size, len(documents))}"
            f"/{len(documents)} chunks"
        )

    embeddings = np.vstack(all_embeddings)

    np.save(cache_path, embeddings)

    print("Embeddings saved successfully!")

    return embeddings


semantic_vectors = load_or_create_embeddings()


# 3. Retrieve relevant chunks

def retrieve_chunks(question, top_k=TOP_K):

    # 1. Keyword-based retrieval

    question_vector = vectorizer.transform(
        [question]
    )

    lexical_scores = cosine_similarity(
        question_vector,
        document_vectors
    ).flatten()


    # 2. Semantic retrieval

    question_embedding = get_embeddings(
        [question]
    )

    semantic_scores = cosine_similarity(
        question_embedding,
        semantic_vectors
    ).flatten()

    semantic_scores = np.clip(
        semantic_scores, 0, 1
    )


    # 3. Combine both scores

    hybrid_scores = (
        ALPHA * lexical_scores
        + (1 - ALPHA) * semantic_scores
    )


    # 4. Select the highest-scoring chunks

    top_indices = hybrid_scores.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:

        if hybrid_scores[index] > 0:

            results.append({
                "chunk_id": chunks[index]["chunk_id"],
                "page": chunks[index]["page"],
                "text": chunks[index]["text"],
                "score": float(hybrid_scores[index]),
                "lexical_score": float(
                    lexical_scores[index]
                ),
                "semantic_score": float(
                    semantic_scores[index]
                )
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
