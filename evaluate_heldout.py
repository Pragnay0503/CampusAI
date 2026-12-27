
import csv
import time
import os
import psutil
import threading
from pathlib import Path
from rag_v5 import ask_question

INPUT_FILE = Path("evaluation/heldout_questions.csv")
OUTPUT_FILE = Path("evaluation/heldout_results.csv")


# Measure application and Ollama process memory
def get_memory_mb():

    total_memory = 0

    for process in psutil.process_iter(
        ["pid", "name", "memory_info"]
    ):
        try:
            name = (process.info["name"] or "").lower()
            pid = process.info["pid"]
            memory = process.info["memory_info"]

            if memory and (
                pid == os.getpid() or "ollama" in name
            ):
                total_memory += memory.rss

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):
            continue

    return total_memory / (1024 ** 2)


# Sample memory while answering a question
def measure_question(question):

    memory_samples = []
    stop_event = threading.Event()

    def monitor_memory():

        while not stop_event.is_set():

            memory_samples.append(get_memory_mb())
            stop_event.wait(0.2)

    monitor = threading.Thread(
        target=monitor_memory,
        daemon=True
    )

    monitor.start()

    start_time = time.perf_counter()

    try:
        result = ask_question(question)
    finally:
        elapsed = time.perf_counter() - start_time
        stop_event.set()
        monitor.join()

    memory_samples.append(get_memory_mb())

    return result, elapsed, max(memory_samples)


# Load questions
with open(INPUT_FILE, "r", encoding="utf-8-sig") as file:

    questions = list(csv.DictReader(file))


# Warm up the local model
print("Warming up the AI model...")

ask_question(
    "What is the course code of Matrices and Calculus?"
)


# Evaluation output columns
fields = [
    "id",
    "category",
    "question",
    "expected_answer",
    "expected_page",
    "generated_answer",
    "retrieved_pages",
    "response_time_seconds",
    "peak_memory_mb",
    "correct",
    "hallucination",
    "citation_correct",
    "remarks"
]


# Run evaluation
with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fields
    )

    writer.writeheader()

    for index, row in enumerate(questions, start=1):

        print(f"\nTesting {index}/{len(questions)}")
        print(row["question"])

        result, elapsed, memory = measure_question(
            row["question"]
        )

        pages = sorted({
            source["page"]
            for source in result["sources"]
        })

        writer.writerow({
            "id": row["id"],
            "category": row["category"],
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "expected_page": row["expected_page"],
            "generated_answer": result["answer"],
            "retrieved_pages": ", ".join(
                map(str, pages)
            ),
            "response_time_seconds": round(elapsed, 3),
            "peak_memory_mb": round(memory, 2),
            "correct": "",
            "hallucination": "",
            "citation_correct": "",
            "remarks": ""
        })

        file.flush()

        print("Answer:", result["answer"])
        print("Time:", round(elapsed, 3), "seconds")
        print("Memory:", round(memory, 2), "MB")


print("\nEvaluation completed!")
print("Results saved to:", OUTPUT_FILE)
