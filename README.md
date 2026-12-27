
# CampusAI

A local AI-powered academic assistant for university students.

## About the Project

As a B.Tech student, I often need to search through lengthy syllabus documents to find information about subjects, credits, electives and course requirements.

I built CampusAI to make this process easier. Students can ask questions in natural language and receive answers along with the relevant source pages.

The application runs locally without requiring a paid AI API or cloud-based language model.

## Why CampusAI?

CampusAI was developed as part of the AI and Data Science internship assignment for Reducate.ai and Planto.ai.

It aligns with Coding Pro's AI-enabled campus concept and Planto's focus on on-device AI.

A university could use this approach to make its academic documents easier to access while keeping document processing on local devices.

## Features

- Natural language questions over a university curriculum
- Local AI inference using Ollama
- Source page numbers and retrieved passages
- Credit calculations using structured document data
- Professional and open elective lookup
- Interactive Streamlit interface
- Response time tracking
- Automated evaluation scripts

## Technology Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Granite 3.3 2B | Final language model |
| Ollama | Local model inference |
| Streamlit | User interface |
| PyMuPDF | PDF text and table extraction |
| Scikit-learn | TF-IDF retrieval and cosine similarity |
| Pandas and NumPy | Data processing |
| Psutil | Process memory monitoring |
| OpenPyXL | Evaluation workbook |

## How It Works

1. The university curriculum is extracted from a PDF.
2. The extracted content is divided into searchable chunks.
3. When a question is asked, the system first checks whether it can answer using structured academic records.
4. Otherwise, relevant passages are retrieved using TF-IDF and cosine similarity.
5. The local language model generates an answer using those passages.
6. The application displays the answer, retrieved sources and response time.

## Installation and Setup

### Requirements

- Python
- Git
- Ollama
- Sufficient available RAM to run the local model

Ollama can be downloaded from:
https://ollama.com/download

### 1. Clone the repository

Clone this repository using GitHub's Code button.

Open a terminal inside the CampusAI folder.

### 2. Create a virtual environment

    python -m venv venv

Windows PowerShell:

    .\venv\Scripts\Activate.ps1

Linux/macOS:

    source venv/bin/activate

### 3. Install dependencies

    pip install -r requirements.txt

### 4. Download the model

    ollama pull granite3.3:2b

Make sure Ollama is running before starting the application.

### 5. Prepare the curriculum

Download the official JNTUH R22 B.Tech AI and Data Science curriculum:

https://jntuh.ac.in/uploads/academics/R22B.Tech.AIDSCourseStructureSyllabus1.pdf

Create a folder named data and save the document as:

    data/Curriculum.pdf

Generate the processed document data:

    python pdf_processor_v4.py

The final preprocessing method produced 873 chunks from the 145-page curriculum.

### 6. Run CampusAI

    streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

Open the local address displayed in the terminal.

Alternatively, use the terminal-based assistant:

    python rag_v5.py

Setup time depends on internet speed, dependency installation and model download time. After the dependencies and model are available, the application can be started directly.

## Example Questions

- How many credits does Matrices and Calculus carry?
- Which subjects are offered under Professional Elective-I?
- What is the total number of credits across all eight semesters?
- What is the hostel fee for AI and Data Science students?

The last question tests whether the assistant can recognize information that is unavailable in the curriculum.

## Development Experiments

I experimented with different models, retrieval methods and document processing techniques.

| Version | Approach | Development Accuracy |
|---|---|---:|
| V1 | Qwen 1.5B with TF-IDF | 36% |
| V2 | Granite 2B with TF-IDF | 52% |
| V3 | Keyword and semantic retrieval | 52% |
| V4 | Table and section-aware preprocessing | Not separately evaluated |
| V5 | Structured lookup and RAG | 60% |
| V6 | Diverse retrieval and stricter prompting | 52% |

V5 was selected as the final version because it offered the best measured balance between accuracy and response time.

## Evaluation Results

I prepared two sets of 25 questions.

Each set contains 10 easy questions, 10 hard questions and 5 questions whose answers are unavailable in the document.

The first set was used during development. The second set was used to test the final version without further optimization.

| Metric | Baseline | Final V5 |
|---|---:|---:|
| Development accuracy | 36% | 60% |
| Independent accuracy | - | 60% |
| Average development response time | 10.82 seconds | 9.46 seconds |
| Estimated development hallucination rate | 44% | 20% |
| Correct out-of-scope refusals | 60% | 80% |

The independent test achieved 60% accuracy and correctly refused all five out-of-scope questions.

Accuracy and hallucination scores were manually assessed against the reference answers. The complete questions, responses and scoring notes are available in the evaluation folder.

## Running the Evaluation

Generate the final development results:

    python evaluate_v5.py

Generate the independent evaluation results:

    python evaluate_heldout.py

These scripts record the generated answers and performance measurements. Correctness and hallucination scores require manual review.

## Memory Usage

On my laptop, Ollama reported:

- Model: Granite 3.3 2B
- Loaded model footprint: 2.0 GB
- Processor: 100% CPU
- Context window: 4096 tokens
- Inference engine: llama.cpp

The evaluation also recorded approximately 199 MB of sampled process memory. This is a separate measurement and does not represent the complete system's peak memory consumption.

## Privacy

The application processes the curriculum locally and sends prompts to the local Ollama server.

No paid AI API or cloud inference service is required.

The application has not undergone a production security audit. Local processing reduces the need to transmit documents to external AI services, but does not by itself guarantee complete security.

## Current Limitations

CampusAI is a working prototype, not a production-ready academic assistant.

It sometimes:

- Retrieves the correct page but misses the relevant section.
- Confuses theory courses with laboratory courses.
- Produces incomplete answers to complex questions.
- Fails to identify contradictions in the source document.
- Adds unsupported information.

Students should verify important academic decisions using the original university documents.

## Future Improvements

- Improve course and unit identification during retrieval.
- Detect contradictory information across document sections.
- Improve citation accuracy and answer verification.
- Support additional university documents.
- Evaluate the application with more unseen questions.

## Project Structure

- app.py: Streamlit application
- rag_v5.py: Final question-answering engine
- rag.py and other rag files: Development experiments
- pdf_processor.py and pdf_processor_v4.py: Document processing
- evaluate files: Automated evaluation scripts
- evaluation/: Test questions, results and evaluation workbook
- requirements.txt: Python dependencies


## Author

Thada Sai Pragnay Reddy

B.Tech Computer Science and Engineering

Hyderabad, India
