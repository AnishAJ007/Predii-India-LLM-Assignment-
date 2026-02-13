# Vehicle Specification Extraction System

**Assignment by Anish**
**Date: February 2026**

## Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline to extract structured vehicle specifications from automotive service manuals. The system uses:
- **PDF/Text parsing** to extract manual content
- **Semantic chunking** to split documents into meaningful sections
- **Vector embeddings** to enable semantic search
- **LLM-based extraction** to convert natural language to structured JSON

## Table of Contents

- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Design Decisions](#design-decisions)
- [Design Decisions](#design-decisions)
- [Ideas for Improvement](#ideas-for-improvement)
- [Tools & Technologies](#tools--technologies)
- [Tools & Technologies](#tools--technologies)
- [Output Format](#output-format)
- [Project Structure](#project-structure)

---

## Quick Start

Get up and running with the Vehicle Specification Extraction system in under 5 minutes.

### Prerequisites

- Python 3.10, 3.11, or 3.12 (ChromaDB compatibility issue with 3.13+)
- Internet connection
- OpenRouter API key (free tier available at openrouter.ai)

### Setup

1.  **Navigate to the project**
    ```bash
    cd submission/
    ```

2.  **Create and activate virtual environment**
    ```bash
    python -m venv .venv
    # Windows:
    .venv\Scripts\activate
    # Mac/Linux:
    source .venv/bin/activate
    ```

3.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure API key**
    Create a `.env` file in the project root:
    ```bash
    OPENROUTER_API_KEY=your_key_here
    ```

### Run Demo

Run the demo script:
```bash
python run_demo.py --input "data/sample-service-manual.txt" --query "Torque for brake caliper bolts"
```

**Expected Output:**
```json
{
  "query": "Torque for brake caliper bolts",
  "extracted_specs": [
    {
      "component": "Brake Caliper Bolt",
      "spec_type": "Torque",
      "value": "33",
      "unit": "Nm"
    }
  ]
}
```

---

## Architecture

The pipeline consists of five main stages:

1.  **Text Extraction**: Load service manual from PDF or text file
2.  **Chunking**: Split text into overlapping chunks for better context preservation (1000 chars)
3.  **Embedding & Indexing**: Generate vector embeddings and store in ChromaDB
4.  **Retrieval**: Find most relevant chunks for a given query using semantic search (Top-K=15)
5.  **LLM Extraction**: Use LLM to extract structured specifications from retrieved context

---

## Features

-   **PDF & Text Support**: Handles both PDF and plain text service manuals using PyMuPDF
-   **Semantic Search**: Uses sentence-transformers for local, free embeddings
-   **Persistent Storage**: ChromaDB saves vector index to disk for reuse
-   **Free LLM**: Uses OpenRouter free models (e.g., openai/gpt-oss-120b:free)
-   **Structured Output**: Returns JSON with component, spec_type, value, and unit
-   **GUI Application**: Tkinter-based graphical interface for easy use
-   **CLI Interface**: Command-line tool for batch processing

---

## Usage

### Option 1: Command Line Interface

Run the demo script with a query:

```bash
python run_demo.py \
  --input "data/sample-service-manual.txt" \
  --query "Torque for brake caliper bolts"
```

### Option 2: GUI Application

For a graphical interface:

```bash
python gui_app.py
```

The GUI provides:
-   File browser for selecting service manuals
-   Query input with example queries
-   Real-time results display
-   JSON output export

### Option 3: Python API

Use the pipeline programmatically:

```python
from src.extractor import extract_for_query

# First query - builds vector index
result = extract_for_query(
    "data/sample-service-manual.txt",
    "Torque specifications for wheel nuts"
)

print(result['extracted_specs'])
```

---

## Design Decisions

### 1. PDF Parsing: PyMuPDF (fitz)
-   **Choice**: PyMuPDF
-   **Rationale**: Fast, reliable, and handles complex PDF layouts better than alternatives.

### 2. Embeddings: Sentence-Transformers
-   **Choice**: `all-MiniLM-L6-v2` model
-   **Rationale**: Runs locally (no API costs), fast inference on CPU, compact embeddings.

### 3. Vector Store: ChromaDB
-   **Choice**: ChromaDB with persistence
-   **Rationale**: Simple API, built-in persistence, seamless integration with sentence-transformers.

### 4. LLM: OpenRouter Free Models
-   **Choice**: `openai/gpt-oss-120b:free`
-   **Rationale**: High performance, good instruction following, free tier availability.

### 5. Chunking Strategy
-   **Choice**: Fixed-size chunks with overlap
-   **Parameters**: Chunk size: 1000 tokens, Overlap: 200 tokens.
-   **Rationale**: Larger chunks help capture context in scattered tables.

---

## Ideas for Improvement

To further improve extraction accuracy and robustness, the following strategies could be implemented:

1.  **Fine-tuning a Domain-Specific Model**:
    -   Instead of using a general-purpose LLM, fine-tune a smaller model (like Llama-3-8B or Mistral-7B) on a dataset of automotive service manuals and extracted specifications.
    -   This would improve the model's understanding of technical jargon, table structures, and specific formatting used in service manuals.

2.  **Advanced Retrieval Strategies**:
    -   **Hybrid Search**: Combine semantic search (vector embeddings) with keyword search (BM25) to better handle specific part numbers or exact torque values that might not have strong semantic meaning.
    -   **Re-ranking**: Implement a cross-encoder re-ranker to score the top retrieved chunks more accurately before passing them to the LLM.

3.  **Context-Aware Chunking**:
    -   Implement "semantic chunking" that respects document structure (headers, paragraphs, tables) rather than fixed-size windows.
    -   This prevents splitting tables or specifications across chunk boundaries, ensuring the LLM receives complete information.

4.  **Vision-Language Models (VLMs)**:
    -   Integrate VLMs (like GPT-4o or Gemini Pro Vision) to process pages as images. This is particularly useful for extracting data from complex tables and diagrams that text parsing often misses.

---

## Tools & Technologies

-   **PyMuPDF (fitz)**: Text extraction
-   **sentence-transformers**: Local embeddings
-   **ChromaDB**: Vector storage
-   **OpenRouter**: LLM API
-   **Tkinter**: GUI framework

---

## Output Format

All queries return structured JSON:

```json
[
  {
    "component": "Brake Caliper Bolt",
    "spec_type": "Torque",
    "value": "35",
    "unit": "Nm"
  }
]
```

---

## Project Structure

```
submission/
├── README.md                          # Main documentation
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment variable template
├── gui_app.py                         # GUI application (tkinter)
├── run_demo.py                        # CLI demo script
├── data/
│   └── sample-service-manual.txt      # Sample service manual
└── src/
    ├── __init__.py                    # Package initialization
    └── extractor.py                   # Main pipeline
```

---

## Contact

For questions, please contact the assignment coordinator at abhishek.kumar@predii.com
