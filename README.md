# NLP Team 12 – Solar RAG Optimizer

This project builds a **Dual-Domain Retrieval-Augmented Generation (RAG) system** optimized for **Upstage Solar LLM**, targeting two heterogeneous knowledge sources:

* **Ewha Womans University Academic Regulations (Korean)**
* **MMLU-pro Benchmark Dataset (English)**

By introducing **language-aware routing** and **domain-specific retrieval strategies**, the system significantly improves answer accuracy while reducing hallucination across both domains.

---

## Project Structure

```
solar-rag-mmlu/
├── data/
│   ├── ewha.pdf                 # Ewha academic regulations
│   ├── keywords.txt             # Domain-specific keywords
│   ├── testset.csv              # Evaluation dataset
│   └── .gitignore
├── embeddings/                  # Vector stores (excluded due to size)
│   ├── ewha_vectorstore/
│   ├── mmlu_vs_400/
│   └── mmlu_vs_1800/
├── src/
│   ├── __init__.py
│   ├── chunker.py               # Chunking strategies
│   ├── loader.py                # Data loading & preprocessing
│   ├── rag_chain.py             # RAG pipelines
│   ├── utils.py                 # Utility functions
│   └── vector_store.py          # Vector DB abstraction
├── run.ipynb                    # End-to-end execution notebook
├── config.py                    # Global configuration
├── README.md
└── .gitignore
```

---

## My Role

I led the **design and optimization of the MMLU RAG pipeline**, with a focus on retrieval robustness and reasoning reliability.

### Key Contributions

* **MMLU RAG Pipeline Design & Optimization**

  * Designed a **Dual-Size indexing and retrieval strategy** to balance fine-grained fact lookup and global context understanding.

* **Domain-Specific Data Engineering**

  * Curated and structured data across five domains:
    **Business, History, Law, Psychology, Philosophy**
  * Implemented a **dual retrieval mechanism** tailored to domain characteristics.

* **Prompt Engineering**

  * Introduced **Two-pass Reasoning** to suppress hallucination.
  * Applied **domain-specific expert personas** to stabilize logical consistency.

* **Qualitative Error Analysis**

  * Analyzed incorrect predictions to identify failure modes and propose system-level improvements.

---

## Pipeline Overview

The system adopts a **language-aware routing architecture**, dynamically selecting the appropriate RAG pipeline based on the input query.

### Overall Flow

1. **Language Detection**

   * Routes queries to:

     * **Korean RAG pipeline** (Ewha regulations)
     * **English RAG pipeline** (MMLU)

2. **Ewha RAG (Korean)**

   * Removes PDF noise and structural artifacts.
   * Uses **ParentDocumentRetriever** to perform clause-level retrieval while preserving higher-level legal context.

3. **MMLU RAG (English)**

   * Applies **Option-Aware Retrieval** by jointly encoding the question and answer options.
   * Uses **Dual-Size chunking** for complementary retrieval perspectives.

4. **Final Generation**

   * Solar LLM generates the final answer using **Two-pass Reasoning**, grounded strictly in retrieved context.

---

## Key Features

### 1. Ewha RAG: Parent–Child Chunking Strategy

**Problem**
Fixed-size chunking often fragmented legal clauses or amplified repetitive keywords, degrading retrieval accuracy.

**Solution**
We adopted a **ParentDocumentRetriever**:

* Retrieval is performed over fine-grained **child chunks** (articles/clauses).
* The model receives the corresponding **parent document** (chapter/section), preserving hierarchical legal structure.

---

### 2. MMLU RAG: Dual-Size & Option-Aware Retrieval

#### Dual-Size Indexing

* **400-character chunks:** precise fact verification
* **1800-character chunks:** broader contextual understanding

Both indices are queried simultaneously to improve recall and reasoning quality.

#### Option-Aware Retrieval

Instead of retrieving context only from the question:

* Each **question–option pair** is treated as a separate retrieval query.
* This enables fine-grained evidence validation for each candidate answer.

---

### 3. Logic-Enhanced Prompting

#### Two-pass Reasoning

Before producing the final answer, the model is instructed to:

1. Analyze retrieved context and determine a reasoning strategy
2. Generate the final response

This explicit reasoning separation significantly reduces hallucination.

#### Domain Personas

Expert personas (e.g., *legal expert*, *economist*) are injected per domain to maintain coherent and domain-consistent reasoning.

---

## Evaluation

* **Final Accuracy:** **86%**
* **Analysis**

  * Conducted qualitative error analysis focusing on:

    * Prior-knowledge interference
    * Subtle legal and scientific nuance mismatches
  * Insights were used to suggest future improvements in retrieval granularity and prompt constraints.

---

## How to Run

This project is optimized for **Google Colab**.

---

## Team Members

* Hwiseo Kim 
* **Yeonhee Kim (MMLU Pipeline)**
* Seohyoun Kim (Ewha Pipeline)


