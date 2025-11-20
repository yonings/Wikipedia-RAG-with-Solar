# Natural-Language-Processing

Project Structure

```
nlp_team_12/
├── data/
│   └── raw/
│       ├── ewha.pdf             # # Primary source document (Ewha domain).
│       ├── keywords.txt         # Keywords for 5 additional domains (Law, Psychology, etc.).
│       └── testset.csv          # Evaluation questions for the RAG pipeline.
├── embeddings/
│   └── chroma_db/               # Persistent storage for the Chroma Vector Database.
│       └── ...                  # (ChromaDB 내부 파일들)
├── notebooks/
│   └── data_exploration.ipynb
├── src/
│   ├── __init__.py
│   ├── 
│   ├── 
│   └── 
├── config.py                    # Defines environment variables (API Key, model names, paths).
├── run.py                      # The entry point script to run the entire RAG workflow.
└── README.md
```

