# config.py

import os

# Project Root Directory
BASE_DIR = "/content/drive/MyDrive/3학년 2학기 /자연어 처리_개인/김서현/nlp_team_12"

# Paths to Chroma DB
EWHA_CHROMA_PATH = os.path.join(BASE_DIR, "embeddings", "ewha_vs")
MMLU_CHROMA_PATH = os.path.join(BASE_DIR, "embeddings", "mmlu_vs")

# Paths to data files
EWHA_PDF_PATH = os.path.join(BASE_DIR, "data", "ewha.pdf")
EWHA_KEYWORDS_PATH = os.path.join(BASE_DIR, "data", "ewha_keywords.txt")
MMLU_KEYWORDS_PATH = os.path.join(BASE_DIR, "data", "mmlu_keywords.txt")
TESTSET_PATH = os.path.join(BASE_DIR, "data", "testset.csv")

# Upstage Model Settings
EMBEDDING_MODEL = "solar-embedding-1-large"
SOLAR_MODEL = "solar-pro2"

# RAG Hyperparameters
EWHA_CHUNK_SIZE = 800
EWHA_CHUNK_OVERLAP = 150
MMLU_CHUNK_SIZE = 1400
MMLU_CHUNK_OVERLAP = 300

# 도메인 별 TOP_K 
EWHA_TOP_K = 3
MMLU_TOP_K = 7           # Number of top relevant chunks to retrieve (Retrieval K)
