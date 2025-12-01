# src/config.py

import os
from google.colab import userdata

# =============================================================================
# 1. API Keys
# =============================================================================
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')


# =============================================================================
# 2. Data File Paths
# =============================================================================
EWHA_PDF_PATH = 'data/ewha.pdf'
EWHA_KEYWORDS_PATH = 'data/ewha_keywords.txt'

MMLU_KEYWORDS_PATH = 'data/mmlu_keywords.txt'
TESTSET_PATH = 'data/testset.csv'

# Law / Regulations
LAW_REGULATIONS_PATH = 'data/law_regulations'

# Philosophy (HuggingFace Dataset)
PHILOSOPHY_HF_DATASET = 'AiresPucrs/stanford-encyclopedia-philosophy'

# (기타 사용하지 않는 경로는 주석 유지 혹은 삭제)
# SEC_DATA_PATH = 'data/sec_filings' 
# PSYCHOLOGY_PATH = 'data/psychology_docs' 


# =============================================================================
# 3. VectorStore (Chroma DB) Paths
# =============================================================================

# Ewha (Existing)
EWHA_CHROMA_PATH = 'embeddings/ewha_vs'

# [MMLU Refactored Paths] - Chunk Size 400 / 1800 Only
MMLU_CHROMA_PATH_400 = 'embeddings/mmlu_vs_400'
MMLU_CHROMA_PATH_1800 = 'embeddings/mmlu_vs_1800'

# Local temp paths for Colab builds (Chroma persist logic)
LOCAL_PATH_400 = "/content/mmlu_vs_400_temp"
LOCAL_PATH_1800 = "/content/mmlu_vs_1800_temp"


# =============================================================================
# 4. Upstage Model Settings
# =============================================================================
EMBEDDING_MODEL = "solar-embedding-1-large"
SOLAR_MODEL = "solar-pro2"


# =============================================================================
# 5. RAG Hyperparameters
# =============================================================================

# 5-1. Chunking Strategy (Refactored)
# MMLU: 400 (Small detail), 1800 (Broad context)
MMLU_CHUNK_SIZE_SMALL = 400
MMLU_CHUNK_OVERLAP_SMALL = 100

MMLU_CHUNK_SIZE_LARGE = 1800
MMLU_CHUNK_OVERLAP_LARGE = 400

# Ewha Settings (Existing)
EWHA_CHUNK_SIZE = 800
EWHA_CHUNK_OVERLAP = 150

# 5-2. Retrieval Strategy (Top-K)
EWHA_TOP_K = 4
MMLU_TOP_K = 7  # 기본 검색 K

# 5-3. Re-ranking Hyperparameters
MMLU_RERANK_BASE_K = 25  # 400/1800 두 곳에서 검색하므로 후보군을 넉넉히 잡음
RERANK_FINAL_K = 6      # 최종 문맥 수