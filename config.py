# config.py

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

# Business (SEC 10-K filings)
SEC_DATA_PATH = 'data/sec_filings'

# Law / Regulations (사용자가 직접 PDF 폴더 구성)
LAW_REGULATIONS_PATH = 'data/law_regulations'

# Psychology PDFs
PSYCHOLOGY_PATH = 'data/psychology_docs'

# Philosophy (HuggingFace Dataset)
PHILOSOPHY_HF_DATASET = 'AiresPucrs/stanford-encyclopedia-philosophy'


# =============================================================================
# 3. VectorStore (Chroma DB) Paths
# =============================================================================

# Ewha (Single-size)
EWHA_CHROMA_PATH = 'embeddings/ewha_vs'

# MMLU (Legacy Single-size)
MMLU_CHROMA_PATH = 'embeddings/mmlu_vs'

# MMLU Multi-size (Phase 3)
MMLU_CHROMA_PATH_800 = 'embeddings/mmlu_vs_800'
MMLU_CHROMA_PATH_1400 = 'embeddings/mmlu_vs_1400'
MMLU_CHROMA_PATH_2000 = 'embeddings/mmlu_vs_2000'

# Local temp paths for Colab builds
LOCAL_PATH_800 = "/content/mmlu_vs_800_temp"
LOCAL_PATH_2000 = "/content/mmlu_vs_2000_temp"


# =============================================================================
# 4. Upstage Model Settings
# =============================================================================
EMBEDDING_MODEL = "solar-embedding-1-large"
SOLAR_MODEL = "solar-pro2"


# =============================================================================
# 5. RAG Hyperparameters
# =============================================================================
# 5-1. Chunking Strategy
EWHA_CHUNK_SIZE = 800
EWHA_CHUNK_OVERLAP = 150

# 기본 MMLU chunk (multi-size에서는 800 / 1400 / 2000 사용)
MMLU_CHUNK_SIZE = 1400
MMLU_CHUNK_OVERLAP = 300

# 5-2. Retrieval Strategy (Top-K)
EWHA_TOP_K = 4  # Ewha: 팩트 기반이라 작은 K 사용

# MMLU 검색 설정
MMLU_TOP_K = 7  # 기본 검색 K

# 5-3. Re-ranking Hyperparameters
MMLU_RERANK_BASE_K = 15  # 1차 검색 후보 수
RERANK_FINAL_K = 5       # 재정렬 후 최종 문맥 수

