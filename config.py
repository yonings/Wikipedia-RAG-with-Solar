# config.py

import os

# 1. Project Root Directory (본인의 경로에 맞게 수정되어 있어야 합니다)
BASE_DIR = "/content/drive/MyDrive/3학년 2학기 /자연어 처리_개인/nlp_team_12"

# 2. Paths to Data Files
EWHA_PDF_PATH = os.path.join(BASE_DIR, "data", "ewha.pdf")
EWHA_KEYWORDS_PATH = os.path.join(BASE_DIR, "data", "ewha_keywords.txt")
MMLU_KEYWORDS_PATH = os.path.join(BASE_DIR, "data", "mmlu_keywords.txt")
TESTSET_PATH = os.path.join(BASE_DIR, "data", "testset.csv")

# 3. Paths to Chroma DB (Vector Stores)
# Ewha (Single Size)
EWHA_CHROMA_PATH = os.path.join(BASE_DIR, "embeddings", "ewha_vs")

# MMLU (Original Single - 호환성용)
MMLU_CHROMA_PATH = os.path.join(BASE_DIR, "embeddings", "mmlu_vs")

# 🚨 [추가] Phase 3: MMLU Multi-size DB Paths
MMLU_CHROMA_PATH_800 = os.path.join(BASE_DIR, "embeddings", "mmlu_vs_800")
MMLU_CHROMA_PATH_1400 = os.path.join(BASE_DIR, "embeddings", "mmlu_vs_1400")
MMLU_CHROMA_PATH_2000 = os.path.join(BASE_DIR, "embeddings", "mmlu_vs_2000")

# 4. Upstage Model Settings
EMBEDDING_MODEL = "solar-embedding-1-large"
SOLAR_MODEL = "solar-pro2"

# [NEW] Additional Data Paths 
DATA_DIR = os.path.join(BASE_DIR, "data")

# 1. Business (SEC 10-K)
SEC_DATA_PATH = os.path.join(DATA_DIR, "sec_filings")

# 2. Law (판례 및 법령)
# 판례 데이터(Case Law)가 저장될 폴더
CASE_LAW_PATH = os.path.join(DATA_DIR, "case_law")
# 법령 PDF(Regulations)가 저장된 폴더 (사용자가 직접 넣음)
LAW_REGULATIONS_PATH = os.path.join(DATA_DIR, "law_regulations")

# 3. Psychology (심리학 PDF 폴더)
PSYCHOLOGY_PATH = os.path.join(DATA_DIR, "psychology_docs")

# 4. Philosophy (HuggingFace Cache는 자동 관리되지만, 명시적 설정 가능)
PHILOSOPHY_HF_DATASET = "AiresPucrs/stanford-encyclopedia-philosophy"

# 5. History (Wiki 키워드 파일 경로 - 없으면 코드 내 리스트 사용)
HISTORY_KEYWORDS_PATH = os.path.join(BASE_DIR, "data", "history_keywords.txt")




# 5. RAG Hyperparameters

# 5-1. Chunking Strategy (도메인별 분리)
EWHA_CHUNK_SIZE = 800
EWHA_CHUNK_OVERLAP = 150

MMLU_CHUNK_SIZE = 1400     # (기본값, Multi-size에서는 800, 1400, 2000 사용)
MMLU_CHUNK_OVERLAP = 300

# 5-2. Retrieval Strategy (도메인별 K값)
EWHA_TOP_K = 3   # Ewha: 팩트 위주라 적게 검색

# MMLU: Re-ranking 적용 전/후 K값
MMLU_TOP_K = 7   # (기본 체인 사용 시 K값)

# 🚨 [추가] Re-ranking 관련 하이퍼파라미터
MMLU_RERANK_BASE_K = 15  # 1차 검색에서 후보를 넓게 가져옴 (예: 15개)
RERANK_FINAL_K = 5       # LLM이 재정렬한 후 최종적으로 사용할 Context 개수