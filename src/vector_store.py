# src/vector_store.py

from typing import List
from langchain_core.documents import Document
from langchain_upstage import UpstageEmbeddings
from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStore
from google.colab import userdata
import os
import shutil
import time
from config import EMBEDDING_MODEL

# API 키는 환경 변수에서 로드
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY


# create_vector_store
def create_vector_store(chunks: List[Document], db_path: str) -> VectorStore:
    """
    Uses Solar Embedding to index chunks into ChromaDB at the specified db_path.
    This function is called separately for the Regulations DB and MMLU DB.
    """
    print("------------------------------------------------- Embedding and Vector Store Setup Start ------------------------------------------")
    start_time = time.time()

    # Path에서 DB 이름 추출 (예: 'ewha_vs' -> 'EWHA')
    domain_name = os.path.basename(db_path).replace('_vs', '').upper()

    try:
        # 1. Embedding Model Initialization
        # API Key는 환경 변수에서 자동으로 로드됩니다.
        upstage_embeddings = UpstageEmbeddings(api_key=UPSTAGE_API_KEY, model=EMBEDDING_MODEL)
        print(f"  - Upstage Solar Embedding model '{EMBEDDING_MODEL}' initialized.")

        # 2. Delete existing DB for a clean, fresh run (if exists)
        if os.path.exists(db_path):
            try:
                shutil.rmtree(db_path) # 실제로 DB 디렉토리를 삭제
                time.sleep(2)
                print(f"  - Existing Chroma DB deleted: {db_path}")
            except OSError as e:
                # 파일이 사용 중이거나 다른 권한 문제로 삭제가 안 될 경우를 대비
                print(f"  - Error deleting directory {db_path}: {e}")
                pass
        else:
            print(f"  - Chroma DB does not exist at {db_path}. Proceeding with new creation.")

        # 3. Build and Persist Chroma Vector Store
        print(f"  - Starting indexing {len(chunks)} chunks for {domain_name} DB...")

        # Chroma.from_documents가 청크를 임베딩하고 저장소에 인덱싱합니다.
        # collection_name을 명시하여 Chroma DB 내에서 컬렉션 이름을 지정합니다.
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=upstage_embeddings,
            persist_directory=db_path,
            # 나중에 mmlu 5개로 나누는 경우 collection 구분
            # collection_name=f"{domain_name.lower()}_collection" # 👈 컬렉션 이름 추가
        )

        end_time = time.time()
        elapsed = end_time - start_time

        print(f"  -> Total Chunks Indexed: {len(chunks)}")
        print(f"  -> DB Path: {db_path}")
        print(f"  -> Elapsed Time: {elapsed:.2f} seconds")
        print(f"\n[Success✅] {domain_name} Vector Store built and persisted.")
        return vectorstore

    except Exception as e:
        print(f"\n[Failure❌] Error during Vector Store setup for {domain_name}: {e}")
        return None
