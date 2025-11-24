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
from langchain_community.vectorstores.utils import filter_complex_metadata

# API 키는 환경 변수에서 로드
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY


# create_vector_store (수정된 최종 버전)
def create_vector_store(chunks: List[Document], path: str, embedding_model: str) -> VectorStore:
    """
    [🚀 속도 개선 적용]: Google Drive에 직접 쓰지 않고 로컬에 구축 후 Drive로 복사합니다.
    """
    print("------------------------------------------------- Embedding and Vector Store Setup Start ------------------------------------------")
    start_time = time.time()

    # 1. 경로 설정
    drive_path = path
    domain_name = os.path.basename(drive_path).replace('_vs', '').upper() # 예: MMLU_800
    
    # 🚨 [수정] 임시 폴더 이름이 겹치지 않도록 도메인 이름을 붙입니다.
    # 예: /content/temp_chroma_db_MMLU_800
    local_path = f"/content/temp_chroma_db_{domain_name}"
    
    # 2. 복잡한 메타데이터 필터링 (PDF에서 로드된 복잡한 Layzer 메타데이터 오류 방지)
    chunks = filter_complex_metadata(chunks)

    try:
        # 3. Embedding Model Initialization
        upstage_embeddings = UpstageEmbeddings(api_key=UPSTAGE_API_KEY, model=EMBEDDING_MODEL)
        print(f"  - Upstage Solar Embedding model '{EMBEDDING_MODEL}' initialized.")
        
        # 4. 임시 로컬 경로 정리
        if os.path.exists(local_path):
            shutil.rmtree(local_path)
            print(f"  - 기존 임시 로컬 DB 삭제: {local_path}")
            
        print(f"  - Starting indexing {len(chunks)} chunks for {domain_name} DB...")

        # 5. 🚀 로컬 경로에 Vector Store 구축 (쓰기 속도 개선)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=upstage_embeddings,
            persist_directory=local_path, # 임시 로컬 경로에 구축
        )
        # vectorstore.persist() : 새 chroma에서는 persist_directory를 주면 그 경로에 알아서 저장하므로 .persist() 안불러도됨
        print(f"  -> Total Chunks Indexed: {len(chunks)}")
        print(f"  -> Elapsed Time (Local Build): {time.time() - start_time:.2f} seconds")


        # 6. 💾 Google Drive 경로에 복사 (영구 저장)
        print(f"  - [Backing Up] 로컬 DB를 Google Drive ({drive_path})로 복사 중...")
        
        if os.path.exists(drive_path):
            shutil.rmtree(drive_path) 
            
        shutil.copytree(local_path, drive_path) # 로컬에서 Drive로 복사
        print("  -> ✅ Google Drive 백업 완료.")

        # 7. 임시 로컬 경로 삭제 (Cleanup)
        shutil.rmtree(local_path) 
        print(f"  - 임시 로컬 DB ({local_path}) 정리 완료.")

        end_time = time.time()
        print(f"  -> Total Elapsed Time: {end_time - start_time:.2f} seconds")
        print(f"\n[Success✅] {domain_name} Vector Store built and persisted.")
        
        # 8. 최종적으로 Drive 경로에서 DB를 로드하여 반환
        final_vectorstore = Chroma(persist_directory=drive_path, embedding_function=upstage_embeddings)
        return final_vectorstore

    except Exception as e:
        print(f"\n[Failure❌] Error during Vector Store setup for {domain_name}: {e}")
        return None