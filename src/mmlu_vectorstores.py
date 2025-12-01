# src/mmlu_vectorstores.py
"""
MMLU 전용 벡터스토어(Build & Load) 유틸리티 모듈.

[역할]
- Upstage Embeddings를 사용해 로컬(Colab) 경로에 MMLU 벡터스토어(400/1800)를 구축
- 구축된 로컬 벡터스토어를 Google Drive에 백업
- 추론 시에는 Drive에 저장된 벡터스토어를 로컬 캐시로 복사하여 로드

[Chunk Policy]
- 400 (Small)
- 1800 (Large)
"""

import os
import shutil
from typing import Dict
from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings

# Import Loaders & Processor
from src.loader import (
    load_keywords,
    load_wiki_documents,
    load_local_pdfs,
    load_philosophy_dataset,
    load_history_from_wiki
)
from src.mmlu_processor import process_domain_and_save
from src.ewha_vectorstore import create_vectorstore # 재사용

from config import (
    LOCAL_PATH_400,
    LOCAL_PATH_1800,
    MMLU_CHROMA_PATH_400,
    MMLU_CHROMA_PATH_1800,
    MMLU_KEYWORDS_PATH,
    LAW_REGULATIONS_PATH
)


def build_mmlu_vectorstores(embeddings: UpstageEmbeddings) -> None:
    """
    MMLU 벡터스토어(400, 1800)를 로컬에서 구축하고 드라이브에 백업합니다.
    """
    print("==============================================================")
    print(" 🏗️ Building MMLU Vector Stores (400 / 1800)")
    print("==============================================================")

    # 1. 로컬 벡터스토어 생성 (기존 DB 삭제 후 재생성)
    #    Chunk Size 400, 1800 두 가지만 생성
    vs_400 = create_vectorstore(LOCAL_PATH_400, embeddings)
    vs_1800 = create_vectorstore(LOCAL_PATH_1800, embeddings)
    
    # Processor에 넘길 딕셔너리
    vs_dict = {'400': vs_400, '1800': vs_1800}
    
    # 2. 도메인별 처리 (Pipeline)
    
    # (1) Wiki Base
    mmlu_keywords = load_keywords(MMLU_KEYWORDS_PATH)
    if mmlu_keywords:
        process_domain_and_save(
            "Wiki_Base", vs_dict, 
            load_wiki_documents, 
            keywords=mmlu_keywords, 
            domain_tag="MMLU_Base"
        )

    # (2) Regulations (Law)
    process_domain_and_save(
        "Regulations", vs_dict,
        load_local_pdfs,
        folder_path=LAW_REGULATIONS_PATH,
        domain_tag="Law_Regulations"
    )

    # (3) Philosophy (Limit 200)
    process_domain_and_save(
        "Philosophy", vs_dict,
        load_philosophy_dataset,
        limit=200
    )

    # (4) History (Wiki)
    hist_kw = ["World War II", "Industrial Revolution", "Cold War"]
    process_domain_and_save(
        "History", vs_dict,
        load_history_from_wiki,
        keywords=hist_kw
    )

    # 3. 구글 드라이브 백업
    print("\n💾 Backing Up Vectorstores to Google Drive...")
    backup_targets = [
        (LOCAL_PATH_400, MMLU_CHROMA_PATH_400),
        (LOCAL_PATH_1800, MMLU_CHROMA_PATH_1800)
    ]

    for local, drive in backup_targets:
        if os.path.exists(local):
            if os.path.exists(drive):
                shutil.rmtree(drive)
            shutil.copytree(local, drive)
            print(f"  ✅ Backed up to: {drive}")
        else:
            print(f"  ⚠️ Local DB not found: {local}")

    print("\n✅ MMLU Build Complete.\n")

def load_mmlu_vectorstores(embeddings: UpstageEmbeddings) -> Dict[str, Chroma]:
    """드라이브에 저장된 MMLU 벡터스토어(400, 1800)를 로컬 캐시로 로드합니다."""
    local_cache_root = "/content/local_chroma_cache"
    os.makedirs(local_cache_root, exist_ok=True)

    mmlu_vs_dict = {}
    
    # 로드할 경로 매핑
    paths = {
        "400": MMLU_CHROMA_PATH_400,
        "1800": MMLU_CHROMA_PATH_1800
    }

    print("🔄 Loading MMLU Vectorstores (400, 1800)...")
    for key, drive_path in paths.items():
        local_path = os.path.join(local_cache_root, f"mmlu_vs_{key}")
        
        # Drive -> Local Copy
        if os.path.exists(drive_path):
            if not os.path.exists(local_path):
                shutil.copytree(drive_path, local_path)
            
            try:
                vs = Chroma(persist_directory=local_path, embedding_function=embeddings)
                mmlu_vs_dict[key] = vs
                print(f"  -> Loaded Size {key}")
            except Exception as e:
                print(f"  ❌ Failed to load {key}: {e}")
        else:
            print(f"  ⚠️ Drive path missing for {key}: {drive_path}")
    
    return mmlu_vs_dict