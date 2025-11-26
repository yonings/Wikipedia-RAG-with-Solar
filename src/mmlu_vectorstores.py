# mmlu_vectorstores

import os
import shutil
from typing import Dict

from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings

from src.ewha_vectorstore import create_vectorstore
from src.mmlu_processors import (
    init_mmlu_vectorstores,
    process_domain_and_save,
)
from src.loader import (
    load_wiki_documents,
    load_local_pdfs,
    load_philosophy_dataset,
    load_keywords,
)

from config import (
    LOCAL_PATH_800,
    LOCAL_PATH_2000,
    MMLU_CHROMA_PATH_800,
    MMLU_CHROMA_PATH_2000,
    LAW_REGULATIONS_PATH,
    MMLU_KEYWORDS_PATH,
)

def build_mmlu_vectorstores(embeddings: UpstageEmbeddings) -> None:
    """
    MMLU용 벡터스토어(800/2000)를 로컬에서 새로 구축한 뒤,
    Google Drive 경로에 백업한다.
    """
    print("==============================================================")
    print(" Building MMLU Vector Stores (Local Build → Drive Backup)")
    print("==============================================================")

    # 1) 로컬 벡터스토어 초기화 (기존 DB가 있으면 create_vectorstore에서 삭제 후 재생성)
    vs_800 = create_vectorstore(LOCAL_PATH_800, embeddings)
    vs_2000 = create_vectorstore(LOCAL_PATH_2000, embeddings)

    # 2) 전역 벡터스토어 핸들 설정 (mmlu_processor에서 사용)
    init_mmlu_vectorstores(vs_800, vs_2000)

    # 3) 도메인별 데이터 적재 및 인덱싱
    load_mmlu_domains()

    # 4) 완성된 로컬 벡터스토어를 Google Drive에 백업
    print("\n💾 Backing Up Vectorstores to Google Drive...")

    if os.path.exists(LOCAL_PATH_800):
        if os.path.exists(MMLU_CHROMA_PATH_800):
            shutil.rmtree(MMLU_CHROMA_PATH_800)
        shutil.copytree(LOCAL_PATH_800, MMLU_CHROMA_PATH_800)
        print(f"  ✅ Backed up 800 vectorstore to {MMLU_CHROMA_PATH_800}")
    else:
        print(f"  ⚠️ LOCAL_PATH_800 not found ({LOCAL_PATH_800}). Skipping backup for 800.")

    if os.path.exists(LOCAL_PATH_2000):
        if os.path.exists(MMLU_CHROMA_PATH_2000):
            shutil.rmtree(MMLU_CHROMA_PATH_2000)
        shutil.copytree(LOCAL_PATH_2000, MMLU_CHROMA_PATH_2000)
        print(f"  ✅ Backed up 2000 vectorstore to {MMLU_CHROMA_PATH_2000}")
    else:
        print(f"  ⚠️ LOCAL_PATH_2000 not found ({LOCAL_PATH_2000}). Skipping backup for 2000.")

    print("✅ MMLU Vectorstores Built & Backed Up (where available).\n")


# =========================================================
# 2. LOAD MMLU VECTORSTORES (Drive → Local Cache)
# =========================================================
def load_mmlu_vectorstores(embeddings: UpstageEmbeddings) -> Dict[str, Chroma]:
    """
    Google Drive에 백업된 MMLU 벡터스토어(800/2000)를
    로컬 캐시(/content/local_chroma_cache)에 복사한 뒤 로드한다.

    Returns
    -------
    Dict[str, Chroma]
        {"800": vs_800, "2000": vs_2000, "1400": vs_2000} 형태의 dict.
    """
    local_cache_root = "/content/local_chroma_cache"
    os.makedirs(local_cache_root, exist_ok=True)

    mmlu_vs_dict: Dict[str, Chroma] = {}
    mmlu_paths = {
        "800": MMLU_CHROMA_PATH_800,
        "2000": MMLU_CHROMA_PATH_2000,
    }

    print("🔄 Loading MMLU Vectorstores...")

    for size_key, drive_path in mmlu_paths.items():
        local_path = os.path.join(local_cache_root, f"mmlu_vs_{size_key}")

        if not os.path.exists(drive_path):
            print(f"⚠️ Missing drive DB for {size_key}: {drive_path}")
            continue

        # Drive → Local Cache 복사 (이미 있으면 재사용)
        if not os.path.exists(local_path):
            shutil.copytree(drive_path, local_path)

        try:
            vs = Chroma(
                persist_directory=local_path,
                embedding_function=embeddings,
            )
            mmlu_vs_dict[size_key] = vs
            print(f"  -> Loaded {size_key}")
        except Exception as e:
            print(f"❌ Failed to load {size_key}: {e}")

    # 호환성을 위해 "1400" 키는 "2000"과 동일한 벡터스토어를 사용
    if "2000" in mmlu_vs_dict:
        mmlu_vs_dict["1400"] = mmlu_vs_dict["2000"]

    print(f"✅ Available Vectorstores: {list(mmlu_vs_dict.keys())}")
    return mmlu_vs_dict
