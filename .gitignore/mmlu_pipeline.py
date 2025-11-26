# mmlu_pipeline.py

import os
import shutil
from typing import Dict, Any

from langchain_chroma import Chroma
from upstage import UpstageEmbeddings

from src.vectorstore import create_vectorstore
from src.processors.mmlu_processor import (
    init_mmlu_vectorstores,
    process_domain_and_save,
)
from src.loader import (
    load_wiki_documents,
    load_local_pdfs,
    load_philosophy_dataset,
    load_history_from_wiki,
)
from src.router import get_rag_chain_for_question
from src.utils.lang import detect_language

from src.config import (
    LOCAL_PATH_800,
    LOCAL_PATH_2000,
    MMLU_CHROMA_PATH_800,
    MMLU_CHROMA_PATH_2000,
    LAW_REGULATIONS_PATH,
    MMLU_KEYWORDS,
)

# =========================================================
# 1. BUILD MMLU VECTOR STORES (로컬 → 드라이브 백업)
# =========================================================
def build_mmlu_vectorstores(embeddings: UpstageEmbeddings) -> None:
    """
    Build the MMLU (800/2000) vectorstores locally and back them up to Google Drive.
    """
    print("==============================================================")
    print(" Building MMLU Vector Stores (Local Build → Drive Backup)")
    print("==============================================================")

    # 1) Create fresh local vectorstores
    vs_800 = create_vectorstore(LOCAL_PATH_800, embeddings)
    vs_2000 = create_vectorstore(LOCAL_PATH_2000, embeddings)

    # 2) Initialize meta config
    init_mmlu_vectorstores(vs_800, vs_2000)

    # 3) Domain-specific processing
    process_domain_and_save("Wiki_Base", load_wiki_documents, MMLU_KEYWORDS)
    process_domain_and_save("Regulations", load_local_pdfs, LAW_REGULATIONS_PATH)
    process_domain_and_save("Philosophy", load_philosophy_dataset, limit=200)

    hist_kw = ["World War II", "Industrial Revolution", "Cold War"]
    process_domain_and_save("History", load_history_from_wiki, hist_kw)

    # 4) Backup to Google Drive
    print("\n💾 Backing Up Vectorstores to Google Drive...")

    if os.path.exists(MMLU_CHROMA_PATH_800):
        shutil.rmtree(MMLU_CHROMA_PATH_800)
    shutil.copytree(LOCAL_PATH_800, MMLU_CHROMA_PATH_800)

    if os.path.exists(MMLU_CHROMA_PATH_2000):
        shutil.rmtree(MMLU_CHROMA_PATH_2000)
    shutil.copytree(LOCAL_PATH_2000, MMLU_CHROMA_PATH_2000)

    print("✅ MMLU Vectorstores Built & Backed Up Successfully.\n")
    

# =========================================================
# 2. LOAD MMLU VECTORSTORES (Drive → Local Cache)
# =========================================================
def load_mmlu_vectorstores(embeddings: UpstageEmbeddings) -> Dict[str, Chroma]:
    """
    Load MMLU vectorstores (800/2000) from Google Drive into a local cache.
    """
    local_cache_root = "/content/local_chroma_cache"
    os.makedirs(local_cache_root, exist_ok=True)

    mmlu_vs_dict = {}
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

        # Copy to local cache if needed
        if not os.path.exists(local_path):
            shutil.copytree(drive_path, local_path)

        try:
            vs = Chroma(persist_directory=local_path, embedding_function=embeddings)
            mmlu_vs_dict[size_key] = vs
            print(f"  -> Loaded {size_key}")
        except Exception as e:
            print(f"❌ Failed to load {size_key}: {e}")

    # Compatibility: "1400" → "2000"
    if "2000" in mmlu_vs_dict:
        mmlu_vs_dict["1400"] = mmlu_vs_dict["2000"]

    print(f"✅ Available Vectorstores: {list(mmlu_vs_dict.keys())}")
    return mmlu_vs_dict


# =========================================================
# 3. BUILD MMLU RAG CHAIN (Option-Aware)
# =========================================================
def build_mmlu_rag_chain(mmlu_vs, api_key, model_name):
    """
    Wrap the full MMLU option-aware RAG chain.
    Returns a callable: rag_pipeline(input_dict) → result.
    """

    def rag_pipeline(input_dict):
        rag_chain, domain = get_rag_chain_for_question(
            input_dict,
            ewha_vs=None,
            mmlu_vs=mmlu_vs,
        )
        if rag_chain is None:
            raise ValueError("No available Vector Store for this question.")

        result = rag_chain.invoke(input_dict)
        return result, domain

    return rag_pipeline
