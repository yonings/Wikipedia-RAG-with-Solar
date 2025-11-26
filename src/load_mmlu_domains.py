# load_mmlu_domains.py

import os
import shutil
from typing import Dict

from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings

from src.ewha_vectorstore import create_vectorstore
from src.mmlu_processor import (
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
def load_mmlu_domains() -> None:
    """
    전역 MMLU 벡터스토어(vs_800, vs_2000)에
    도메인별(MMLU) 코퍼스를 로딩·청킹·저장한다.
    """
    print("\n--------------------------------------------------------------")
    print(" [Step 3] Loading & Indexing MMLU Domains")
    print("--------------------------------------------------------------")

    # 3-1) Wikipedia (키워드 파일 → 키워드 리스트)
    wiki_keywords = load_keywords(MMLU_KEYWORDS_PATH)
    process_domain_and_save("Wiki_Base", load_wiki_documents, wiki_keywords, "Wiki_Base")

    # 3-2) 법령 PDF (로컬 폴더)
    process_domain_and_save("Regulations", load_local_pdfs, LAW_REGULATIONS_PATH, "Regulations",)

    # 3-3) 철학 HuggingFace Dataset
    process_domain_and_save("Philosophy", load_philosophy_dataset, limit=200)
