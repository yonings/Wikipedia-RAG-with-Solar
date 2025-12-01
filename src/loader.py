# src/loader.py

import os
import glob
import pandas as pd
import wikipediaapi
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_upstage import UpstageDocumentParseLoader
from datasets import load_dataset
from config import UPSTAGE_API_KEY, PHILOSOPHY_HF_DATASET

# =============================================================================
# 1. 유틸리티 로더
# =============================================================================

def load_keywords(file_path: str) -> List[str]:
    """텍스트 파일에서 키워드 리스트를 로드합니다."""
    if not os.path.exists(file_path):
        print(f"⚠️ [load_keywords] File not found: {file_path}")
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def load_test_data(data_path: str) -> Tuple[List[str], List[str]]:
    """CSV 파일에서 질문과 정답을 로드합니다."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Test data not found: {data_path}")
    
    df = pd.read_csv(data_path)
    # 컬럼명 공백 제거
    df.columns = [c.strip() for c in df.columns]
    
    # 컬럼명 호환성 체크
    q_col = 'prompts' if 'prompts' in df.columns else 'question'
    a_col = 'answers' if 'answers' in df.columns else 'answer'
    
    if q_col not in df.columns or a_col not in df.columns:
        raise KeyError(f"Column mismatch. Found: {df.columns}")

    return df[q_col].tolist(), df[a_col].tolist()


# =============================================================================
# 2. 도메인별 데이터 로더 (from run_ver3)
# =============================================================================

def load_wiki_documents(keywords: List[str], domain_tag: str = "Wiki_Base") -> List[Document]:
    """Wikipedia에서 키워드 기반 문서를 로드합니다."""
    wiki = wikipediaapi.Wikipedia(
        user_agent="NLP_Team_12_RAG",
        language="en",
        extract_format=wikipediaapi.ExtractFormat.WIKI,
    )

    print(f"\n🌐 [Wiki] Loading {len(keywords)} keywords for '{domain_tag}'...")
    docs = []
    for k in keywords:
        page = wiki.page(k)
        if page.exists():
            docs.append(Document(
                page_content=page.text,
                metadata={"domain": domain_tag, "keyword": k, "source": "Wikipedia"}
            ))
            print(f"  - Loaded: {k}")
        else:
            print(f"  - ⚠️ Not Found: {k}")
    return docs


def load_local_pdfs(folder_path: str, domain_tag: str) -> List[Document]:
    """로컬 폴더의 PDF를 Upstage Parser로 로드합니다."""
    print(f"\n📁 [PDF] Loading from '{folder_path}' (Domain: {domain_tag})...")
    
    if not os.path.exists(folder_path):
        print(f"⚠️ Folder not found: {folder_path}")
        return []

    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    documents = []

    for pdf_path in pdf_files:
        try:
            loader = UpstageDocumentParseLoader(
                api_key=UPSTAGE_API_KEY,
                file_path=pdf_path,
                output_format="text"
            )
            # Upstage 로더는 리스트를 반환
            curr_docs = loader.load()
            for d in curr_docs:
                d.metadata.update({
                    "domain": domain_tag,
                    "source": "LocalPDF",
                    "file_name": os.path.basename(pdf_path)
                })
            documents.extend(curr_docs)
            print(f"  - Parsed: {os.path.basename(pdf_path)}")
        except Exception as e:
            print(f"  - ❌ Error parsing {os.path.basename(pdf_path)}: {e}")

    return documents


def load_philosophy_dataset(limit: int = 200) -> List[Document]:
    """HuggingFace 철학 데이터셋을 스트리밍으로 로드합니다."""
    print(f"\n📚 [Philosophy] Loading HF dataset '{PHILOSOPHY_HF_DATASET}' (Limit: {limit})...")
    
    documents = []
    try:
        ds = load_dataset(PHILOSOPHY_HF_DATASET, split="train", streaming=True)
        count = 0
        for item in ds:
            if count >= limit:
                break
            content = item.get("content") or item.get("text") or ""
            if content:
                documents.append(Document(
                    page_content=content,
                    metadata={"domain": "Philosophy", "source": PHILOSOPHY_HF_DATASET}
                ))
                count += 1
        print(f"  ✅ Loaded {len(documents)} philosophy documents.")
    except Exception as e:
        print(f"  ❌ Error loading philosophy dataset: {e}")
    
    return documents


def load_history_from_wiki(keywords: List[str] = None) -> List[Document]:
    """역사 관련 위키 문서를 로드합니다."""
    if not keywords:
        keywords = ["World War II", "Industrial Revolution", "Cold War"]
    return load_wiki_documents(keywords, domain_tag="History")