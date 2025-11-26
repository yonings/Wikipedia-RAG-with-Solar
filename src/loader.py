# loader.py
"""
RAG 시스템에서 사용할 **문서 로더 모듈**.

이 모듈은 다양한 소스(로컬 PDF, Wikipedia, HuggingFace Dataset, Case Law 등)에서
텍스트를 읽어와 LangChain의 `Document` 리스트 형태로 변환해 준다.

[역할 정리]
- 학습/추론에 사용할 **원천 데이터 로드 전용 모듈**
- 벡터스토어(Chroma)에 넣는 작업, 청킹 등은 `mmlu_processor.py`에서 수행
- 이 파일은 "어디서, 어떻게 데이터를 가져오는지"만 책임진다.

[주요 기능]
- `load_keywords`           : 키워드 텍스트 파일 로드
- `load_test_data`          : CSV 형식의 (질문, 정답) 테스트셋 로드
- `load_wiki_documents`     : Wikipedia에서 키워드 기반 문서 로드
- `load_local_pdfs`         : 폴더 내 로컬 PDF 일괄 로드
- `load_philosophy_dataset` : HuggingFace 철학 데이터셋 로드
"""

import os
import glob
import time
from typing import List, Tuple, Optional

import requests
import pandas as pd
import wikipediaapi
from bs4 import BeautifulSoup
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_upstage import UpstageDocumentParseLoader

# config에서 경로/상수 임포트
from config import (
    PHILOSOPHY_HF_DATASET,
    UPSTAGE_API_KEY,
)

# =============================================================================
# 1. 기본 유틸리티 로더들 (키워드 / 테스트셋)
# =============================================================================

def load_keywords(file_path: str) -> List[str]:
    """
    키워드 텍스트 파일을 한 줄당 하나의 키워드로 읽어 리스트로 반환합니다.

    Parameters
    ----------
    file_path : str
        키워드가 저장된 텍스트 파일 경로.

    Returns
    -------
    List[str]
        공백이 제거된 키워드 문자열 리스트.
    """
    if not os.path.exists(file_path):
        print(f"⚠️ [load_keywords] Keyword file not found at: {file_path}")
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        keywords = [line.strip() for line in f if line.strip()]

    print(f"✅ [load_keywords] Loaded {len(keywords)} keywords from '{file_path}'")
    return keywords

def load_test_data(data_path: str) -> tuple[List[str], List[str]]:
    """테스트셋 CSV 파일을 로드하고 질문과 정답을 반환합니다."""
    data = pd.read_csv(data_path)
    questions = data['prompts'].tolist()
    answers = data['answers'].tolist()
    return questions, answers


# =============================================================================
# 3. Wikipedia 기반 로더
# =============================================================================

def load_wiki_documents(keywords: List[str], domain_tag: str) -> List[Document]:
    """
    주어진 키워드 리스트에 대해 Wikipedia 문서를 조회하고,
    각 문서를 LangChain `Document` 형태로 변환합니다.

    Parameters
    ----------
    keywords : List[str]
        검색할 위키 키워드 리스트.
    domain_tag : str
        메타데이터에 추가할 도메인 태그 (예: "History", "Wiki_Base").

    Returns
    -------
    List[Document]
        로드된 Wikipedia 문서 리스트.
    """
    wiki = wikipediaapi.Wikipedia(
        user_agent="NLP_Team_12_RAG",
        language="en",
        extract_format=wikipediaapi.ExtractFormat.WIKI,
    )

    print(f"\n🌐 [load_wiki_documents] Loading Wikipedia Articles for domain '{domain_tag}'")
    docs: List[Document] = []

    for k in keywords:
        page = wiki.page(k)
        if page.exists():
            docs.append(
                Document(
                    page_content=page.text,
                    metadata={
                        "domain": domain_tag,
                        "keyword": k,
                        "source": "Wikipedia",
                    },
                )
            )
            print(f"  ✅ Loaded Wiki page: {k}")
        else:
            print(f"  ⚠️ Wiki page not found: {k}")

    print(f"✅ [load_wiki_documents] Total {len(docs)} documents loaded for domain '{domain_tag}'")
    return docs


# =============================================================================
# 5. 로컬 PDF 폴더 로더
# =============================================================================

def load_local_pdfs(folder_path: str, domain_tag: str) -> List[Document]:
    """
    특정 폴더 내의 모든 PDF 파일을 Upstage Document Parser로 로드합니다.

    Parameters
    ----------
    folder_path : str
        PDF 파일들이 들어있는 폴더 경로.
    domain_tag : str
        메타데이터에 추가할 도메인 태그 (예: "Regulations", "Psychology").

    Returns
    -------
    List[Document]
        파싱된 문서 리스트. 폴더가 없거나 PDF가 없으면 빈 리스트.
    """
    print(f"\n📁 [load_local_pdfs] Domain='{domain_tag}', Folder='{folder_path}'")

    if not os.path.exists(folder_path):
        print(f"⚠️ [load_local_pdfs] Folder not found: {folder_path}")
        return []

    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    if not pdf_files:
        print(f"⚠️ [load_local_pdfs] No PDF files found in: {folder_path}")
        return []

    documents: List[Document] = []
    for pdf_path in pdf_files:
        file_name = os.path.basename(pdf_path)
        try:
            loader = UpstageDocumentParseLoader(
                api_key=UPSTAGE_API_KEY,
                file_path=pdf_path,
                output_format="text",
            )
            docs = loader.load()
            for d in docs:
                d.metadata.update(
                    {
                        "domain": domain_tag,
                        "source": "LocalPDF",
                        "source_file": file_name,
                    }
                )
            documents.extend(docs)
            print(f"  ✅ Loaded & parsed: {file_name} ({len(docs)} docs)")
        except Exception as e:
            print(f"  ❌ Failed to parse {file_name}: {e}")

    print(f"✅ [load_local_pdfs] Total {len(documents)} documents loaded from '{folder_path}'")
    return documents



# =============================================================================
# 7. 철학 HuggingFace Dataset 로더
# =============================================================================

def load_philosophy_dataset(limit: int = 500) -> List[Document]:
    """
    HuggingFace에 올라와 있는 철학 관련 텍스트 데이터셋을 로드합니다.

    Parameters
    ----------
    limit : int, default 500
        최대 로드할 문서 개수.

    Returns
    -------
    List[Document]
        'content' 또는 'text' 필드를 사용한 Document 리스트.
    """
    print(f"\n📚 [load_philosophy_dataset] Loading dataset '{PHILOSOPHY_HF_DATASET}' (limit={limit})")

    try:
        # streaming=True로 설정하여 메모리 사용을 줄임
        ds = load_dataset(PHILOSOPHY_HF_DATASET, split="train", streaming=True)
        documents: List[Document] = []
        count = 0

        for item in ds:
            if count >= limit:
                break

            content = item.get("content") or item.get("text") or ""
            if not content:
                continue

            documents.append(
                Document(
                    page_content=content,
                    metadata={"domain": "Philosophy", "source": PHILOSOPHY_HF_DATASET},
                )
            )
            count += 1

        print(f"✅ [load_philosophy_dataset] Loaded {len(documents)} documents.")
        return documents

    except Exception as e:
        print(f"❌ [load_philosophy_dataset] Error while loading dataset: {e}")
        return []

