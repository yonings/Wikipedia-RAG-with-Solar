# src/chunker.py

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.utils import filter_complex_metadata
# 🚨 [수정] 도메인별로 분리된 하이퍼파라미터를 가져옵니다.
from config import EWHA_CHUNK_SIZE, EWHA_CHUNK_OVERLAP, MMLU_CHUNK_SIZE, MMLU_CHUNK_OVERLAP


# chunk_regulations_documents (Ewha 규정용)
def chunk_regulations_documents(documents: List[Document]) -> List[Document]:
    """
    Applies structure-based chunking tailored for Academic Regulations (Layzer/Structured) PDF documents.
    Uses EWHA_CHUNK_SIZE and OVERLAP.
    """
    print("-------------------------------------------- Regulations Chunker: Custom Regex Chunking Start ... -----------------------------")

    # 1. Regulations (Layzer) 전용 구분자 설정 (정규표현식 사용)
    separators = [
        r"제\d+장",       # Example: "제1장 총칙" (Highest priority for structured docs)
        r"제\d+조",       # Example: "제1조(목적)"
        "\n---",
        "\n\n",
        "\n",
        " ",
        ""
    ]

    # 2. 올바른 구문으로 Splitter 인스턴스 생성
    regulations_splitter = RecursiveCharacterTextSplitter(
        # 🚨 [수정 1] EWHA 도메인의 CHUNK_SIZE 사용
        chunk_size=EWHA_CHUNK_SIZE, 
        # 🚨 [수정 2] EWHA 도메인의 CHUNK_OVERLAP 사용
        chunk_overlap=EWHA_CHUNK_OVERLAP,
        separators=separators,
        is_separator_regex=True, # 정규표현식 사용 플래그를 True로 명시
        length_function=len
    )

    # 3. 청킹 실행
    splits = regulations_splitter.split_documents(documents)

    # 4. Layzer 복잡 메타데이터 필터링
    filtered_splits = filter_complex_metadata(splits)

    print(f"\n[Success✅] Regulations documents split into {len(filtered_splits)} chunks.")
    return filtered_splits


# chunk_wiki_documents (MMLU/Wikipedia용)
def chunk_wiki_documents(documents: List[Document]) -> List[Document]:
    """
    Applies standard chunking tailored for Wikipedia/General Text documents
    Uses MMLU_CHUNK_SIZE and OVERLAP.
    """
    print("-------------------------------------------- Wiki Chunker: Standard Chunking Start ... --------------------------------------------")

    # 1. Wiki 전용 구분자 설정 (표준 문단/줄 구분자 사용)
    separators = [
        "\n\n",          # Double newline (Paragraph)
        "\n",            # Single newline (Line break)
        " ",             # Space
        ""
    ]

    # 2. 올바른 구문으로 Splitter 인스턴스 생성
    wiki_splitter = RecursiveCharacterTextSplitter(
        # 🚨 [수정 3] MMLU 도메인의 CHUNK_SIZE 사용
        chunk_size=MMLU_CHUNK_SIZE,
        # 🚨 [수정 4] MMLU 도메인의 CHUNK_OVERLAP 사용
        chunk_overlap=MMLU_CHUNK_OVERLAP,
        separators=separators,
        is_separator_regex=False, # 정규표현식 사용 플래그를 False로 명시
        length_function=len
    )

    # 3. 청킹 실행
    splits = wiki_splitter.split_documents(documents)

    # 4. Layzer 복잡 메타데이터 필터링
    filtered_splits = filter_complex_metadata(splits)

    print(f"\n[Success✅] MMLU/Wiki documents split into {len(filtered_splits)} chunks.")
    return filtered_splits