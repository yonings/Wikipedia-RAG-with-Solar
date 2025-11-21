# src/chunker.py

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.utils import filter_complex_metadata
from config import CHUNK_SIZE, CHUNK_OVERLAP


# chunk_regulations_documents
def chunk_regulations_documents(documents: List[Document]) -> List[Document]:
    """
    Applies structure-based chunking tailored for Academic Regulations (Layzer/Structured) PDF documents.
    Layzer's complex metadata is filtered out here.
    """
    print("-------------------------------------------- Regulations Chunker: Custom Regex Chunking Start ... -----------------------------")

    # 1. Regulations (Layzer) 전용 구분자 설정 (정규표현식 사용)
    # separators = [
    #     r"제\d+장",      # Example: "제1장 총칙" (Highest priority for structured docs)
    #     r"제\d+조",      # Example: "제1조(목적)"
    #     "\n---",
    #     "\n\n",
    #     "\n",
    #     " ",
    #     ""
    # ]
    # separators = [
    #     # 1. 🔍 Lookahead 기반 구조적 분리자 (최고 우선순위 - Lookahead를 사용해 오류 방지)
    #     r"(제\d+장)",                 # 제N장 총칙
    #     r"(제\d+조의?\d*\([가-힣\s·,]+\))",   # 제N조(목적), 제N조의M(목적)
    #     r"(\[별표 \d+\])",              # [별표 N]
    #     r"(부칙)",                      # 부칙
    #     r"(\(서식 제\d+호\))",          # (서식 제N호)

    #     # 2. 🔢 항/호 분리자 (동그라미 숫자, 아라비아 숫자 목록)
    #     r"(\s+[①-⑳]\s+)", 
    #     r"(\s+\d+\.\s+)",           

    #     # 3. 🔗 일반 단락 분리자 (최하위 우선순위)
    #     "\n\n",                             # 이중 줄바꿈
    #     "\n",                               # 단일 줄바꿈
    #     " ",                                # 공백
    # ]

    # separators = [
    # # 1. 🔍 Lookahead 기반 구조적 분리자
    #     r"(?=\s*제\d+장)",                          # 제N장
    #     r"(?=\s*제\d+조의?\d*\([가-힣\s·,]+\))",     # 제N조(...), 제N조의M(...)
    #     r"(?=\s*\[별표 \d+\])",                      # [별표 N]
    #     r"(?=\s*부칙)",                              # 부칙
    #     r"(?=\s*\(서식 제\d+호\))",                  # (서식 제N호)

    #     # 2. 🔢 항/호 분리자 (동그라미 숫자, 숫자.)
    #     r"(?=\s+[①-⑳]\s+)",                         # 앞뒤 공백 필수 동그라미 숫자 (다음 청크에 포함)
    #     r"(?=\s+\d+\.\s+)",                          # 앞뒤 공백 필수 "1." 형식 (다음 청크에 포함)

    #     # 3. 🔗 일반 단락 분리자
    #     "\n\n",
    #     "\n",
    #     " ",
    # ]

    separators = [
        "\n\n",
        "\n",
        " ",
    ]


    # 2. 올바른 구문으로 Splitter 인스턴스 생성
    regulations_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=separators,
        # is_separator_regex=True, # 정규표현식 사용 플래그를 True로 명시
        length_function=len
    )

    # 3. 청킹 실행
    splits = regulations_splitter.split_documents(documents)

    # 4. Layzer 복잡 메타데이터 필터링
    # filtered_splits = filter_complex_metadata(splits)

    # print(f"\n[Success✅] Regulations documents split into {len(filtered_splits)} chunks.")
    # return filtered_splits

    print(f"\n[Success✅] Regulations documents split into {len(splits)} chunks.")
    return splits


# chunk_wiki_documents
def chunk_wiki_documents(documents: List[Document]) -> List[Document]:
    """
    Applies standard chunking tailored for Wikipedia/General Text documents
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
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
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
