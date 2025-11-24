# src/chunker.py

# 🚨 [수정] Tuple을 추가로 import 했습니다.
from typing import List, Dict, Tuple 
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.utils import filter_complex_metadata
from config import EWHA_CHUNK_SIZE, EWHA_CHUNK_OVERLAP, MMLU_CHUNK_SIZE, MMLU_CHUNK_OVERLAP


# -----------------------------------------------------------------------
# 🚨 [추가] MMLU용 Multi-size Chunking (Phase 3)
# -----------------------------------------------------------------------
def chunk_mmlu_multi_size(
    documents: List[Document],
    sizes: Tuple[int] = (800, 1400, 2000), # S, M, L 사이즈
    overlap: int = MMLU_CHUNK_OVERLAP
) -> Dict[str, List[Document]]:
    """
    MMLU 위키 문서를 여러 청크 사이즈로 나누어 Dictionary 형태로 반환합니다.
    """
    results = {}
    
    # Wiki 전용 구분자 설정 (표준 문단/줄 구분자 사용)
    separators = [ "\n\n", "\n", ".", " ", "" ]

    for size in sizes:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=separators,
        )
        
        # 1. 청킹 실행
        splits = splitter.split_documents(documents)
        
        # 2. Layzer 복잡 메타데이터 필터링 (안정성 확보)
        filtered_splits = filter_complex_metadata(splits)
        
        key = str(size)
        print(f"[Chunking] size={size}, total_chunks={len(filtered_splits)}")
        results[key] = filtered_splits

    return results


# -----------------------------------------------------------------------
# chunk_regulations_documents (Ewha 규정용)
# -----------------------------------------------------------------------
def chunk_regulations_documents(documents: List[Document]) -> List[Document]:
    """
    Applies structure-based chunking tailored for Academic Regulations (Layzer/Structured) PDF documents.
    Uses EWHA_CHUNK_SIZE and OVERLAP.
    """
    print("-------------------------------------------- Regulations Chunker: Custom Regex Chunking Start ... -----------------------------")

    # 1. Regulations (Layzer) 전용 구분자 설정 (정규표현식 사용)
    separators = [
        r"제\d+장",       # Example: "제1장 총칙"
        r"제\d+조",       # Example: "제1조(목적)"
        "\n---",
        "\n\n",
        "\n",
        " ",
        ""
    ]

    # 2. 올바른 구문으로 Splitter 인스턴스 생성
    regulations_splitter = RecursiveCharacterTextSplitter(
        # EWHA 도메인의 CHUNK_SIZE 사용
        chunk_size=EWHA_CHUNK_SIZE, 
        # EWHA 도메인의 CHUNK_OVERLAP 사용
        chunk_overlap=EWHA_CHUNK_OVERLAP,
        separators=separators,
        is_separator_regex=True, 
        length_function=len
    )

    # 3. 청킹 실행
    splits = regulations_splitter.split_documents(documents)

    # 4. Layzer 복잡 메타데이터 필터링
    filtered_splits = filter_complex_metadata(splits)

    print(f"\n[Success✅] Regulations documents split into {len(filtered_splits)} chunks.")
    return filtered_splits


# -----------------------------------------------------------------------
# chunk_wiki_documents (MMLU/Wikipedia용 - 일반 청킹은 이제 사용 안 함)
# -----------------------------------------------------------------------
def chunk_wiki_documents(documents: List[Document]) -> List[Document]:
    """
    기존의 단일 청킹 함수입니다. (Multi-size 전략 사용 시 이 함수는 사용되지 않습니다.)
    """
    # 🚨 [주의] Multi-size 전략을 사용하는 경우 이 함수는 사용되지 않고, 
    # chunk_mmlu_multi_size 함수가 대신 호출됩니다.
    
    # 임시로 단일 사이즈 (M)으로 분할 로직을 남겨둡니다.
    wiki_splitter = RecursiveCharacterTextSplitter(
        chunk_size=MMLU_CHUNK_SIZE,
        chunk_overlap=MMLU_CHUNK_OVERLAP,
        separators=[ "\n\n", "\n", " ", "" ],
        length_function=len
    )
    splits = wiki_splitter.split_documents(documents)
    filtered_splits = filter_complex_metadata(splits)
    print(f"\n[Success✅] MMLU/Wiki documents split into {len(filtered_splits)} chunks (Single Size Fallback).")
    return filtered_splits