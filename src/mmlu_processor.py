# mmlu_processor.py
"""
MMLU 도메인용 문서 전처리 & 벡터스토어 적재 파이프라인 모듈.

이 모듈은 여러 도메인(Wiki, Regulations, Philosophy, History 등)의 원본 문서들을
- 로더 함수(loader_func)를 통해 불러오고,
- 서로 다른 크기의 청크(800 / 2000)로 나눈 뒤,
- 두 개의 Chroma 벡터스토어(vs_800, vs_2000)에 저장하는 역할을 한다.

[역할 정리]
- 이 모듈은 "문서 → 청킹 → 벡터스토어 add" 전용.
- 실제 문서 로드는 `src.loader` 모듈의 함수들이 담당한다.
- 이 모듈은 로더 함수를 인자로 받아 공통 파이프라인을 반복 실행한다.

[사용 예시 (노트북 또는 main 스크립트)]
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
    from src.config import (
        LOCAL_PATH_800,
        LOCAL_PATH_2000,
        MMLU_KEYWORDS,
        LAW_REGULATIONS_PATH,
    )

    # 1. 벡터스토어 생성
    vs_800 = create_vectorstore(LOCAL_PATH_800, embeddings)
    vs_2000 = create_vectorstore(LOCAL_PATH_2000, embeddings)

    # 2. 전역 벡터스토어 초기화
    init_mmlu_vectorstores(vs_800, vs_2000)

    # 3. 도메인별 문서 적재
    process_domain_and_save("Wiki_Base",   load_wiki_documents,      MMLU_KEYWORDS, "Wiki_Base")
    process_domain_and_save("Regulations", load_local_pdfs,          LAW_REGULATIONS_PATH, "Regulations")
    process_domain_and_save("Philosophy",  load_philosophy_dataset,  limit=200)
    process_domain_and_save("History",     load_history_from_wiki,   ["World War II", "Industrial Revolution", "Cold War"])
"""

import gc
from typing import Callable, Any, List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document  # 타입 힌트용 (필수는 아님)

# =============================================================================
# 0. 전역 벡터스토어 핸들 (init_mmlu_vectorstores에서 설정)
# =============================================================================

vs_800 = None   # chunk_size=800 용 벡터스토어
vs_2000 = None  # chunk_size=2000 용 벡터스토어


# =============================================================================
# 1. 벡터스토어 초기화 함수
# =============================================================================

def init_mmlu_vectorstores(vs800: Any, vs2000: Any) -> None:
    """
    전역 MMLU 벡터스토어(vs_800, vs_2000)를 설정합니다.

    이 함수는 노트북 / 실행 스크립트에서 Chroma 인스턴스를 생성한 뒤
    반드시 한 번 호출해야 합니다.

    Parameters
    ----------
    vs800 : Any
        chunk_size=800 설정을 사용하는 Chroma 벡터스토어 인스턴스.
    vs2000 : Any
        chunk_size=2000 설정을 사용하는 Chroma 벡터스토어 인스턴스.
    """
    global vs_800, vs_2000
    vs_800 = vs800
    vs_2000 = vs2000

    print("🔧 [init_mmlu_vectorstores] VectorStores initialized:")
    print("    - vs_800  (for chunk_size=800)")
    print("    - vs_2000 (for chunk_size=2000)")


# =============================================================================
# 2. 메타데이터 필터링 유틸리티 (선택적으로 사용)
# =============================================================================

# utils 모듈에 filter_complex_metadata가 정의되어 있다면 사용하고,
# 없으면 '그대로 반환'하는 더미 함수를 사용한다.
try:
    from src.utils import filter_complex_metadata  # type: ignore
except ImportError:
    def filter_complex_metadata(docs: List[Document]) -> List[Document]:
        """
        복잡한 메타데이터 구조를 정리하는 함수가 없다면,
        이 더미 구현은 입력을 그대로 반환합니다.
        """
        return docs


# =============================================================================
# 3. 공통 배치 저장 헬퍼
# =============================================================================

def _add_documents_in_batches(vectorstore: Any,
                              chunks: List[Document],
                              batch_size: int = 4000) -> None:
    """
    많은 수의 문서를 Chroma 벡터스토어에 배치 단위로 저장하는 헬퍼 함수.

    Parameters
    ----------
    vectorstore : Any
        `add_documents` 메서드를 가진 벡터스토어 객체 (예: Chroma).
    chunks : List[Document]
        저장할 문서(청크) 리스트.
    batch_size : int, default 4000
        한 번에 저장할 문서 개수.
    """
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start:start + batch_size]
        vectorstore.add_documents(batch)
        end = min(start + batch_size, total)
        print(f"      -> Indexed batch {start + 1} ~ {end} / {total}")


# =============================================================================
# 4. 메인 파이프라인 함수
# =============================================================================

def process_domain_and_save(domain_name: str,
                            loader_func: Callable[..., Any],
                            *args,
                            **kwargs) -> None:
    """
    하나의 도메인에 대해 다음 과정을 수행하는 공통 파이프라인 함수:

    1) loader_func(*args, **kwargs) 를 사용해 문서를 로드한다.
    2) 로드된 문서를 기준으로
        - chunk_size=800 청크를 생성해 vs_800에 저장
        - chunk_size=2000 청크를 생성해 vs_2000에 저장
    3) 중간에 생성된 큰 리스트들은 즉시 삭제하고 GC를 호출하여 메모리를 관리한다.

    Parameters
    ----------
    domain_name : str
        처리 중인 도메인의 이름 (로그 출력용).
        예: "Wiki_Base", "Regulations", "Philosophy", "History"
    loader_func : Callable[..., Any]
        문서를 로드하는 함수. 반환값은 List[Document] 형태를 기대한다.
        예: load_wiki_documents, load_local_pdfs 등.
    *args, **kwargs :
        loader_func에 전달할 추가 인자.

    Notes
    -----
    - 이 함수는 전역 변수 vs_800, vs_2000이 초기화되어 있다고 가정합니다.
      따라서 반드시 먼저 `init_mmlu_vectorstores(vs_800, vs_2000)`를 호출해야 합니다.
    """
    global vs_800, vs_2000

    # 벡터스토어 초기화 여부 확인
    if vs_800 is None or vs_2000 is None:
        raise ValueError(
            "❌ [process_domain_and_save] VectorStores are not initialized.\n"
            "   Call init_mmlu_vectorstores(vs_800, vs_2000) before using this function."
        )

    print("\n" + "=" * 80)
    print(f"🚀 [process_domain_and_save] Domain: {domain_name}")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 1. Load documents
    # -------------------------------------------------------------------------
    try:
        docs = loader_func(*args, **kwargs)
    except Exception as e:
        print(f"  ❌ Error while loading documents for domain '{domain_name}': {e}")
        return

    if not docs:
        print(f"  ⚠️ No documents loaded for domain '{domain_name}'. Skipping.")
        return

    print(f"  ✅ Loaded {len(docs)} raw documents for domain '{domain_name}'.")
    print("  -> Starting chunking and indexing into vectorstores...")

    # -------------------------------------------------------------------------
    # 2. Chunking & Saving (chunk_size = 800)
    # -------------------------------------------------------------------------
    print("  🧩 [800] Splitting documents into smaller chunks...")

    splitter_800 = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )

    chunks_800: List[Document] = splitter_800.split_documents(docs)
    chunks_800 = filter_complex_metadata(chunks_800)

    if chunks_800:
        print(f"    -> {len(chunks_800)} chunks generated for vs_800.")
        print("    -> Adding chunks to vs_800...")
        _add_documents_in_batches(vs_800, chunks_800, batch_size=4000)
    else:
        print("    ⚠️ No chunks generated for vs_800.")

    # 메모리 정리
    del chunks_800, splitter_800
    gc.collect()

    # -------------------------------------------------------------------------
    # 3. Chunking & Saving (chunk_size = 2000)
    # -------------------------------------------------------------------------
    print("  🧩 [2000] Splitting documents into larger chunks...")

    splitter_2000 = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=300,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )

    chunks_2000: List[Document] = splitter_2000.split_documents(docs)
    chunks_2000 = filter_complex_metadata(chunks_2000)

    if chunks_2000:
        print(f"    -> {len(chunks_2000)} chunks generated for vs_2000.")
        print("    -> Adding chunks to vs_2000...")
        _add_documents_in_batches(vs_2000, chunks_2000, batch_size=4000)
    else:
        print("    ⚠️ No chunks generated for vs_2000.")

    # 메모리 정리
    del chunks_2000, splitter_2000
    gc.collect()

    # -------------------------------------------------------------------------
    # 4. Cleanup original docs
    # -------------------------------------------------------------------------
    del docs
    gc.collect()

    print(f"✅ [process_domain_and_save] Domain '{domain_name}' processed successfully.")
