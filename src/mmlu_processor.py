# src/mmlu_processor.py
'''
MMLU 도메인용 문서 전처리 & 벡터스토어 적재 파이프라인 모듈.

이 모듈은 문서들을 로드한 뒤,
- Chunk Size 400 (Small)
- Chunk Size 1800 (Large)
두 가지 크기로 나누어 각각의 벡터스토어에 저장합니다.
'''

import gc
from typing import Callable, Any, List, Dict
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.utils import filter_complex_metadata

# Config 값 가져오기 (직접 사용하거나 인자로 대체 가능)
from config import (
    MMLU_CHUNK_SIZE_SMALL, MMLU_CHUNK_OVERLAP_SMALL,
    MMLU_CHUNK_SIZE_LARGE, MMLU_CHUNK_OVERLAP_LARGE
)

def process_domain_and_save(
    domain_name: str,
    vectorstores: Dict[str, Any],
    loader_func: Callable[..., List[Document]],
    *args,
    **kwargs
) -> None:
    """
    특정 도메인의 데이터를 로드하고, 400/1800 크기로 청킹하여 벡터스토어에 저장합니다.
    
    domain_name : str
        로그 표시용 도메인 이름
    vectorstores : Dict[str, Chroma]
        {'400': vs_400, '1800': vs_1800} 형태의 벡터스토어 딕셔너리
    loader_func : Callable
        src.loader에 있는 로더 함수
    """
    
    print(f"\n🚀 [Processing] Domain: {domain_name} ...")

    # 1. 문서 로드
    try:
        docs = loader_func(*args, **kwargs)
        if not docs:
            print(f"  -> ⚠️ No documents found for {domain_name}. Skipping.")
            return
    except Exception as e:
        print(f"  -> ❌ Error loading {domain_name}: {e}")
        return

    print(f"  -> Loaded {len(docs)} docs. Starting Chunking & Indexing...")

    # 내부 헬퍼: 배치 단위 저장 (메모리 보호)
    def _add_in_batches(vs, chunks, batch_size=4000):
        total = len(chunks)
        for i in range(0, total, batch_size):
            batch = chunks[i : i + batch_size]
            vs.add_documents(batch)
            print(f"      -> Indexed batch {i+1}~{min(i+batch_size, total)}/{total}")

    # 2. Chunking & Saving (Size 400)
    if '400' in vectorstores:
        print(f"    [Chunking 400] Size={MMLU_CHUNK_SIZE_SMALL}, Overlap={MMLU_CHUNK_OVERLAP_SMALL}")
        splitter_400 = RecursiveCharacterTextSplitter(
            chunk_size=MMLU_CHUNK_SIZE_SMALL, 
            chunk_overlap=MMLU_CHUNK_OVERLAP_SMALL, 
            separators=["\n\n", "\n", ".", " ", ""], 
            length_function=len
        )
        chunks_400 = splitter_400.split_documents(docs)
        chunks_400 = filter_complex_metadata(chunks_400)
        
        if chunks_400:
            print(f"      -> Created {len(chunks_400)} small chunks.")
            _add_in_batches(vectorstores['400'], chunks_400)
        
        del chunks_400, splitter_400
        gc.collect()

    # 3. Chunking & Saving (Size 1800)
    if '1800' in vectorstores:
        print(f"    [Chunking 1800] Size={MMLU_CHUNK_SIZE_LARGE}, Overlap={MMLU_CHUNK_OVERLAP_LARGE}")
        splitter_1800 = RecursiveCharacterTextSplitter(
            chunk_size=MMLU_CHUNK_SIZE_LARGE, 
            chunk_overlap=MMLU_CHUNK_OVERLAP_LARGE, 
            separators=["\n\n", "\n", ".", " ", ""], 
            length_function=len
        )
        chunks_1800 = splitter_1800.split_documents(docs)
        chunks_1800 = filter_complex_metadata(chunks_1800)

        if chunks_1800:
            print(f"      -> Created {len(chunks_1800)} large chunks.")
            _add_in_batches(vectorstores['1800'], chunks_1800)
            
        del chunks_1800, splitter_1800
        gc.collect()

    # 원본 문서 메모리 해제
    del docs
    gc.collect()
    print(f"✅ {domain_name} Processed & Memory Cleared.")