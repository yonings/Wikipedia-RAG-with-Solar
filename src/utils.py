# utils.py

import re
from typing import List, Tuple

# --- Placeholder Classes for Type Hinting ---
# LangChain의 Document 및 RunnablePassthrough 클래스가 임포트되지 않았을 때 발생하는
# NameError를 방지하기 위해 더미 클래스를 정의합니다.
# 실제 환경에서는 langchain_core에서 이 클래스들을 임포트해야 합니다.

class Document:
    """Placeholder for LangChain's Document class."""
    def __init__(self, page_content: str, metadata: dict = None):
        self.page_content = page_content
        self.metadata = metadata if metadata is not None else {}

class RunnablePassthrough:
    """Placeholder for LangChain's RunnablePassthrough class."""
    pass
# ---------------------------------------------


def detect_language(keyword: str) -> str:
    """
    키워드가 한국어인지 영어인지 간단히 판별합니다.
    """
    # 키워드에 한글이 포함되어 있는지 확인
    if re.search(r'[가-힣]', keyword):
        return 'ko'
    return 'en'


def format_docs(docs: List[Document]) -> str:
    """Formats retrieved documents into a single string context."""
    # 검색된 청크들을 하나의 문맥 문자열로 결합합니다.
    return "\n\n---\n\n".join(doc.page_content for doc in docs)
