# ewha_processor.py

"""
이화여자대학교 학칙 PDF를 로드하여 LangChain Document 리스트로 변환하는 모듈.

[주요 기능]
- PDF 페이지를 순차적으로 읽어 텍스트 추출
- 필요시 학칙 문서 특유의 헤더/푸터 제거
- 각 페이지를 Document 형태로 래핑하여 RAG 시스템에 사용 가능하도록 변환
"""

from typing import List
from langchain_core.documents import Document
import fitz
import re


def process_ewha_pdf(pdf_path: str) -> List[Document]:
    """
    이화여자대학교 학칙(PDF)을 읽어 Document 리스트를 생성합니다.
    
    Parameters
    ----------
    pdf_path : str
        학칙 PDF 파일 경로

    Returns
    -------
    List[Document]
        페이지 단위로 생성된 LangChain Document 리스트
    """

    print(f"[1] Starting Ewha Regulations PDF Load")
    print(f"    - Target file: {pdf_path}")

    documents = []

    try:
        # ----------------------------------------------------------
        # (A) PDF 파일 열기
        # ----------------------------------------------------------
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        print(f"[2] PDF opened successfully → Total pages: {total_pages}")

        # ----------------------------------------------------------
        # (B) 페이지 단위 텍스트 처리
        # ----------------------------------------------------------
        for page_idx in range(total_pages):
            page = doc.load_page(page_idx)
            raw_text = page.get_text("text").strip()

            # 공백 페이지는 스킵
            if not raw_text:
                print(f"    - Skipped empty page {page_idx + 1}")
                continue

            # ------------------------------------------------------
            # (C) 불필요한 헤더/푸터 제거
            # ------------------------------------------------------
            cleaned_text = raw_text
            cleaned_text = re.sub(r"이화여자대학교 학칙.*", "", cleaned_text)
            cleaned_text = re.sub(r"^2 - 2 - \d+$", "", cleaned_text, flags=re.MULTILINE)

            # ------------------------------------------------------
            # (D) Document 생성
            # ------------------------------------------------------
            metadata = {
                "source": pdf_path,
                "page": page_idx + 1,
                "domain_type": "Ewha",
            }

            documents.append(Document(page_content=cleaned_text, metadata=metadata))

        print(f"[3] Completed PDF to Document conversion")
        print(f"    - Total valid pages loaded: {len(documents)}")

        return documents

    except Exception as e:
        print(f"[Error❌] Failed to load Ewha regulations PDF")
        print(f"    - Reason: {e}")
        return []
