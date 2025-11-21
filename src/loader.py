# src/loader.py

import os
import re
import pandas as pd
import pdfplumber
from typing import List
import wikipediaapi
from google.colab import userdata
from langchain_core.documents import Document
from langchain_upstage import UpstageDocumentParseLoader # Layzer
from config import EWHA_PDF_PATH, EWHA_KEYWORDS_PATH, MMLU_KEYWORDS_PATH
from src.utils import detect_language

# API 키는 환경 변수에서 로드
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY


# load_keywords
def load_keywords(file_path: str = MMLU_KEYWORDS_PATH) -> List[str]:
    """keywords.txt 파일에서 키워드를 로드합니다."""    
    print("--------------------------------------------- Wikipedia Keyword Loading Start... ----------------------------------------------")


    with open(file_path, 'r', encoding='utf-8') as f:
        keywords = [line.strip() for line in f if line.strip()]

    print(f"Total {len(keywords)} keywords loaded.")
    print("\n[Success✅] Keyword Loading Complete.")
    return keywords


# load_wiki_documents
def load_wiki_documents(keywords: List[str]) -> List[Document]:
    """지정된 키워드로 위키피디아 문서를 로드합니다. 키워드 언어에 따라 ko/en 위키피디아를 사용합니다."""
    print("--------------------------------------------- Wikipedia Document Loading Start... ---------------------------------------------")

    original_keywords = len(keywords)
    unique_keywords = sorted(list(set(keywords)))
    print(f"- MMLU 목록 중복 제거: {original_keywords}개 -> {len(unique_keywords)}개\n")

    loaded_documents = []
    
    # 언어별 Wikipedia 객체를 미리 생성
    wiki_ko = wikipediaapi.Wikipedia(
        user_agent='NLP_Team_12_RAG',
        language='ko',
        extract_format=wikipediaapi.ExtractFormat.WIKI
    )
    wiki_en = wikipediaapi.Wikipedia(
        user_agent='NLP_Team_12_RAG',
        language='en',
        extract_format=wikipediaapi.ExtractFormat.WIKI
    )

    for keyword in unique_keywords:
        try:
            # 1. 키워드 언어 판별
            lang_code = detect_language(keyword)
            
            # 2. 판별된 언어에 맞는 Wikipedia 객체 선택
            if lang_code == 'ko':
                wiki_wiki = wiki_ko
            else:
                wiki_wiki = wiki_en
            
            # 3. 키워드 검색 및 페이지 로드
            print(f"- '{keyword}' (언어: {lang_code}) 로드 시도...")
            page = wiki_wiki.page(keyword)
            
            # 4. 페이지가 존재하는지 확인
            if page.exists():
                print(f"  -> [✅] '{keyword}' 페이지 로드 성공. (URL: {page.fullurl})")
                doc = Document(
                    page_content=page.text,
                    metadata={"source": page.fullurl,
                              "title": page.title,
                              "keyword_queried": keyword,
                              "language": lang_code # 추가된 메타데이터
                    }
                )
                loaded_documents.append(doc)

            else:
                print(f"  -> [❌] '{keyword}'에 해당하는 위키피디아 페이지를 찾을 수 없습니다. ({lang_code} Wikipedia)")

        except Exception as e:
            print(f"  -> [Error🚨]: Exception during loading '{keyword}': {e}")

    print(f"\n[Success✅] Document Loading Complete. Total {len(loaded_documents)} Wikipedia documents.")
    return loaded_documents


# load_regulations_documents
def load_regulations_documents(pdf_path: str = EWHA_PDF_PATH) -> List[Document]:
    """ewha.pdf 파일을 Layzer로 파싱합니다."""
    print(f"-------------------------------------------- PDF Document Loading Start... ---------------------------------------------------")

    if not os.path.exists(pdf_path):
        print(f"\n[Failure❌] PDF File not found at: {pdf_path}")
        return []

    try:
        # Use UpstageDocumentParseLoader (Layzer) for structural parsing
        layzer = UpstageDocumentParseLoader(
            api_key=UPSTAGE_API_KEY,
            file_path=pdf_path,
            output_format="text"
        )
        documents = layzer.load()

        # Ewha Domain Tagging
        for doc in documents:
            doc.metadata["domain_type"] = "Ewha"

        print(f"\n[Success✅] PDF Document Loading Complete. Total {len(documents)} pages.")
        return documents

    except Exception as e:
        print(f"[Error🚨] Error during PDF loading with Layzer: {e}")
        return []


import fitz  # PyMuPDF
from typing import List, Dict
# LangChain Document 객체를 임포트합니다.
from langchain_core.documents import Document 

# ------------------------------------------------
# 1. Fitz를 사용하여 LangChain Document 객체 로드 함수
# ------------------------------------------------
def load_regulations_documents_with_fitz(pdf_path: str) -> List[Document]:
    """
    Fitz(PyMuPDF)를 사용하여 PDF 파일의 내용을 'blocks' 형식으로 추출하고,
    이를 문자열로 변환하여 LangChain Document 객체 리스트로 반환합니다.
    """
    print(f"--- Document Loading Start (using Fitz 'blocks' format)... ---")

    documents: List[Document] = []

    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)

        for i in range(total_pages):
            page = doc.load_page(i)

            # **[핵심 수정] get_text("blocks")를 사용하여 구조화된 데이터 추출**
            # 형식: [x0, y0, x1, y1, 'content', block_no, block_type]
            blocks_data = page.get_text("blocks")

            # 추출된 블록 데이터를 하나의 문자열로 결합 (Flattening)
            page_content_parts = []
            for block in blocks_data:
                # 텍스트 블록(block_type=0)의 내용만 추출하여 추가
                # block[4]가 텍스트 내용입니다.
                if block[6] == 0:
                    # 텍스트를 정리하여 추가 (줄바꿈 문자로 구분)
                    page_content_parts.append(block[4].strip())

            # 페이지의 모든 텍스트 블록을 두 줄바꿈("\n\n")으로 연결
            page_content = "\n\n".join(page_content_parts)

            # 메타데이터 구성
            metadata = {
                "source": pdf_path,
                "page": i + 1,  # 1부터 시작하는 페이지 번호
                "domain_type": "Ewha"
            }

            # LangChain Document 객체 생성
            langchain_document = Document(
                page_content=page_content,
                metadata=metadata
            )
            documents.append(langchain_document)

        print(f"[Success✅] Total {len(documents)} pages loaded using 'blocks' format.")
        return documents

    except FileNotFoundError:
        print(f"[Failure❌] PDF File not found at: {pdf_path}")
        return []
    except Exception as e:
        print(f"[Error🚨] Error during PDF loading with Fitz: {e}")
        return []
    finally:
        if 'doc' in locals() and doc:
            doc.close()

def load_regulations_documents_with_pdfplumber(pdf_path: str) -> List[Document]:
    """
    pdfplumber를 사용하여 PDF 파일의 텍스트를 추출하고 LangChain Document 객체 리스트로 반환합니다.

    Args:
        pdf_path: 로드할 PDF 파일의 경로입니다.

    Returns:
        LangChain Document 객체의 리스트.
    """
    print(f"--- Document Loading Start (using pdfplumber)... ---")

    documents: List[Document] = []

    try:
        # **[핵심 수정] pdfplumber.open()을 사용하여 파일 열기**
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)

            for i, page in enumerate(pdf.pages):

                # pdfplumber는 기본적으로 텍스트 흐름을 보존하여 텍스트를 추출합니다.
                page_content = page.extract_text()

                # 텍스트가 추출되지 않았거나 공백인 경우 건너뜁니다.
                if not page_content or not page_content.strip():
                    continue

                # 메타데이터 구성
                metadata = {
                    "source": pdf_path,
                    "page": i + 1,  # 1부터 시작하는 페이지 번호
                    "domain_type": "Ewha"
                }

                # LangChain Document 객체 생성
                langchain_document = Document(
                    page_content=page_content.strip(), # 추출된 텍스트 정리 후 저장
                    metadata=metadata
                )
                documents.append(langchain_document)

        print(f"[Success✅] Total {len(documents)} pages loaded using pdfplumber.")
        return documents

    except FileNotFoundError:
        print(f"[Failure❌] PDF File not found at: {pdf_path}")
        return []
    except Exception as e:
        # pdfplumber는 파일 열기 단계에서 에러가 발생하면 여기서 처리됩니다.
        print(f"[Error🚨] Error during PDF loading with pdfplumber: {e}")
        return []



########## load_test_data ##########
def load_test_data(data_path: str) -> tuple[List[str], List[str]]:
    """테스트셋 CSV 파일을 로드하고 질문과 정답을 반환합니다."""
    data = pd.read_csv(data_path)
    questions = data['prompts'].tolist()
    answers = data['answers'].tolist()
    return questions, answers
