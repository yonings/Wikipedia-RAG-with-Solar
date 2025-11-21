# src/loader.py

import os
import re
import pandas as pd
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


# load_wiki_documents (MMLU/Ewha Wiki용 로더 - 기존과 동일)
def load_wiki_documents(keywords: List[str], domain_tag: str = 'MMLU') -> List[Document]:
    """지정된 키워드로 위키피디아 문서를 로드합니다. 키워드 언어에 따라 ko/en 위키피디아를 사용합니다."""
    print(f"--------------------------------------------- Wikipedia Document Loading Start (Domain: {domain_tag})... ---------------------------------------------")

    original_keywords = len(keywords)
    unique_keywords = sorted(list(set(keywords)))
    print(f"- {domain_tag} 목록 중복 제거: {original_keywords}개 -> {len(unique_keywords)}개\n")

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
                print(f"  -> [✅] '{keyword}' 페이지 로드 성공. (URL: {page.fullurl})")
                doc = Document(
                    page_content=page.text,
                    metadata={"source": page.fullurl,
                              "title": page.title,
                              "keyword_queried": keyword,
                              "language": lang_code,
                              "domain_type": domain_tag 
                    }
                )
                loaded_documents.append(doc)

            else:
                print(f"  -> [❌] '{keyword}'에 해당하는 위키피디아 페이지를 찾을 수 없습니다. ({lang_code} Wikipedia)")

        except Exception as e:
            print(f"  -> [Error🚨]: Exception during loading '{keyword}': {e}")

    print(f"\n[Success✅] Document Loading Complete. Total {len(loaded_documents)} Wikipedia documents.")
    return loaded_documents


# load_regulations_documents (🚨 [수정] PDF 로딩에 집중)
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

########## load_test_data ##########
def load_test_data(data_path: str) -> tuple[List[str], List[str]]:
    """테스트셋 CSV 파일을 로드하고 질문과 정답을 반환합니다."""
    data = pd.read_csv(data_path)
    questions = data['prompts'].tolist()
    answers = data['answers'].tolist()
    return questions, answers