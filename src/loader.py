# src/loader.py

import os
import glob
import requests
from bs4 import BeautifulSoup
import pandas as pd
from typing import List, Tuple
import wikipediaapi
from google.colab import userdata
from langchain_core.documents import Document
from langchain_upstage import UpstageDocumentParseLoader
from sec_edgar_downloader import Downloader
from datasets import load_dataset
import time

# config에서 경로 임포트
from config import (
    CASE_LAW_PATH, 
    SEC_DATA_PATH, 
    PHILOSOPHY_HF_DATASET
)

# API 키 설정
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY


# ============================================================================
# [기존 함수 복구] Basic Loaders (Keywords, TestData, Regulations, Wiki)
# ============================================================================

def load_keywords(file_path: str) -> List[str]:
    """키워드 파일을 로드하여 리스트로 반환합니다."""
    if not os.path.exists(file_path):
        print(f"⚠️ Warning: Keyword file not found at {file_path}")
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def load_test_data(file_path: str) -> Tuple[List[str], List[str]]:
    """테스트 데이터셋(CSV)을 로드하여 질문과 정답 리스트를 반환합니다."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Test data file not found at {file_path}")
    
    df = pd.read_csv(file_path)
    # 컬럼 이름이 'question', 'answer'라고 가정 (필요시 수정)
    questions = df['question'].tolist()
    answers = df['answer'].tolist()
    return questions, answers

def load_regulations_documents(file_path: str) -> List[Document]:
    """Ewha 규정집 PDF를 로드합니다."""
    if not os.path.exists(file_path):
        print(f"⚠️ Warning: Regulation file not found at {file_path}")
        return []
    
    print(f"Loading Regulations from: {file_path}")
    layzer = UpstageDocumentParseLoader(api_key=UPSTAGE_API_KEY, file_path=file_path, output_format="text")
    return layzer.load()

def load_wiki_documents(keywords: List[str], domain_tag: str) -> List[Document]:
    """위키피디아에서 키워드에 해당하는 문서를 로드합니다."""
    wiki = wikipediaapi.Wikipedia(user_agent='NLP_Team_12_RAG', language='en', extract_format=wikipediaapi.ExtractFormat.WIKI)
    docs = []
    print(f"\n--- [{domain_tag}] Loading Wikipedia Articles... ---")
    for k in keywords:
        page = wiki.page(k)
        if page.exists():
            docs.append(Document(page_content=page.text, metadata={"domain": domain_tag, "keyword": k}))
            print(f"  -> Loaded Wiki: {k}")
        else:
            print(f"  -> ⚠️ Wiki Page Not Found: {k}")
    return docs


# ============================================================================
# [새로운 함수] (1) Law: Case Law Scraper & Loader (static.case.law)
# ============================================================================
def download_and_load_case_law(reporters: List[str] = ['us', 'f2d', 'f3d', 'cal', 'ny'], limit_per_repo: int = 3) -> List[Document]:
    """
    Harvard Caselaw Access Project (static.case.law)에서 PDF를 다운로드하고 로드합니다.
    """
    print(f"\n--- [Law] Case Law Downloading & Loading ({reporters})... ---")
    
    if not os.path.exists(CASE_LAW_PATH):
        os.makedirs(CASE_LAW_PATH)

    base_url = "https://static.case.law"
    documents = []

    for repo in reporters:
        try:
            repo_url = f"{base_url}/{repo}/"
            print(f"  -> Accessing {repo_url} ...")
            
            resp = requests.get(repo_url)
            if resp.status_code != 200:
                print(f"  -> ⚠️ Failed to access {repo}: {resp.status_code}")
                continue
            
            soup = BeautifulSoup(resp.content, "html.parser")
            links = [a['href'] for a in soup.find_all('a') if a['href'].endswith('/')]
            
            download_count = 0
            for vol_link in sorted(links, reverse=True):
                if download_count >= limit_per_repo:
                    break
                
                vol_url = f"{repo_url}{vol_link}"
                vol_resp = requests.get(vol_url)
                vol_soup = BeautifulSoup(vol_resp.content, "html.parser")
                pdf_links = [a['href'] for a in vol_soup.find_all('a') if a['href'].endswith('.pdf')]
                
                for pdf_link in pdf_links:
                    if download_count >= limit_per_repo:
                        break
                        
                    pdf_url = f"{vol_url}{pdf_link}"
                    save_name = f"{repo}_{vol_link.strip('/')}_{pdf_link}"
                    save_path = os.path.join(CASE_LAW_PATH, save_name)
                    
                    if not os.path.exists(save_path):
                        print(f"    Downloading: {save_name}")
                        pdf_data = requests.get(pdf_url).content
                        with open(save_path, 'wb') as f:
                            f.write(pdf_data)
                        time.sleep(0.5)
                    
                    try:
                        layzer = UpstageDocumentParseLoader(api_key=UPSTAGE_API_KEY, file_path=save_path, output_format="text")
                        docs = layzer.load()
                        for d in docs:
                            d.metadata.update({"domain": "Law", "source": "CaseLaw", "reporter": repo})
                        documents.extend(docs)
                        download_count += 1
                    except Exception as e:
                        print(f"    ❌ Parsing Failed {save_name}: {e}")

        except Exception as e:
            print(f"  -> Error processing reporter {repo}: {e}")

    print(f"[Success✅] Loaded {len(documents)} Case Law documents.")
    return documents


# ============================================================================
# [새로운 함수] (2) & (3) Local PDF Loader (Law Regulations, Psychology)
# ============================================================================
def load_local_pdfs(folder_path: str, domain_tag: str) -> List[Document]:
    """지정된 폴더의 모든 PDF를 Layzer로 로드합니다."""
    print(f"\n--- [{domain_tag}] Loading PDFs from {folder_path}... ---")
    if not os.path.exists(folder_path):
        print(f"  -> ⚠️ Folder not found: {folder_path}")
        return []

    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    documents = []

    for pdf in pdf_files:
        try:
            layzer = UpstageDocumentParseLoader(api_key=UPSTAGE_API_KEY, file_path=pdf, output_format="text")
            docs = layzer.load()
            for d in docs:
                d.metadata.update({"domain": domain_tag, "source_file": os.path.basename(pdf)})
            documents.extend(docs)
            print(f"  -> Loaded: {os.path.basename(pdf)}")
        except Exception as e:
            print(f"  -> ❌ Failed {os.path.basename(pdf)}: {e}")

    return documents


# ============================================================================
# [새로운 함수] (4) Business: SEC EDGAR Downloader
# ============================================================================
def load_sec_filings(ticker: str, email: str = "nlp_student@ewha.ac.kr", company: str = "EwhaNLP") -> List[Document]:
    """애플(AAPL) 등의 10-K 보고서를 다운로드하고 로드합니다."""
    print(f"\n--- [Business] SEC 10-K Downloading ({ticker})... ---")
    try:
        if not os.path.exists(SEC_DATA_PATH):
            os.makedirs(SEC_DATA_PATH)
            
        dl = Downloader(company, email, SEC_DATA_PATH)
        dl.get("10-K", ticker, limit=1)

        pattern = os.path.join(SEC_DATA_PATH, "sec-edgar-filings", ticker, "10-K", "*", "*.txt")
        files = glob.glob(pattern)
        
        documents = []
        for fpath in files:
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()
                doc = Document(page_content=text, metadata={"domain": "Business", "source": "SEC", "ticker": ticker})
                documents.append(doc)
                print(f"  -> Loaded 10-K Text: {os.path.basename(fpath)}")
        
        return documents
    except Exception as e:
        print(f"  -> ❌ SEC Load Error: {e}")
        return []


# ============================================================================
# [새로운 함수] (5) Philosophy: HuggingFace Dataset
# ============================================================================
def load_philosophy_dataset(limit: int = 500) -> List[Document]: # limit 인자 추가 (1000 -> 500)
    """Stanford Encyclopedia of Philosophy 데이터셋을 로드합니다. (개수 제한 적용)"""
    print(f"\n--- [Philosophy] Loading HuggingFace Dataset ({PHILOSOPHY_HF_DATASET})... ---")
    try:
        # streaming=True로 설정하여 한꺼번에 메모리에 올리지 않고 하나씩 가져옴
        ds = load_dataset(PHILOSOPHY_HF_DATASET, split="train", streaming=True)
        documents = []
        
        count = 0
        for item in ds:
            if count >= limit: # 🚨 1000개 넘으면 중단
                break
                
            title = item.get('title', 'No Title')
            content = item.get('content', '') or item.get('text', '')
            
            if content:
                doc = Document(page_content=content, metadata={"domain": "Philosophy", "title": title, "source": "SEP"})
                documents.append(doc)
                count += 1
        
        print(f"  -> Loaded {len(documents)} articles from SEP (Limited for RAM safety).")
        return documents
    except Exception as e:
        print(f"  -> ❌ HF Dataset Error: {e}")
        return []

# ============================================================================
# [새로운 함수] (6) History: Wikipedia Loader
# ============================================================================
def load_history_from_wiki(keywords: List[str] = None) -> List[Document]:
    """역사 관련 키워드를 받아 위키피디아 내용을 가져옵니다."""
    print(f"\n--- [History] Loading Wikipedia Articles... ---")
    
    if not keywords:
        keywords = [
            "World War I", "World War II", "French Revolution", "Industrial Revolution", 
            "American Civil War", "Cold War", "Renaissance", "Roman Empire", 
            "Ancient Greece", "History of the United States", "History of South Korea"
        ]
    
    return load_wiki_documents(keywords, domain_tag="History")