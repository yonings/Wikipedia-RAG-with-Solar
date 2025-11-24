# src/loader.py

import os
import glob
import requests
from bs4 import BeautifulSoup
import pandas as pd
from typing import List, Tuple
import wikipediaapi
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

# API 키 설정 (colab userdata 사용 시)
try:
    from google.colab import userdata
    UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
except:
    UPSTAGE_API_KEY = os.environ.get('UPSTAGE_API_KEY')

os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY if UPSTAGE_API_KEY else ""


# ============================================================================
# [기존 함수 복구] Basic Loaders
# ============================================================================

def load_keywords(file_path: str) -> List[str]:
    if not os.path.exists(file_path):
        print(f"⚠️ Warning: Keyword file not found at {file_path}")
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def load_test_data(file_path: str) -> Tuple[List[str], List[str]]:
    # [수정된 부분] prompts/answers 와 question/answer 모두 지원
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Test data file not found at {file_path}")
    
    df = pd.read_csv(file_path)
    df.columns = [c.strip() for c in df.columns] # 공백 제거

    # 질문 컬럼 찾기
    if 'prompts' in df.columns:
        questions = df['prompts'].tolist()
    elif 'question' in df.columns:
        questions = df['question'].tolist()
    else:
        raise KeyError(f"CSV파일에서 질문 컬럼을 찾을 수 없습니다. 현재 컬럼: {df.columns.tolist()}")

    # 정답 컬럼 찾기
    if 'answers' in df.columns:
        answers = df['answers'].tolist()
    elif 'answer' in df.columns:
        answers = df['answer'].tolist()
    else:
        raise KeyError(f"CSV파일에서 정답 컬럼을 찾을 수 없습니다. 현재 컬럼: {df.columns.tolist()}")
        
    return questions, answers

def load_regulations_documents(file_path: str) -> List[Document]:
    if not os.path.exists(file_path):
        print(f"⚠️ Warning: Regulation file not found at {file_path}")
        return []
    print(f"Loading Regulations from: {file_path}")
    layzer = UpstageDocumentParseLoader(api_key=UPSTAGE_API_KEY, file_path=file_path, output_format="text")
    return layzer.load()

def load_wiki_documents(keywords: List[str], domain_tag: str) -> List[Document]:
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
# [새로운 함수들] Case Law, Local PDF, SEC, Philosophy, History
# ============================================================================
def download_and_load_case_law(reporters: List[str] = ['us', 'f2d', 'f3d', 'cal', 'ny'], limit_per_repo: int = 3) -> List[Document]:
    print(f"\n--- [Law] Case Law Downloading & Loading ({{reporters}})... ---")
    if not os.path.exists(CASE_LAW_PATH): os.makedirs(CASE_LAW_PATH)
    base_url = "https://static.case.law"
    documents = []
    
    for repo in reporters:
        try:
            repo_url = f"{base_url}/{repo}/"
            print(f"  -> Accessing {repo_url} ...")
            resp = requests.get(repo_url)
            if resp.status_code != 200: continue
            
            soup = BeautifulSoup(resp.content, "html.parser")
            links = [a['href'] for a in soup.find_all('a') if a['href'].endswith('/')]
            
            download_count = 0
            for vol_link in sorted(links, reverse=True):
                if download_count >= limit_per_repo: break
                vol_url = f"{repo_url}{vol_link}"
                vol_resp = requests.get(vol_url)
                vol_soup = BeautifulSoup(vol_resp.content, "html.parser")
                pdf_links = [a['href'] for a in vol_soup.find_all('a') if a['href'].endswith('.pdf')]
                
                for pdf_link in pdf_links:
                    if download_count >= limit_per_repo: break
                    pdf_url = f"{vol_url}{pdf_link}"
                    save_name = f"{repo}_{vol_link.strip('/')}_{pdf_link}"
                    save_path = os.path.join(CASE_LAW_PATH, save_name)
                    
                    if not os.path.exists(save_path):
                        print(f"    Downloading: {save_name}")
                        with open(save_path, 'wb') as f: f.write(requests.get(pdf_url).content)
                        time.sleep(0.5)
                    
                    try:
                        layzer = UpstageDocumentParseLoader(api_key=UPSTAGE_API_KEY, file_path=save_path, output_format="text")
                        docs = layzer.load()
                        for d in docs: d.metadata.update({"domain": "Law", "source": "CaseLaw", "reporter": repo})
                        documents.extend(docs)
                        download_count += 1
                    except Exception as e: print(f"    ❌ Parsing Failed: {e}")
        except Exception as e: print(f"  -> Error: {e}")
    return documents

def load_local_pdfs(folder_path: str, domain_tag: str) -> List[Document]:
    print(f"\n--- [{domain_tag}] Loading PDFs from {folder_path}... ---")
    if not os.path.exists(folder_path): return []
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    documents = []
    for pdf in pdf_files:
        try:
            layzer = UpstageDocumentParseLoader(api_key=UPSTAGE_API_KEY, file_path=pdf, output_format="text")
            docs = layzer.load()
            for d in docs: d.metadata.update({"domain": domain_tag, "source_file": os.path.basename(pdf)})
            documents.extend(docs)
            print(f"  -> Loaded: {os.path.basename(pdf)}")
        except Exception as e: print(f"  -> ❌ Failed: {e}")
    return documents

def load_sec_filings(ticker: str, email: str, company: str) -> List[Document]:
    # (생략 가능하나 에러 방지용 빈 함수 혹은 구현 유지)
    return []

def load_philosophy_dataset(limit: int = 500) -> List[Document]:
    print(f"\n--- [Philosophy] Loading HuggingFace Dataset... ---")
    try:
        ds = load_dataset(PHILOSOPHY_HF_DATASET, split="train", streaming=True)
        documents = []
        count = 0
        for item in ds:
            if count >= limit: break
            content = item.get('content', '') or item.get('text', '')
            if content:
                documents.append(Document(page_content=content, metadata={"domain": "Philosophy"}))
                count += 1
        print(f"  -> Loaded {len(documents)} articles.")
        return documents
    except Exception as e:
        print(f"  -> ❌ Error: {e}")
        return []

def load_history_from_wiki(keywords: List[str] = None) -> List[Document]:
    if not keywords: keywords = ["World War II", "Industrial Revolution", "Cold War"]
    return load_wiki_documents(keywords, domain_tag="History")
