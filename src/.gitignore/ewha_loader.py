# ewha_loader.py
from typing import List
from langchain_core.documents import Document
import fitz
import re

# load_regulations_documents
def load_regulations_documents(pdf_path: str) -> List[Document]:
    print(f"--- Loading PDF with plain text mode ---")

    documents = []

    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)

        for i in range(total_pages):
            page = doc.load_page(i)

            page_text = page.get_text("text").strip()
            if not page_text:
                continue

            # 필요시 헤더/푸터 제거 (원래 패턴 유지)
            page_text = re.sub(r"이화여자대학교 학칙.*", "", page_text)
            page_text = re.sub(r"^2 - 2 - \d+$", "", page_text, flags=re.MULTILINE)

            metadata = {
                "source": pdf_path,
                "page": i + 1,
                "domain_type": "Ewha"
            }

            documents.append(Document(page_content=page_text, metadata=metadata))

        print(f"[Success✅] Loaded {len(documents)} pages using full text mode.")
        return documents

    except Exception as e:
        print(f"[Error] {e}")
        return []
