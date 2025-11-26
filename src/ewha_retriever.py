# retriever.py

from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_ewha_retriever(vectorstore, top_k=4):
    """
    Parent/Child Splitter + InMemoryStore + ParentDocumentRetriever
    전체를 한 번에 구성해서 반환하는 단일 함수
    """

    # -------------------------
    # Parent Splitter
    # -------------------------
    parent_splitter = RecursiveCharacterTextSplitter(
        separators=[
            r"(?=\s*제\d+조의?\d*\([가-힣\s·,]+\))",
            r"(?=\s*제\d+장)",
            "\n\n\n",
        ],
        chunk_size=1500,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=True,
    )

    # -------------------------
    # Child Splitter
    # -------------------------
    child_splitter = RecursiveCharacterTextSplitter(
        separators=[
            r"(?=\s*제\d+조의?\d*\([가-힣\s·,]+\))",
            r"(?=\s*부칙)",
            r"(?=\s*\[별표 \d+\])",
            r"(?=\s*\(서식 제\d+호\))",
            "\n\n",
        ],
        chunk_size=350,
        chunk_overlap=80,
        length_function=len,
        is_separator_regex=True,
    )

    # -------------------------
    # Docstore 생성
    # -------------------------
    docstore = InMemoryStore()

    # -------------------------
    # Parent-Child Retriever 구성
    # -------------------------
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        parent_splitter=parent_splitter,
        child_splitter=child_splitter,
        k=top_k,
    )

    return retriever, docstore
