# ewha_splitters

from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_ewha_splitters():
    """Parent/Child splitter를 기본 설정으로 만들어 반환"""
    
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

    return parent_splitter, child_splitter
