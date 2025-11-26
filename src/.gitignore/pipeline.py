# pipeline.py

from embeddings import load_embeddings
from vectorstore import load_vectorstore
from ewha_splitter import load_splitters
from retriever import load_retriever

def build_pipeline(db_path, top_k=4):
    embeddings = load_embeddings()
    vectorstore = load_vectorstore(db_path, embeddings)
    parent_splitter, child_splitter = load_splitters()
    retriever, docstore = load_retriever(vectorstore, parent_splitter, child_splitter, top_k)
    return retriever, vectorstore, docstore
