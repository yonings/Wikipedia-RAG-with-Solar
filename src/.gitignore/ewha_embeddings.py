# ewha_embeddings.py
from langchain_upstage import UpstageEmbeddings
from config import UPSTAGE_API_KEY, EMBEDDING_MODEL

def get_embeddings():
    return UpstageEmbeddings(
        api_key=UPSTAGE_API_KEY,
        model=EMBEDDING_MODEL
    )
