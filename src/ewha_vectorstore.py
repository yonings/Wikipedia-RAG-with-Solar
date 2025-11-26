# ewha_vectorstore.py

import os
import shutil
from langchain_chroma import Chroma

def create_vectorstore(db_path, embeddings):
    """
    Create and initialize a Chroma vectorstore for document embeddings.

    Parameters
    ----------
    db_path : str
        Directory path where the Chroma vectorstore will be stored.
    embeddings : Embeddings
        Embedding model or embedding function used by Chroma.

    Returns
    -------
    Chroma
        A new Chroma vectorstore instance.

    Notes
    -----
    If a vectorstore already exists at 'db_path', it will be deleted and replaced with a new one. 
    This ensures a clean initialization during each run of the pipeline.
    """
    if os.path.exists(db_path):
        print(f"⚠️ Existing vectorstore found at '{db_path}'. Removing...")
        shutil.rmtree(db_path)
        print("✅ Removal complete.")

    return Chroma(
        embedding_function=embeddings,
        persist_directory=db_path
    )

