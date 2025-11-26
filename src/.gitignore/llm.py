# llm.py

from langchain_upstage import ChatUpstage
from config import UPSTAGE_API_KEY, SOLAR_MODEL

def load_llm():
    return ChatUpstage(
        api_key=UPSTAGE_API_KEY,
        model=SOLAR_MODEL,
        temperature=0,
        seed=42
    )
