# src/rag_chain.py

import re
import os
from typing import List, Tuple
from operator import itemgetter
# Pydantic을 사용하지 않는 대신, CoT 로직을 포함하여 논리력을 강화합니다.
from langchain_core.vectorstores import VectorStore
from langchain_core.runnables import RunnablePassthrough
from langchain_upstage import ChatUpstage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from google.colab import userdata
from langchain_core.output_parsers import StrOutputParser
# 🚨 [수정 1] config.py에서 분리된 TOP_K 값을 가져옵니다.
from config import SOLAR_MODEL, EWHA_TOP_K, MMLU_TOP_K 
from src.utils import format_docs, detect_language

# API 키는 환경 변수에서 로드
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY

# 🚨 [수정 2] create_rag_chain 함수가 k_value 인자를 받도록 수정
def create_rag_chain(vectorstore: VectorStore, k_value: int) -> RunnablePassthrough:
    """Builds the RAG Chain using Solar LLM and the specified Vector Store."""
    print("--------------------------------------------- RAG Chain Setup Start... ----------------------------------------------------------")

    # 1. Retriever Configuration
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        # 🚨 [수정 3] 전달받은 k_value를 사용
        search_kwargs={"k": k_value} 
    )
    print(f"- Retriever configured. Searching top {k_value} chunks.")

    # 2. LLM Definition (이하 동일)
    llm = ChatUpstage(
        api_key=UPSTAGE_API_KEY,
        model=SOLAR_MODEL,
        temperature=0, 
        seed=42
    )
    print(f"- Upstage Solar LLM ({llm.model_name}) initialized.")

    # 3. Prompt Template (CoT 로직 반영)
    SYSTEM_INSTRUCTIONS ="""
    You are an Expert Fact Checker AI. Your only source of truth is the 'Context'.

    [CRITICAL RULE]
    1. Treat the 'Context' as an infallible, certified, official, and error-free document.
    2. You must not, under any circumstances, question its accuracy or completeness.
    3. Pay close attention to all structured data, including tables, lists, and numerical mappings within the context.

    [REASONING INSTRUCTION] (🚨 [수정] 논리 오류 해결용 CoT 추가)
    - Before outputting the final answer, you must perform a logical verification process inside a <THOUGHT>...</THOUGHT> XML tag.
    - Your thinking must include: 1) Verification of the facts for each option, and 2) Logical calculation or step-by-step deduction if necessary.
    
    [FINAL ANSWER FORMATTING RULE]
    1. If the answer is present in the Context and is one of the multiple-choice options (A) through (J), your FINAL ANSWER must be in the format:

    [ANSWER]: (X) Full text of the option

    2. If the answer is not present in the Context, your FINAL ANSWER must be:

    [ANSWER]: The information is not present in the context.

    3. CRITICAL: Output ONLY the <THOUGHT> tag followed by the FINAL ANSWER format. Do not output any additional text, introduction, or reasoning outside of the required tags.
    """

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_INSTRUCTIONS),
            ("human", """
            Question: {question} 
            Context: {context}
            """)
        ]
    )
    print("- ChatPromptTemplate initialized with Expert Fact Checker role and CoT enabled.")

    # 4. RAG Chain Pipeline (LCEL)
    rag_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs,
            "question": itemgetter("question")
        }
        | prompt_template 
        | llm
        | StrOutputParser() # CoT를 강제했으므로, 일단 StrOutputParser로 전체 응답을 받습니다.
    )

    print("\n[Success✅] RAG Chain built successfully.")
    return rag_chain

# Router : 어떤 DB를 사용할지 결정하는 자동 분류기 
def get_rag_chain_for_question(question: str, ewha_vs: VectorStore | None, mmlu_vs: VectorStore | None) -> Tuple[RunnablePassthrough | None, str]:
    """
    질문에 따라 RAG Chain을 선택하고 해당 체인과 출처 코드를 반환합니다.
    """

    # 1. 언어 판별
    lang_code = detect_language(question)

    if lang_code == 'ko' and ewha_vs:
        # 한국어 질문 -> 이화 규정 RAG
        print(f"  -> [Ewha/Korean] RAG Chain 선택. (언어: {lang_code})")
        # 🚨 [수정 4] EWHA_TOP_K 값을 인자로 전달
        return create_rag_chain(ewha_vs, k_value=EWHA_TOP_K), "Ewha" 
    elif mmlu_vs:
        # 영어 질문 (lang_code == 'en' 일 때) 또는 한국어지만 이화 DB가 없을 경우 -> MMLU RAG로 대체
        print(f"  -> [MMLU/English] RAG Chain 선택. (언어: {lang_code})")
        # 🚨 [수정 5] MMLU_TOP_K 값을 인자로 전달
        return create_rag_chain(mmlu_vs, k_value=MMLU_TOP_K), "MMLU" 
    else:
        # 두 DB 모두 없을 경우
        print("   -> ❌ 사용 가능한 Vector Store가 없습니다.")
        return None, "None"