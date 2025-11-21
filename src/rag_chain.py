# src/rag_chain.py

import re
import os
from typing import List, Tuple
from operator import itemgetter
from langchain_core.vectorstores import VectorStore
from langchain_core.runnables import RunnablePassthrough
from langchain_upstage import ChatUpstage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from google.colab import userdata
from langchain_core.output_parsers import StrOutputParser
from config import SOLAR_MODEL, EWHA_TOP_K, MMLU_TOP_K 
from src.utils import format_docs, detect_language

# API 키는 환경 변수에서 로드
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY

# -----------------------------------------------------------------------
# 🧠 [Phase 1] Domain Persona & System Instructions
# -----------------------------------------------------------------------
def get_system_instruction(domain: str) -> str:
    """도메인에 따라 최적화된 시스템 프롬프트(페르소나)를 반환합니다."""
    
    base_instruction = """
    You are an Expert Fact Checker AI. Your only source of truth is the 'Context'.

    [CRITICAL RULES]
    1. Treat the 'Context' as an infallible, certified, and error-free document.
    2. ABSOLUTELY DO NOT use any outside knowledge. If the answer is not in the Context, you must state it.
    3. Pay close attention to all structured data, including tables, lists, and numbers.
    """
    
    if domain == "Ewha":
        # 이화여대 규정 도메인: 엄격한 법률/규정 준수 페르소나
        persona = """
        [ROLE]: You are a strict University Administrator specializing in Academic Regulations.
        Your task is to verify student inquiries against the official school regulations.
        Be precise with numbers (credits, days, quotas) and strict with conditions (must vs may).
        """
    else: # MMLU
        # MMLU 상식/추론 도메인: 논리적 분석가 페르소나
        persona = """
        [ROLE]: You are a distinguished Professor specializing in Logic, History, and Science.
        Your task is to analyze complex questions and derive the correct answer using only the provided text excerpts.
        Focus on causal relationships, definitions, and historical context.
        """

    cot_instruction = """
    [REASONING INSTRUCTION] (Two-pass Reasoning)
    - Before outputting the final answer, you must perform a logical verification process inside a <THOUGHT>...</THOUGHT> XML tag.
    - Step 1: Analyze the Question and identify key terms.
    - Step 2: For EACH option (A, B, C...), search the Context for evidence.
    - Step 3: Assign a 'Support Score' (0-10) to each option based ONLY on the Context.
    - Step 4: Select the option with the highest score. If no option is supported, select "The information is not present".
    """

    formatting_rule = """
    [FINAL ANSWER FORMATTING RULE]
    1. If the answer is present, format as: [ANSWER]: (X) Full text of the option
    2. If NOT present, format as: [ANSWER]: The information is not present in the context.
    3. CRITICAL: Output ONLY the <THOUGHT> tag followed by the FINAL ANSWER.
    """
    
    return base_instruction + persona + cot_instruction + formatting_rule


# -----------------------------------------------------------------------
# 🔍 [Phase 1] Query Rewriting (Optional Simple Version)
# -----------------------------------------------------------------------
def rewrite_query(question: str, llm: ChatUpstage) -> str:
    """(선택사항) 질문을 검색에 최적화된 형태로 재작성합니다."""
    # 이 기능은 검색 품질을 높이지만 실행 속도를 늦출 수 있으므로 간단하게 구현합니다.
    # 지금은 원본 질문을 그대로 사용하되, 필요시 이 함수를 활성화할 수 있습니다.
    return question 


# -----------------------------------------------------------------------
# ⛓️ Create RAG Chain
# -----------------------------------------------------------------------
def create_rag_chain(vectorstore: VectorStore, k_value: int, domain: str) -> RunnablePassthrough:
    """Builds the RAG Chain using Solar LLM and the specified Vector Store."""
    print(f"-------------------- RAG Chain Setup ({domain}) --------------------")

    # 1. Retriever Configuration
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k_value} 
    )
    print(f"- Retriever configured. Searching top {k_value} chunks.")

    # 2. LLM Definition
    llm = ChatUpstage(
        api_key=UPSTAGE_API_KEY,
        model=SOLAR_MODEL,
        temperature=0, 
        seed=42
    )
    print(f"- Upstage Solar LLM ({llm.model_name}) initialized.")
    
    # 3. Prompt Template (도메인별 페르소나 주입)
    system_prompt_text = get_system_instruction(domain)
    
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt_text),
            ("human", """
            Question: {question} 
            Context: {context}
            """)
        ]
    )
    print(f"- ChatPromptTemplate initialized with '{domain}' Persona and CoT.")

    # 4. RAG Chain Pipeline (LCEL)
    rag_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs,
            "question": itemgetter("question")
        }
        | prompt_template 
        | llm
        | StrOutputParser() 
    )

    print(f"[Success✅] {domain} RAG Chain built successfully.\n")
    return rag_chain


# -----------------------------------------------------------------------
# 🚦 Router
# -----------------------------------------------------------------------
def get_rag_chain_for_question(question: str, ewha_vs: VectorStore | None, mmlu_vs: VectorStore | None) -> Tuple[RunnablePassthrough | None, str]:
    """
    질문에 따라 RAG Chain을 선택하고 해당 체인과 출처 코드를 반환합니다.
    """

    # 1. 언어 판별
    lang_code = detect_language(question)

    if lang_code == 'ko' and ewha_vs:
        # 한국어 질문 -> 이화 규정 RAG
        print(f"  -> [Ewha/Korean] RAG Chain 선택. (언어: {lang_code})")
        # 🚨 [수정] domain 인자("Ewha")를 추가로 전달합니다.
        return create_rag_chain(ewha_vs, k_value=EWHA_TOP_K, domain="Ewha"), "Ewha" 
        
    elif mmlu_vs:
        # 영어 질문 (lang_code == 'en' 일 때) 또는 한국어지만 이화 DB가 없을 경우 -> MMLU RAG로 대체
        print(f"  -> [MMLU/English] RAG Chain 선택. (언어: {lang_code})")
        # 🚨 [수정] domain 인자("MMLU")를 추가로 전달합니다.
        return create_rag_chain(mmlu_vs, k_value=MMLU_TOP_K, domain="MMLU"), "MMLU" 
        
    else:
        # 두 DB 모두 없을 경우
        print("   -> ❌ 사용 가능한 Vector Store가 없습니다.")
        return None, "None"