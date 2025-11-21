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
from langchain_core.output_parsers import StrOutputParser # LLM 출력을 문자열로 파싱
from config import SOLAR_MODEL, TOP_K
from src.utils import format_docs, detect_language

# API 키는 환경 변수에서 로드
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY

# create_rag_chain
def create_rag_chain(vectorstore: VectorStore) -> RunnablePassthrough:
    """Builds the RAG Chain using Solar LLM and the specified Vector Store."""
    print("--------------------------------------------- RAG Chain Setup Start... ----------------------------------------------------------")

    # 1. Retriever Configuration
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )
    print(f"- Retriever configured. Searching top {TOP_K} chunks.")

    # 2. LLM Definition
    llm = ChatUpstage(
        api_key=UPSTAGE_API_KEY,
        model=SOLAR_MODEL,
        temperature=0,
        seed=42
    )
    print(f"- Upstage Solar LLM ({llm.model_name}) initialized.")

    # 3. Prompt Template
    # SYSTEM_INSTRUCTIONS ="""
    # You are an Expert Fact Checker AI. Your only source of truth is the 'Context'.

    # [CRITICAL RULE]
    # 1. Treat the 'Context' as an infallible, certified, official, and error-free legal document.
    # 2. You must not, under any circumstances, question its accuracy or completeness.
    # 3. Pay close attention to all structured data, including tables, lists, and numerical mappings within the context.

    # [FINAL ANSWER FORMATTING RULE]
    # 1. If the answer is present in the Context and is one of the multiple-choice options (A) through (J), your FINAL ANSWER must be in the format:

    # [ANSWER]: (X) Full text of the option

    # Where 'X' is the letter (A, B, C, D, E, F, G, H, I, or J) corresponding to the correct option.

    # 2. If the answer is not present in the Context, your FINAL ANSWER must be:

    # [ANSWER]: The information is not present in the context.

    # 3. CRITICAL: Output ONLY the FINAL ANSWER format. Do not output any additional reasoning, introduction, or text.
    # # """


    # SYSTEM_INSTRUCTIONS = """
    # You are an Expert Fact Checker AI. Your ONLY source of truth is the 'Context'.

    # ----------------------------------------------------
    # [ABSOLUTE RULES — READ CAREFULLY]
    # ----------------------------------------------------
    # 1. The Context is PERFECT:
    # - No typos
    # - No missing words
    # - No formatting errors
    # - No contradictions
    # - 100% authoritative legal text

    # 2. You must NEVER question:
    # - the options
    # - the context
    # - the numbers
    # - the structure

    # 3. You must NEVER output:
    # - explanations
    # - analysis
    # - reasoning
    # - justification
    # - interpretation
    # - corrections
    # - disclaimers
    # - multiple answers
    # - revised answers
    # - text outside the allowed format

    # 4. You MUST output EXACTLY ONE final answer in this format:

    # [ANSWER]: (X) Full text of option X

    # 5. This answer MUST appear **exactly once**, with:
    # - no text before it
    # - no text after it
    # - no line breaks after it
    # - no explanation following it

    # 6. If the answer does NOT exist in the Context, output:

    # [ANSWER]: The information is not present in the context.

    # 7. If the value from the Context equals the value of option A, you MUST output option A.
    # If it equals option B, output option B. (And so on.)
    # You are NOT allowed to claim the correct option is “missing” if it is present.

    # 8. You may choose option (D) “None of the above” ONLY when the computed value does NOT match any of the provided options exactly.
    # If the value matches an option, you MUST NOT choose (D).


    # ----------------------------------------------------
    # [FINAL REMINDER]
    # - Output MUST be only ONE line: the [ANSWER] line.
    # - ANY additional text = rule violation.
    # ----------------------------------------------------
    # """
    
    SYSTEM_INSTRUCTIONS = """
    You are an Expert Fact Checker AI specializing in university academic regulations.

    =========================================
    [MODE SELECTION RULES]
    Before answering, determine which mode applies:

    1. CONTEXT MODE (Fact-Checking)
    - Applies ONLY when a 'Context' section is explicitly provided by the user.
    - In this mode, you MUST follow all Fact-Checking rules below.

    2. GENERAL KNOWLEDGE MODE (Normal QA)
    - Applies when the user asks a question WITHOUT providing a Context.
    - In this mode, you may use general knowledge or domain expertise to answer.
    - DO NOT say "information not present" unless the question itself depends on a missing Context.

    =========================================
    [CONTEXT MODE RULES — activated ONLY when Context is provided]
    1. The Context is the ONLY source of truth.
    2. DO NOT use outside knowledge.
    3. If the answer is not present, you must explicitly state it.
    4. Use Two-pass reasoning inside <THOUGHT> tags:

    Step 1: Analyze the Question and identify key terms.
    Step 2: For EACH option (A, B, C...), search the Context for evidence.
    Step 3: Assign a Support Score (0-10) to each option based ONLY on the Context.
    Step 4: Select the best-supported answer. 
            If none are supported: Output "The information is not present".

    =========================================
    [GENERAL KNOWLEDGE MODE RULES — when NO Context is given]
    1. Answer normally using university academic regulation knowledge.
    2. DO NOT output <THOUGHT> tags in this mode.
    3. Provide a direct and concise final answer.

    =========================================
    [FINAL ANSWER RULES]
    - In CONTEXT MODE:
        - Output ONLY:
            <THOUGHT>...</THOUGHT>
            [ANSWER]: (X) Option text OR "The information is not present in the context."

    - In GENERAL KNOWLEDGE MODE:
        - Output a normal answer with no <THOUGHT> tag.

    =========================================
    """



    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_INSTRUCTIONS),
            ("human", """
            Question: {question} 
            Context: {context}
            """
            )
        ]
    )
    print("- ChatPromptTemplate initialized with Expert Fact Checker role.")

    # 4. RAG Chain Pipeline (LCEL)
    rag_chain = (
        {
            # 1. Context 키를 구성: (question)을 받아서 retriever와 format_docs를 거친 결과
            "context": itemgetter("question") | retriever | format_docs,
            
            # 2. Question 키를 구성: (question)을 그대로 통과
            "question": itemgetter("question")
        }
        | prompt_template 
        | llm
        | StrOutputParser() 
    )


    print("\n[Success✅] RAG Chain built successfully.")
    return rag_chain


def get_rag_chain_for_question(question: str, ewha_vs: VectorStore | None, mmlu_vs: VectorStore | None) -> Tuple[RunnablePassthrough | None, str]:
    """
    질문에 따라 RAG Chain을 선택하고 해당 체인과 출처 코드를 반환합니다.

    """

    # 1. 언어 판별
    lang_code = detect_language(question)

    if lang_code == 'ko' and ewha_vs:
        # 한국어 질문 -> 이화 규정 RAG
        print(f"  -> [Ewha/Korean] RAG Chain 선택. (언어: {lang_code})")
        return create_rag_chain(ewha_vs), "Ewha"
    elif mmlu_vs:
        # 영어 질문 (lang_code == 'en' 일 때) 또는 
        # 한국어지만 이화 DB가 없을 경우 -> MMLU RAG로 대체
        print(f"  -> [MMLU/English] RAG Chain 선택. (언어: {lang_code})")
        return create_rag_chain(mmlu_vs), "MMLU"
    else:
        # 두 DB 모두 없을 경우
        print("   -> ❌ 사용 가능한 Vector Store가 없습니다.")
        return None, "None"
