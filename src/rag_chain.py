# src/rag_chain.py

import re
import os
from typing import List, Tuple, Dict
from operator import itemgetter

from langchain_core.vectorstores import VectorStore
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_upstage import ChatUpstage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from google.colab import userdata
from langchain_core.output_parsers import StrOutputParser

from config import (
    SOLAR_MODEL,
    EWHA_TOP_K,
    MMLU_TOP_K,
    MMLU_BASE_K,
    MMLU_LARGE_K,
    MMLU_RERANK_TOP_K,
    MMLU_MMR_LAMBDA,
)
from src.utils import format_docs, detect_language

# API 키는 환경 변수에서 로드
UPSTAGE_API_KEY = userdata.get("UPSTAGE_API_KEY")
os.environ["UPSTAGE_API_KEY"] = UPSTAGE_API_KEY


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
    else:  # MMLU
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
def rewrite_query(question: str, llm: ChatUpstage | None = None) -> str:
    """
    (선택사항) 질문을 검색에 최적화된 형태로 재작성합니다.
    지금은 원본 질문을 그대로 사용하지만,
    추후 Phase 3에서 실제 LLM 기반 query rewritng을 붙일 수 있습니다.
    """
    return question


# -----------------------------------------------------------------------
# 🔷 [Phase 2-1] 질문 유형 분류기 (Heuristic 기반)
# -----------------------------------------------------------------------
def classify_question_type(question: str) -> str:
    """
    MMLU 문제의 질문 패턴을 간단히 분류합니다.
    - 'negation' : NOT / EXCEPT / least / incorrect 등
    - 'reasoning': most likely / best explains / mainly / primarily 등
    - 'passage'  : according to the passage / based on the passage 등
    - 'default'  : 그 외
    """
    q = question.lower()

    # 부정/함정형 (정답이 아닌 것을 고르는 문제)
    if (" not " in q) or ("except" in q) or ("least " in q) or ("incorrect" in q):
        return "negation"

    # 추론형
    if ("most likely" in q) or ("best explains" in q) or ("mainly" in q) or ("primarily" in q):
        return "reasoning"

    # 지문 기반형
    if ("according to the passage" in q) or ("according to the text" in q) or ("based on the passage" in q):
        return "passage"

    return "default"


# -----------------------------------------------------------------------
# 🔷 [Phase 2-2] Option-aware Retrieval (라이트 버전)
# -----------------------------------------------------------------------
def build_retrieval_query(question: str) -> str:
    """
    testset.csv의 question은 보통 다음과 같은 형식입니다.
    QUESTION28) What ... ?
    (A) ...
    (B) ...
    ...
    이 함수에서는 질문 + 보기 전체를 그대로 쿼리로 사용합니다.
    (지금 구조에서는 이미 그 상태일 가능성이 높아서, 사실상 pass이지만
     나중에 stem만 따로 쓰고 싶을 때 이 함수를 수정하면 됩니다.)
    """
    return question


# -----------------------------------------------------------------------
# 🔷 [Phase 2-3] LLM 기반 Re-ranking
# -----------------------------------------------------------------------
def llm_rerank_documents(
    question: str,
    docs: List[Document],
    llm: ChatUpstage,
    top_k: int = 3,
) -> List[Document]:
    """
    Solar LLM을 사용해서 retrieval된 문서들을 다시 정렬합니다.
    - 입력: 질문, 초기 후보 docs (길이 K)
    - 출력: LLM이 중요하다고 판단한 상위 top_k개 문서
    """

    if not docs:
        return docs

    # 너무 길면 LLM 프롬프트가 터질 수 있으므로 각 문서는 적당히 자릅니다.
    snippets = []
    for idx, doc in enumerate(docs):
        text = doc.page_content
        if len(text) > 400:
            text = text[:400] + " ..."
        snippets.append(f"[{idx}] {text}")

    joined_snippets = "\n\n".join(snippets)

    prompt = f"""
You are an expert re-ranking model.

Question:
{question}

Below are candidate passages retrieved from a knowledge base.
Each passage is labeled with an index in square brackets like [0], [1], ...

Passages:
{joined_snippets}

Task:
1. Decide which passages are MOST useful to answer the Question.
2. Return ONLY the indices of the top {top_k} passages, in descending order of usefulness.
3. The output format MUST be a Python-style list of integers, e.g.: [2, 0, 1]
"""

    try:
        response = llm.invoke(prompt)
        # Upstage Chat 모델은 일반적으로 .content 속성 또는 str()로 텍스트를 얻을 수 있습니다.
        if hasattr(response, "content"):
            text = response.content
        else:
            text = str(response)
    except Exception as e:
        print(f"[Re-rank Warning] LLM re-ranking failed: {e}")
        # 실패 시, 기존 순서 유지
        return docs[:top_k]

    # 정규식으로 [2, 0, 1] 같은 리스트에서 숫자만 추출
    indices = re.findall(r"\d+", text)
    unique_indices = []
    for idx_str in indices:
        idx_int = int(idx_str)
        if 0 <= idx_int < len(docs) and idx_int not in unique_indices:
            unique_indices.append(idx_int)

    if not unique_indices:
        # 파싱 실패 시, 그냥 앞에서부터 top_k개 반환
        return docs[:top_k]

    # top_k만큼만 유지
    selected_indices = unique_indices[:top_k]
    reranked_docs = [docs[i] for i in selected_indices]
    return reranked_docs


# -----------------------------------------------------------------------
# 🔷 [Phase 2-4] 동적 Retrieval 함수 (질문 유형별 + Re-ranking)
# -----------------------------------------------------------------------
def dynamic_retrieve(
    inputs: Dict,
    vectorstore: VectorStore,
    llm: ChatUpstage,
    domain: str,
) -> str:
    """
    LCEL의 RunnableLambda에서 사용할 retrieval 함수입니다.
    - inputs: {"question": "..."} 형식의 딕셔너리
    - domain: "Ewha" 또는 "MMLU"
    """
    question: str = inputs["question"]
    query = build_retrieval_query(question)

    # -------------------------
    # Ewha: 기존 방식 유지 (심플)
    # -------------------------
    if domain == "Ewha":
        print(f"[Retrieval] Ewha domain: similarity_search, k={EWHA_TOP_K}")
        docs = vectorstore.similarity_search(query, k=EWHA_TOP_K)
        return format_docs(docs)

    # -------------------------
    # MMLU: 질문 유형 기반 튜닝 + Re-ranking
    # -------------------------
    q_type = classify_question_type(question)
    print(f"[Retrieval] MMLU domain. Question type = {q_type}")

    # 1) 질문 유형에 따라 검색 전략 설정
    if q_type == "negation":
        # 부정형: 다양성을 높이기 위해 MMR 사용
        k_retrieve = max(MMLU_LARGE_K, MMLU_TOP_K)
        print(
            f"[Retrieval] Using MMR search, k={k_retrieve}, lambda={MMLU_MMR_LAMBDA}"
        )
        docs = vectorstore.max_marginal_relevance_search(
            query,
            k=k_retrieve,
            lambda_mult=MMLU_MMR_LAMBDA,
        )
    elif q_type == "reasoning":
        # 추론형: 넓게 많이 가져와서 나중에 LLM이 골라먹게
        k_retrieve = max(MMLU_LARGE_K, MMLU_TOP_K)
        print(f"[Retrieval] Using similarity_search (reasoning), k={k_retrieve}")
        docs = vectorstore.similarity_search(query, k=k_retrieve)
    elif q_type == "passage":
        # 지문 기반형: 너무 넓지 않게, 약간만 확장
        k_retrieve = max(MMLU_BASE_K + 1, MMLU_TOP_K)
        print(f"[Retrieval] Using similarity_search (passage), k={k_retrieve}")
        docs = vectorstore.similarity_search(query, k=k_retrieve)
    else:
        # 기본형
        k_retrieve = max(MMLU_BASE_K, MMLU_TOP_K)
        print(f"[Retrieval] Using similarity_search (default), k={k_retrieve}")
        docs = vectorstore.similarity_search(query, k=k_retrieve)

    # 2) LLM Re-ranking 적용 (상위 MMLU_RERANK_TOP_K개만 최종 컨텍스트로 사용)
    if docs:
        top_k_final = min(MMLU_RERANK_TOP_K, len(docs))
        print(
            f"[Re-ranking] Running LLM re-ranking. Initial {len(docs)} docs -> top {top_k_final}"
        )
        docs = llm_rerank_documents(question, docs, llm, top_k=top_k_final)
    else:
        print("[Retrieval] No documents found for the query.")

    return format_docs(docs)


# -----------------------------------------------------------------------
# ⛓️ Create RAG Chain (Phase 1 + Phase 2)
# -----------------------------------------------------------------------
def create_rag_chain(
    vectorstore: VectorStore,
    k_value: int,
    domain: str,
) -> RunnablePassthrough:
    """Builds the RAG Chain using Solar LLM and the specified Vector Store."""
    print(
        f"-------------------- RAG Chain Setup ({domain}) --------------------"
    )

    # 1. LLM Definition (정답 생성 + Re-ranking에 모두 사용)
    llm = ChatUpstage(
        api_key=UPSTAGE_API_KEY,
        model=SOLAR_MODEL,
        temperature=0,
        seed=42,
    )
    print(f"- Upstage Solar LLM ({llm.model_name}) initialized.")

    # 2. Prompt Template (도메인별 페르소나 주입)
    system_prompt_text = get_system_instruction(domain)

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt_text),
            (
                "human",
                """
            Question: {question}
            Context: {context}
            """,
            ),
        ]
    )
    print(f"- ChatPromptTemplate initialized with '{domain}' Persona and CoT.")

    # 3. Retrieval Runnable (질문 유형별 search + LLM re-ranking)
    retrieval_runnable = RunnableLambda(
        lambda inputs: dynamic_retrieve(inputs, vectorstore, llm, domain)
    )

    # 4. RAG Chain Pipeline (LCEL)
    rag_chain = (
        {
            "context": retrieval_runnable,
            "question": itemgetter("question"),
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
def get_rag_chain_for_question(
    question: str,
    ewha_vs: VectorStore | None,
    mmlu_vs: VectorStore | None,
) -> Tuple[RunnablePassthrough | None, str]:
    """
    질문에 따라 RAG Chain을 선택하고 해당 체인과 출처 코드를 반환합니다.
    """

    # 1. 언어 판별
    lang_code = detect_language(question)

    if lang_code == "ko" and ewha_vs:
        # 한국어 질문 -> 이화 규정 RAG
        print(f"  -> [Ewha/Korean] RAG Chain 선택. (언어: {lang_code})")
        return (
            create_rag_chain(ewha_vs, k_value=EWHA_TOP_K, domain="Ewha"),
            "Ewha",
        )

    elif mmlu_vs:
        # 영어 질문 (lang_code == 'en' 일 때) 또는 한국어지만 이화 DB가 없을 경우 -> MMLU RAG
        print(f"  -> [MMLU/English] RAG Chain 선택. (언어: {lang_code})")
        return (
            create_rag_chain(mmlu_vs, k_value=MMLU_TOP_K, domain="MMLU"),
            "MMLU",
        )

    else:
        # 두 DB 모두 없을 경우
        print("   -> ❌ 사용 가능한 Vector Store가 없습니다.")
        return None, "None"
