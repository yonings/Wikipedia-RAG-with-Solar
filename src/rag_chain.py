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

# config.py에서 분리된 하이퍼파라미터 및 경로들을 가져옵니다.
from config import SOLAR_MODEL, EWHA_TOP_K, MMLU_TOP_K, MMLU_RERANK_BASE_K, RERANK_FINAL_K
from src.utils import format_docs, detect_language

# MMLU Multi-size VectorStore Dict Type Alias
MMLU_VS_MULTI = Dict[str, VectorStore]

# API 키는 환경 변수에서 로드
UPSTAGE_API_KEY = userdata.get('UPSTAGE_API_KEY')
os.environ['UPSTAGE_API_KEY'] = UPSTAGE_API_KEY


# -----------------------------------------------------------------------
# 🧠 [Phase 1] Domain Persona & System Instructions (CoT 포함)
# -----------------------------------------------------------------------
def get_system_instruction(domain: str) -> str:
    """도메인에 따라 최적화된 시스템 프롬프트(페르소나)를 반환합니다."""
    
    base_instruction = """
    You are an Expert Fact Checker AI. Your only source of truth is the 'Context'.

    [CRITICAL RULES]
    1. Treat the 'Context' as an infallible, certified, official, and error-free document.
    2. ABSOLUTELY DO NOT use any outside knowledge. If the answer is not in the Context, you must state it.
    3. Pay close attention to all structured data, including tables, lists, and numbers.
    """
    
    if domain == "Ewha":
        persona = """
        [ROLE]: You are a strict University Administrator specializing in Academic Regulations.
        Your task is to verify student inquiries against the official school regulations.
        Be precise with numbers (credits, days, quotas) and strict with conditions (must vs may).
        """
    else: # MMLU
        persona = """
        [ROLE]: You are a distinguished Professor specializing in Logic, History, and Science.
        Your task is to analyze complex questions and derive the correct answer using only the provided text excerpts.
        Focus on causal relationships, definitions, and historical context.
        """

    cot_instruction = """
    [REASONING INSTRUCTION] 
    - Before outputting the final answer, you must perform a logical verification process inside a <THOUGHT>...</THOUGHT> XML tag.
    - Your thinking must include: 1) Verification of the facts for each option, and 2) Logical calculation or step-by-step deduction if necessary.
    """

    formatting_rule = """
    [FINAL ANSWER FORMATTING RULE]
    1. If the answer is present in the Context and is one of the multiple-choice options (A) through (J), your FINAL ANSWER must be in the format:

    [ANSWER]: (X) Full text of the option

    2. If the answer is not present in the Context, your FINAL ANSWER must be:

    [ANSWER]: The information is not present in the context.

    3. CRITICAL: Output ONLY the <THOUGHT> tag followed by the FINAL ANSWER format. Do not output any additional text, introduction, or reasoning outside of the required tags.
    """
    
    return base_instruction + persona + cot_instruction + formatting_rule


# -----------------------------------------------------------------------
# 🚨 [phase 3] LLM 기반 Re-ranking Function (Multi-size Ensemble용)
# -----------------------------------------------------------------------
def rerank_docs_with_llm(question: str, docs: List[Document], llm_reranker: ChatUpstage, top_n: int = RERANK_FINAL_K) -> List[Document]:
    """LLM을 사용하여 검색된 문서를 질문과의 관련성 순으로 재정렬합니다."""
    
    doc_texts = []
    for idx, d in enumerate(docs, start=1):
        # [DOC X] 형식으로 번호와 내용을 합칩니다.
        doc_texts.append(f"[DOC {idx}]\n{d.page_content}")
    joined_docs = "\n\n".join(doc_texts)

    prompt = f"""
    You are a ranking model. Given the Question and several context Documents, 
    rank the Documents by how useful they are for answering the question.

    Question:
    {question}

    Documents:
    {joined_docs}

    Return ONLY a list of document numbers in descending order of relevance, 
    separated by commas. Example: 3, 1, 2
    """

    resp = llm_reranker.invoke(prompt).content.strip()
    
    # LLM 응답 ("3, 1, 2" 형식)을 파싱하여 순서 재배열
    order = []
    try:
        for part in resp.split(","):
            part = part.strip()
            if part.isdigit():
                i = int(part)
                # 인덱스를 0부터 시작하도록 조정 (1, 2, 3 -> 0, 1, 2)
                if 1 <= i <= len(docs): 
                    order.append(i - 1) 
    except Exception:
        # 파싱 오류 시 (LLM이 이상한 답변을 했을 경우)
        return docs[:top_n]

    if not order:
        return docs[:top_n]
    
    # 순서대로 재정렬하고 최종 K개만 반환
    reranked = [docs[i] for i in order if i < len(docs)]
    return reranked[:top_n]


# -----------------------------------------------------------------------
# 🚨 [phase 3] Option-Aware Retrieval Helpers (MMLU 전용)
# -----------------------------------------------------------------------
def retrieve_evidence_for_option(
    stem: str,
    option_text: str,
    mmlu_vs_multi: MMLU_VS_MULTI,
    base_k_per_store: int = 3, # 각 Store에서 가져올 초기 K 값
) -> List[Document]:
    """질문 본문 + 보기 텍스트를 결합하여 Multi-size VectorStore에서 증거 후보를 모아옵니다."""
    query = stem + "\n\nOption: " + option_text

    candidates: List[Document] = []
    
    # Multi-size DB (800, 1400, 2000) 순회하며 검색
    for size_key, vs in mmlu_vs_multi.items(): 
        # 각 DB에서 base_k_per_store만큼 검색
        docs = vs.similarity_search(query, k=base_k_per_store)
        candidates.extend(docs)

    return candidates

def retrieve_evidence_for_all_options(
    stem: str,
    options: List[str],
    mmlu_vs_multi: MMLU_VS_MULTI,
    llm: ChatUpstage,
    per_option_top_k: int = RERANK_FINAL_K,
) -> Dict[str, List[Document]]:
    """각 보기(A, B, C...)에 대해 LLM Re-ranking을 적용하여 증거를 반환합니다."""
    evidence_by_option: Dict[str, List[Document]] = {}
    llm_reranker = llm 

    for idx, opt in enumerate(options):
        label = chr(ord("A") + idx)
        
        # 1. Multi-size 검색으로 후보군 모으기
        base_candidates = retrieve_evidence_for_option(stem, opt, mmlu_vs_multi, base_k_per_store=MMLU_RERANK_BASE_K // len(mmlu_vs_multi))

        # 2. LLM Re-ranking 적용
        if base_candidates:
            top_docs = rerank_docs_with_llm(
                question=f"{stem} [EVIDENCE FOR OPTION {label}: {opt}]",
                docs=base_candidates,
                llm_reranker=llm_reranker,
                top_n=per_option_top_k, 
            )
        else:
            top_docs = []

        evidence_by_option[label] = top_docs

    return evidence_by_option

def format_option_evidence_for_prompt(
    stem: str,
    options: List[str],
    evidence_by_option: Dict[str, List[Document]],
) -> str:
    """Generation 프롬프트에 Context를 보기별 증거 블록([CONTEXT FOR OPTION X]) 형태로 포맷합니다."""
    blocks = []
    
    # 1. 보기 전체를 합쳐서 프롬프트에 제공
    blocks.append("--- OPTIONS ---\n" + "\n".join(options))

    # 2. 각 보기별 증거 블록 생성
    for idx, opt in enumerate(options):
        label = chr(ord("A") + idx)
        docs = evidence_by_option.get(label, [])
        
        # 증거가 없다면 블록만 제공
        if not docs:
             blocks.append(f"\n[CONTEXT FOR OPTION {label}]: Option {label}: {opt}\nNO EVIDENCE RETRIEVED.")
             continue
             
        text_snippets = []
        for doc in docs:
            # Context 내용을 300자 정도로 잘라서 노이즈 줄이기
            text = doc.page_content
            if len(text) > 300:
                text = text[:300] + " [TRUNCATED]..."
            text_snippets.append(f"- {text}")
            
        # 블록 제목: [CONTEXT FOR OPTION A] / 내용: 옵션 텍스트 + 증거 스니펫
        block = f"\n[CONTEXT FOR OPTION {label}]: Option {label}: {opt}\n" + "\n".join(text_snippets)
        blocks.append(block)
        
    return "\n\n".join(blocks)


# -----------------------------------------------------------------------
# 🚨 [추가] create_mmlu_rag_chain_with_options: Option-Aware 전용 체인
# -----------------------------------------------------------------------
def create_mmlu_rag_chain_with_options(
    mmlu_vs_multi: MMLU_VS_MULTI, 
    k_value: int, # EWHA와의 인터페이스 일관성 유지용 (MMLU는 내부 K값을 사용)
    domain: str,
) -> RunnablePassthrough:
    """
    Multi-size Chunking을 활용한 Option-Aware Retrieval Chain을 구축합니다.
    """
    
    # 1. LLM 정의 (Reranker와 Generation LLM으로 모두 사용)
    llm = ChatUpstage(model=SOLAR_MODEL, temperature=0, seed=42, api_key=UPSTAGE_API_KEY)
    
    system_prompt_text = get_system_instruction(domain) # MMLU 페르소나 포함

    # 🚨 [수정] Option-Aware 프롬프트 템플릿 사용 (Context가 이미 포맷됨)
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt_text),
            ("human", """
            Question Stem: {question_stem} 

            {context} 
            """)
        ]
    )

    def retrieval_and_format(inputs: Dict) -> Dict:
        """입력에서 stem과 options를 파싱하여 Option-Aware 검색을 수행하고 포맷팅합니다."""
        question_stem = inputs["question_stem"]
        options = inputs["options"] # options list를 입력으로 받음

        # 1. 보기별 증거 검색 (Multi-size + Re-ranking)
        evidence_by_option = retrieve_evidence_for_all_options(
            question_stem, options, mmlu_vs_multi, llm
        )
        
        # 2. Context 포맷 (Option A, Option B 블록 형태로 변환)
        context_text = format_option_evidence_for_prompt(question_stem, options, evidence_by_option)

        return {
            "question_stem": question_stem,
            "context": context_text,
        }

    # 체인 구성: 입력 -> 검색/포맷 -> 프롬프트 -> LLM
    rag_chain = (
        RunnableLambda(retrieval_and_format) # 여기서 검색과 포맷팅 완료
        | prompt_template
        | llm
        | StrOutputParser()
    )

    print("\n[Success✅] MMLU Option-Aware Chain built successfully.")
    return rag_chain


# -----------------------------------------------------------------------
# ⛓️ create_rag_chain (Ewha 전용 - 기존 로직 유지)
# -----------------------------------------------------------------------
def create_rag_chain(vectorstore: VectorStore, k_value: int, domain: str) -> RunnablePassthrough:
    """Builds the RAG Chain using Solar LLM and the specified Vector Store. (Ewha Domain)"""
    print(f"-------------------- RAG Chain Setup ({domain}) --------------------")

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k_value}) 
    print(f"- Retriever configured. Searching top {k_value} chunks.")

    llm = ChatUpstage(model=SOLAR_MODEL, temperature=0, seed=42, api_key=UPSTAGE_API_KEY)
    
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

    rag_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs,
            "question": itemgetter("question")
        }
        | prompt_template 
        | llm
        | StrOutputParser()
    )

    print("\n[Success✅] RAG Chain built successfully.")
    return rag_chain


# -----------------------------------------------------------------------
# 🚦 Router (MMLU는 Option-Aware 체인으로 분기)
# -----------------------------------------------------------------------
def get_rag_chain_for_question(question_input: Dict | str, ewha_vs: VectorStore | None, mmlu_vs_multi: MMLU_VS_MULTI | None) -> Tuple[RunnablePassthrough | None, str]:
    """
    질문에 따라 RAG Chain을 선택합니다. (MMLU는 Option-Aware 체인 사용)
    """
    
    # 🚨 [수정] Option-Aware 체인은 Dict 입력을 가정합니다.
    if isinstance(question_input, dict) and "question_stem" in question_input:
        question_stem = question_input["question_stem"]
        
    elif isinstance(question_input, str):
        question_stem = question_input
        
    else:
        return None, "None"
    
    # 2. 언어 판별 (Ewha/Korean Only)
    lang_code = detect_language(question_stem)

    if lang_code == 'ko' and ewha_vs:
        # 한국어 질문 -> 이화 규정 RAG (기존 체인 유지)
        print(f"  -> [Ewha/Korean] RAG Chain 선택. (언어: {lang_code})")
        return create_rag_chain(ewha_vs, k_value=EWHA_TOP_K, domain="Ewha"), "Ewha" 
        
    elif mmlu_vs_multi and isinstance(mmlu_vs_multi, dict):
        # 🚨 [수정 4] MMLU 질문 -> Option-Aware 전용 체인 호출
        # MMLU 체인은 Multi-size DB (Dict)를 사용합니다.
        print(f"  -> [MMLU/Option-Aware] RAG Chain 선택. (언어: {lang_code})")
        # create_mmlu_rag_chain_with_options는 Dict 입력을 처리할 수 있도록 설계됨
        return create_mmlu_rag_chain_with_options(
            mmlu_vs_multi=mmlu_vs_multi, k_value=MMLU_TOP_K, domain="MMLU"
        ), "MMLU" 
        
    else:
        # 두 DB 모두 없을 경우
        print("   -> ❌ 사용 가능한 Vector Store가 없습니다.")
        return None, "None"