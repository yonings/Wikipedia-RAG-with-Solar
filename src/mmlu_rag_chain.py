# mmlu_rag_chain.py

"""
# MMLU 전용 Option-Aware RAG 체인 모듈
#
# 사용 예시 (run.ipynb 등):
# ----------------------------------------------------
# from src.rag_chain import build_mmlu_rag_chain
#
# # mmlu_vs_multi: {"800": vs_800, "2000": vs_2000, ...} 형태의 dict
# mmlu_rag_chain = build_mmlu_rag_chain(mmlu_vs_multi)
#
# result = mmlu_rag_chain.invoke({
#     "question_stem": stem_text,      # 문제 본문
#     "options": options_list,         # 보기 전체 리스트 (["(A) ...", "(B) ...", ...])
# })
# print(result)
# ----------------------------------------------------
"""

import os
from typing import List, Dict, Any

from operator import itemgetter  # (현재는 사용하지 않지만, 확장 가능성 때문에 남겨둠)

from langchain_core.vectorstores import VectorStore
from langchain_core.runnables import RunnableLambda
from langchain_upstage import ChatUpstage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from google.colab import userdata
from langchain_core.output_parsers import StrOutputParser
import re
from config import SOLAR_MODEL, MMLU_RERANK_BASE_K, RERANK_FINAL_K

# MMLU Multi-size VectorStore Dict Type Alias
MMLU_VS_MULTI = Dict[str, VectorStore]

# API 키는 Colab userdata에서 로드
UPSTAGE_API_KEY = userdata.get("UPSTAGE_API_KEY")
os.environ["UPSTAGE_API_KEY"] = UPSTAGE_API_KEY

def parse_options_from_raw_question(raw: str) -> List[str]:
    """
    문제 전체 문자열에서 (A) ~ (J) 형태의 보기들을 추출해서
    ['(A) ...', '(B) ...', ...] 형태의 리스트로 반환한다.
    여러 줄에 걸친 보기 텍스트도 이어붙여 처리한다.
    """
    lines = raw.splitlines()
    options: List[str] = []

    current_label = None
    current_text_parts: List[str] = []

    # 라인 단위로 돌면서 "(A) ...", "(B) ..." 패턴 찾기
    for line in lines:
        m = re.match(r'^\s*\(?([A-J])\)\s*(.*)', line)
        if m:
            # 이전 옵션이 있으면 저장
            if current_label is not None:
                options.append(f"({current_label}) " + " ".join(current_text_parts).strip())

            # 새 옵션 시작
            current_label = m.group(1)
            first_text = m.group(2).strip()
            current_text_parts = [first_text] if first_text else []
        else:
            # 옵션이 시작된 이후의 추가 줄들은 전부 해당 보기 텍스트로 이어붙임
            if current_label is not None:
                stripped = line.strip()
                if stripped:
                    current_text_parts.append(stripped)

    # 마지막 옵션 처리
    if current_label is not None:
        options.append(f"({current_label}) " + " ".join(current_text_parts).strip())

    return options


# -----------------------------------------------------------------------
# 🧠 System Instruction (MMLU 전용)
# -----------------------------------------------------------------------
def get_system_instruction() -> str:
    """MMLU 도메인용 시스템 프롬프트(페르소나 + CoT 규칙)를 반환합니다."""

    base_instruction = """
    You are an Expert Fact Checker AI. Your only source of truth is the 'Context'.

    [CRITICAL RULES]
    1. Treat the 'Context' as an infallible, certified, official, and error-free document.
    2. ABSOLUTELY DO NOT use any outside knowledge. If the answer is not in the Context, you must state it.
    3. Pay close attention to all structured data, including tables, lists, and numbers.
    """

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
# 🚨 [Phase 3] LLM 기반 Re-ranking Function (Multi-size Ensemble용)
# -----------------------------------------------------------------------
def rerank_docs_with_llm(
    question: str,
    docs: List[Document],
    llm_reranker: ChatUpstage,
    top_n: int = RERANK_FINAL_K,
) -> List[Document]:
    """
    LLM을 사용하여 검색된 문서를 질문과의 관련성 순으로 재정렬합니다.
    """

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
# 🚨 [Phase 3] Option-Aware Retrieval Helpers (MMLU 전용)
# -----------------------------------------------------------------------
def retrieve_evidence_for_option(
    stem: str,
    option_text: str,
    mmlu_vs_multi: MMLU_VS_MULTI,
    base_k_per_store: int = 3,
) -> List[Document]:
    """
    질문 본문 + 보기 텍스트를 결합하여 Multi-size VectorStore에서 증거 후보를 모아옵니다.
    """
    query = stem + "\n\nOption: " + option_text

    candidates: List[Document] = []

    # Multi-size DB (800, 1400, 2000 ...) 순회하며 검색
    for size_key, vs in mmlu_vs_multi.items():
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
    """
    각 보기(A, B, C...)에 대해 LLM Re-ranking을 적용하여 증거를 반환합니다.
    options 리스트는 "(A) ...", "(B) ..." 형태든, 그냥 "option text"든 상관없이 전체 문자열을 그대로 사용합니다.
    """
    evidence_by_option: Dict[str, List[Document]] = {}
    llm_reranker = llm

    num_stores = max(len(mmlu_vs_multi), 1)
    # 전체 base_k를 store 개수로 나눈 뒤, 최소 1은 유지
    base_k_per_store = max(MMLU_RERANK_BASE_K // num_stores, 1)

    for idx, opt in enumerate(options):
        label = chr(ord("A") + idx)

        # 1. Multi-size 검색으로 후보군 모으기
        base_candidates = retrieve_evidence_for_option(
            stem, opt, mmlu_vs_multi, base_k_per_store=base_k_per_store
        )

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
    """
    Generation 프롬프트에 Context를 보기별 증거 블록([CONTEXT FOR OPTION X]) 형태로 포맷합니다.
    """
    blocks: List[str] = []

    # 1. 보기 전체를 합쳐서 프롬프트에 제공
    blocks.append("--- OPTIONS ---\n" + "\n".join(options))

    # 2. 각 보기별 증거 블록 생성
    for idx, opt in enumerate(options):
        label = chr(ord("A") + idx)
        docs = evidence_by_option.get(label, [])

        if not docs:
            # 증거가 없다면 블록만 제공
            blocks.append(
                f"\n[CONTEXT FOR OPTION {label}]: Option {label}: {opt}\nNO EVIDENCE RETRIEVED."
            )
            continue

        text_snippets = []
        for doc in docs:
            # Context 내용을 300자 정도로 잘라서 노이즈 줄이기
            text = doc.page_content
            if len(text) > 300:
                text = text[:300] + " [TRUNCATED]..."
            text_snippets.append(f"- {text}")

        block = (
            f"\n[CONTEXT FOR OPTION {label}]: Option {label}: {opt}\n"
            + "\n".join(text_snippets)
        )
        blocks.append(block)

    return "\n\n".join(blocks)


# -----------------------------------------------------------------------
# 🚀 Public Builder: build_mmlu_rag_chain
# -----------------------------------------------------------------------
def build_mmlu_rag_chain(mmlu_vs_multi: MMLU_VS_MULTI):
    """
    MMLU 전용 Option-Aware RAG 체인을 생성합니다.

    Parameters
    ----------
    mmlu_vs_multi : Dict[str, VectorStore]
        서로 다른 chunk size / 설정을 가진 MMLU VectorStore들을 담은 dict.
        예: {"800": vs_800, "2000": vs_2000}

    Returns
    -------
    Runnable
        .invoke({"question_stem": str, "options": List[str]}) 형태로 호출 가능한 체인.
    """

    if not isinstance(mmlu_vs_multi, dict) or len(mmlu_vs_multi) == 0:
        raise ValueError("mmlu_vs_multi는 하나 이상의 VectorStore를 가진 dict 형태여야 합니다.")

    # 1. LLM 정의 (Re-ranking + Generation 모두 사용)
    llm = ChatUpstage(
        model=SOLAR_MODEL,
        temperature=0,
        seed=42,
        api_key=UPSTAGE_API_KEY,
    )

    # 2. 프롬프트 템플릿 (System + Human)
    system_prompt_text = get_system_instruction()

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt_text),
            (
                "human",
                """
                    Question Stem:
                    {question_stem}

                    [CONTEXT BLOCKS]
                    {context}
                """,
            ),
        ]
    )

    # 3. 입력을 받아 Evidence Retrieval + Context 포맷을 수행하는 람다
    def _build_context(inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(inputs, dict):
            raise ValueError("RAG 체인 입력은 dict 형태여야 합니다. {'question_stem': ..., 'options': [...]}")

        # 1) stem 추출 (지금도 이렇게 되어 있음)
        stem = inputs.get("question_stem") or inputs.get("question") or inputs.get("stem")

        # 2) options 가져오기
        options = inputs.get("options")

        # 2-1) options가 없거나 비정상이라면, stem(=question) 문자열에서 자동 파싱 시도
        if (not isinstance(options, list) or len(options) == 0) and isinstance(stem, str):
            parsed_opts = parse_options_from_raw_question(stem)
            if parsed_opts:
                options = parsed_opts

        # 2-2) 여전히 없으면 진짜 에러
        if stem is None or not isinstance(options, list) or len(options) == 0:
            raise ValueError(
                "입력 dict에 'question_stem'(str)과 'options'(List[str])가 필요합니다."
            )

        # 3) 각 보기별 Evidence 검색 + Re-ranking
        evidence_by_option = retrieve_evidence_for_all_options(
            stem=stem,
            options=options,
            mmlu_vs_multi=mmlu_vs_multi,
            llm=llm,
            per_option_top_k=RERANK_FINAL_K,
        )

        # 4) 프롬프트에 넣을 Context 문자열 생성
        context_str = format_option_evidence_for_prompt(
            stem=stem,
            options=options,
            evidence_by_option=evidence_by_option,
        )

        return {
            "question_stem": stem,
            "context": context_str,
        }


    context_node = RunnableLambda(_build_context)

    # 4. 최종 체인: (Evidence 계산) -> (프롬프트) -> (LLM) -> (스트링 파싱)
    rag_chain = context_node | prompt_template | llm | StrOutputParser()

    return rag_chain
