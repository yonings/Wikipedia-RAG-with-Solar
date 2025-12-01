# src/mmlu_rag_chain.py

import re
from typing import List, Dict, Any, Optional
from operator import itemgetter

from langchain_upstage import ChatUpstage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from google.colab import userdata
from config import SOLAR_MODEL, MMLU_RERANK_BASE_K, RERANK_FINAL_K

UPSTAGE_API_KEY = userdata.get("UPSTAGE_API_KEY")

# =============================================================================
# 1. SYSTEM INSTRUCTIONS 
# =============================================================================
SYSTEM_INSTRUCTIONS = """
    You are an expert Q&A system. Your primary goal is to provide accurate answers based on the provided context.

    =================================================
    [ANSWERING RULES — READ CAREFULLY]
    =================================================

    1.  Context Priority (First Pass): You MUST first attempt to answer the user's question *using ONLY the information contained within the <BEGIN_CONTEXT> ... </END_CONTEXT> tags.
    2.  Strict Context Search: If the question can be answered using the context, you MUST use only that information and ignore all external knowledge.
    3.  General Knowledge Fallback (Second Pass): ONLY if you determine that the information required to answer the question is absolutely not present or insufficient within the context, you may use your General Knowledge to formulate the answer.
    4.  Reasoning Requirement: You MUST perform Two-pass reasoning inside <THOUGHT> tags for every answer, clearly stating which pass was used for the final answer.

    ### [REASONING PROCESS - INSIDE <THOUGHT> TAGS]

    Pass 1 (Context Analysis):
    Analyze the question and search the provided <BEGIN_CONTEXT> ... </END_CONTEXT> for the necessary information.
    If information is found: State the supporting evidence and conclude that the answer will be based only on the context.
    If information is NOT found or is insufficient: State that the context is lacking and conclude that the answer will use General Knowledge.

    Pass 2 (Answer Generation):
    Generate the final answer based on the conclusion of Pass 1 (either Context or General Knowledge).

    ### [FINAL OUTPUT FORMAT]

    You MUST always output exactly this format:
    <THOUGHT>
    ... (Pass 1: Context Analysis) ...
    ... (Pass 2: Answer Generation Method) ...
    </THOUGHT>
    [ANSWER]: (X) Option text
    OR
    [ANSWER]: The information is not present in the context.
"""

# =============================================================================
# 2. Domain Detection & Config
# =============================================================================

def detect_domain(stem: str) -> str:
    """간단한 키워드 매칭으로 도메인 감지"""
    stem_lower = stem.lower()
    keywords_map = {
        "LAW": ['law', 'legal', 'court', 'crime', 'judge', 'statute', 'liability', 'jury'],
        "HISTORY": ['history', 'war', 'century', 'king', 'empire', 'revolution', 'dynasty'],
        "PSYCHOLOGY": ['psychology', 'freud', 'behavior', 'disorder', 'cognitive', 'mental'],
        "PHILOSOPHY": ['philosophy', 'kant', 'aristotle', 'ethics', 'logic', 'metaphysics'],
        "ECONOMY": ['economy', 'market', 'price', 'supply', 'demand', 'inflation', 'gdp']
    }
    for domain, keywords in keywords_map.items():
        if any(k in stem_lower for k in keywords):
            return domain
    return "GENERAL"

# 도메인별 페르소나 및 가이드 (Hardcoded Examples 제거)
DOMAIN_PROMPTS = {
    "LAW": {
        "role": "You are a distinguished Legal Scholar and Judge.",
        "guide": "Apply legal statutes and principles strictly. Distinguish between similar concepts based on specific elements."
    },
    "HISTORY": {
        "role": "You are an expert Historian specializing in World History.",
        "guide": "Focus on causality, timelines, and the significance of events. Look for the main historical narrative."
    },
    "PSYCHOLOGY": {
        "role": "You are a Clinical Psychologist and Researcher.",
        "guide": "Analyze behavior and mental processes using established theories. Distinguish between disorders based on symptoms."
    },
    "ECONOMY": {
        "role": "You are a Chief Economist.",
        "guide": "Use economic formulas and principles. Analyze supply, demand, and market structures logically."
    },
    "PHILOSOPHY": {
        "role": "You are a Professor of Philosophy.",
        "guide": "Analyze arguments for logical validity. Apply ethical frameworks to scenarios."
    },
    "GENERAL": {
        "role": "You are a Professor of Logic and Science.",
        "guide": "Use logical deduction to connect the Question and Context. Eliminate clearly wrong answers first."
    }
}

# =============================================================================
# 3. Helper Functions
# =============================================================================

def parse_question_and_options(inputs: Dict[str, Any]) -> Dict[str, Any]:
    # 이미 처리된 경우 패스
    if "question_stem" in inputs and "options" in inputs:
        return inputs
        
    full_text = inputs.get("question", "")
    split_match = re.search(r'\n\(A\)', full_text)
    
    if split_match:
        stem = full_text[:split_match.start()].strip()
        options_text = full_text[split_match.start():].strip()
        options = [opt.strip() for opt in options_text.split('\n') if opt.strip()]
    else:
        stem = full_text
        options = []
    
    # test_examples가 입력되지 않았으면 빈 문자열 처리
    test_examples = inputs.get("test_examples", "")
    
    return {
        "question_stem": stem, 
        "options": options, 
        "full_question": full_text,
        "test_examples": test_examples
    }

def retrieve_and_format_context(inputs: Dict[str, Any], mmlu_vs_multi, llm_reranker) -> Dict[str, Any]:
    """
    400(Small) / 1800(Large) 벡터스토어에서 모두 검색 후 병합 및 리랭킹
    """
    stem = inputs["question_stem"]
    options = inputs["options"]
    
    # 400, 1800 두 곳에서 검색하므로 Base K 분배
    # keys: '400', '1800'
    base_k = max(MMLU_RERANK_BASE_K // len(mmlu_vs_multi), 2)
    
    evidence_by_option = {}
    
    # 옵션별 검색 수행
    for idx, opt in enumerate(options):
        label = chr(ord("A") + idx)
        query = f"{stem}\n\nOption: {opt}"
        
        candidates = []
        # '400', '1800' 순회
        for size_key in ['400', '1800']:
            if size_key in mmlu_vs_multi:
                vs = mmlu_vs_multi[size_key]
                candidates.extend(vs.similarity_search(query, k=base_k))
        
        # 중복 제거 (내용 기준)
        unique_candidates = {doc.page_content: doc for doc in candidates}.values()
        candidates = list(unique_candidates)
        
        # (TODO: 필요 시 여기에 LLM Reranking 로직 추가 가능)
        # 현재는 Similarity Score 순 정렬이 보장되지 않을 수 있으므로, 
        # 간단히 앞부분 사용하거나, 더 정교한 Reranker 사용 가능.
        # 여기서는 단순 슬라이싱으로 처리 (RERANK_FINAL_K)
        final_docs = candidates[:RERANK_FINAL_K]
        evidence_by_option[label] = final_docs

    # 컨텍스트 포맷팅
    blocks = []
    for idx, opt in enumerate(options):
        label = chr(ord("A") + idx)
        docs = evidence_by_option.get(label, [])
        if not docs:
            blocks.append(f"[CONTEXT FOR OPTION {label}]: NO EVIDENCE.")
        else:
            snippets = [f"- {d.page_content[:600]}..." for d in docs] # 길면 적당히 자름
            blocks.append(f"[CONTEXT FOR OPTION {label}]:\n" + "\n".join(snippets))
            
    return {
        **inputs,
        "context": "\n\n".join(blocks), 
        "domain": detect_domain(stem)
    }

# =============================================================================
# 4. Prompt Construction & Chain Builder
# =============================================================================

def build_mmlu_rag_chain(mmlu_vs_multi: Dict[str, Any]):
    """
    MMLU RAG Chain 생성 함수
    mmlu_vs_multi: {'400': vs, '1800': vs}
    """
    llm = ChatUpstage(api_key=UPSTAGE_API_KEY, model=SOLAR_MODEL, temperature=0)

    # Human Prompt Generator (Dynamic)
    def get_prompt_messages(inputs):
        domain = inputs["domain"]
        test_examples = inputs.get("test_examples", "") # 사용자가 주입한 예시
        question = inputs["full_question"] # 전체 질문 (지문+보기)
        context = inputs["context"]

        config = DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["GENERAL"])
        
        # Human Message Template Construction
        # 도메인 가이드 + 사용자 예시 + 컨텍스트 + 질문
        human_template = f"""
        [DOMAIN: {domain}]
        [ROLE]
        {config['role']}
        
        [INSTRUCTION]
        {config['guide']}
        Generate an answer that follows the reasoning format shown in the system instructions.
        
        --- [EXAMPLES PROVIDED BY USER] ---
        {test_examples}
        -----------------------------------

        Question: {question}
        
        <BEGIN_CONTEXT>
        {context}
        </END_CONTEXT>
        """
        
        # System + Human 조합
        return ChatPromptTemplate.from_messages([
            ("system", SYSTEM_INSTRUCTIONS),
            ("human", human_template)
        ])

    # Chain Definition
    chain = (
        RunnablePassthrough()
        | RunnableLambda(parse_question_and_options)
        | RunnableLambda(lambda x: retrieve_and_format_context(x, mmlu_vs_multi, llm))
        | RunnableLambda(lambda x: get_prompt_messages(x).invoke(x))
        | llm
        | StrOutputParser()
    )
    
    return chain