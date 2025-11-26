# ewha_rag_chain.py

"""
이화여대 학칙 RAG 시스템용 RAG Chain 생성 모듈.

- Retriever → Prompt → Upstage LLM 체인을 한 번에 구성하여 반환한다.
- 입력: {"question": "..."}
- 출력: LLM의 최종 답변 문자열
"""

from operator import itemgetter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_upstage import ChatUpstage

from src.utils import format_docs
from config import UPSTAGE_API_KEY, SOLAR_MODEL


def build_ewha_rag_chain(
    retriever,
    api_key: str = UPSTAGE_API_KEY,
    model: str = SOLAR_MODEL,
    temperature: float = 0,
    seed: int = 42,
):
    """
    학칙 질의응답(Q&A)을 위한 RAG Chain을 생성합니다.

    Parameters
    ----------
    retriever : BaseRetriever
        Parent-Child 기반 Retriever 객체
    api_key : str, optional
        Upstage API Key (기본값: config에서 불러옴)
    model : str, optional
        사용할 Upstage LLM 모델 이름
    temperature : float, optional
        LLM temperature 설정 (default=0)
    seed : int, optional
        출력 재현성을 위한 random seed

    Returns
    -------
    Runnable
        RAG 실행 가능 chain. 
        입력: {"question": "..."} → 출력: str
    """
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

    # Prompt template 생성
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_INSTRUCTIONS),
            (
                "human",
                """
                Question: {question}
                <BEGIN_CONTEXT>
                {context}
                </END_CONTEXT>
                """,
            ),
        ]
    )

    # Upstage LLM 설정
    llm = ChatUpstage(
        api_key=api_key,
        model=model,
        temperature=temperature,
        seed=seed,
    )

    # RAG Chain 구성
    rag_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs,
            "question": itemgetter("question"),
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return rag_chain


