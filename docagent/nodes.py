from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from docagent.config import Settings, settings
from docagent.models import build_chat_model
from docagent.state import AgentState, ConversationTurn, Grade, Route
from docagent.vectorstore import get_vectorstore

TokenCallback = Callable[[str], None]
_AGGREGATION_KEYWORDS = ("列表", "哪些", "几个", "多少", "全部", "所有", "汇总", "对比", "总结", "还有")


def format_documents(documents: list[Document]) -> str:
    blocks = []
    for index, doc in enumerate(documents, start=1):
        blocks.append(f"[{index}] {_format_source_label(doc)}\n{doc.page_content}")
    return "\n\n".join(blocks)


def _format_source_label(doc: Document) -> str:
    source = doc.metadata.get("source", "unknown")
    chunk_id = doc.metadata.get("chunk_id", "?")
    parts = [f"source={source}"]
    if "page" in doc.metadata:
        try:
            page = int(doc.metadata["page"]) + 1
        except (TypeError, ValueError):
            page = doc.metadata["page"]
        parts.append(f"page={page}")
    parts.append(f"chunk={chunk_id}")
    return " ".join(parts)


def question_for_prompt(state: AgentState) -> str:
    return state.get("standalone_question") or state["question"]


def _format_chat_history_block(turns: list[ConversationTurn]) -> str:
    lines = []
    for turn in turns:
        lines.append(f"用户：{turn['question']}")
        lines.append(f"DocAgent：{turn['answer']}")
    return "\n".join(lines)


def _doc_key(doc: Document) -> tuple[object, object, object, str]:
    return (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.metadata.get("chunk_id"),
        doc.page_content,
    )


def _merge_relevant_documents(existing: list[Document], newly_found: list[Document]) -> list[Document]:
    merged: list[Document] = []
    seen: set[tuple[object, object, object, str]] = set()
    for doc in [*existing, *newly_found]:
        key = _doc_key(doc)
        if key not in seen:
            seen.add(key)
            merged.append(doc)
    return merged


def _tokenize_for_bm25(text: str) -> list[str]:
    tokens: list[str] = []
    for segment in re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", segment):
            tokens.extend(segment)
            if len(segment) > 1:
                tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))
        else:
            tokens.append(segment)
    return tokens


def _bm25_rank(query: str, corpus: list[Document], top_n: int) -> list[Document]:
    query_tokens = _tokenize_for_bm25(query)
    if not query_tokens or not corpus:
        return []

    doc_tokens_list = [_tokenize_for_bm25(doc.page_content) for doc in corpus]
    avg_dl = sum(len(t) for t in doc_tokens_list) / len(doc_tokens_list)
    if avg_dl == 0:
        return []

    doc_freqs: Counter[str] = Counter()
    for tokens in doc_tokens_list:
        doc_freqs.update(set(tokens))

    n_docs = len(corpus)
    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, int]] = []
    unique_query_tokens = set(query_tokens)

    for idx, tokens in enumerate(doc_tokens_list):
        if not tokens:
            continue
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in unique_query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs[term]
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * dl / avg_dl)
            score += idf * (freq * (k1 + 1.0) / denom)
        if score > 0:
            scored.append((score, idx))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [corpus[idx] for _, idx in scored[:top_n]]


def _hybrid_rrf_fuse(
    vector_docs: list[Document],
    lexical_docs: list[Document],
    top_k: int,
    rrf_k: int = 60,
) -> list[Document]:
    if not lexical_docs:
        return vector_docs[:top_k]

    scores: dict[tuple[object, object, object, str], float] = {}
    doc_by_key: dict[tuple[object, object, object, str], Document] = {}

    for rank, doc in enumerate(vector_docs, start=1):
        key = _doc_key(doc)
        doc_by_key.setdefault(key, doc)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc in enumerate(lexical_docs, start=1):
        key = _doc_key(doc)
        doc_by_key.setdefault(key, doc)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    ranked_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [doc_by_key[k] for k in ranked_keys[:top_k]]


def _load_corpus_documents(vectorstore) -> list[Document]:
    if not hasattr(vectorstore, "get"):
        return []
    try:
        data = vectorstore.get(include=["documents", "metadatas"])
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    texts = data.get("documents") or []
    metadatas = data.get("metadatas") or [{} for _ in texts]
    corpus: list[Document] = []
    for text, meta in zip(texts, metadatas):
        if text:
            corpus.append(Document(page_content=str(text), metadata=dict(meta or {})))
    return corpus


def contextualize_query(state: AgentState) -> AgentState:
    chat_history = state.get("chat_history") or []
    question = state["question"]
    existing_standalone = state.get("standalone_question")
    if not chat_history or (existing_standalone and existing_standalone != question):
        return {}

    recent = chat_history[-2:]
    history_lines = []
    for turn in recent:
        history_lines.append(f"用户：{turn['question']}")
        answer_preview = " ".join(str(turn.get("answer", "")).split())[:200]
        if answer_preview:
            history_lines.append(f"助手：{answer_preview}")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是多轮对话问题改写助手。结合对话历史，把用户的当前追问改写成一个语义完整、不依赖上下文代词的独立中文问题。"
                "如果当前问题本身已经完整，保持原意即可。只输出改写后的问题，不要解释。",
            ),
            ("human", "对话历史：\n{chat_history}\n\n当前问题：{question}\n\n独立问题："),
        ]
    )
    rewritten = ""
    try:
        response = (prompt | build_chat_model()).invoke(
            {"chat_history": "\n".join(history_lines), "question": question}
        )
        rewritten = str(response.content).strip()
    except Exception:
        rewritten = ""

    if not rewritten:
        rewritten = "；".join([turn["question"] for turn in recent] + [question])

    history = state.get("history", []) + [f"contextualize: {rewritten}"]
    return {"standalone_question": rewritten, "query": rewritten, "history": history}


def retrieve(state: AgentState, app_settings: Settings = settings) -> AgentState:
    query = state.get("query") or state["question"]
    search_k = search_k_for_query(query, app_settings)
    vectorstore = get_vectorstore(app_settings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": search_k})
    vector_docs = retriever.invoke(query)

    corpus = _load_corpus_documents(vectorstore)
    lexical_docs = _bm25_rank(query, corpus, top_n=search_k) if corpus else []
    documents = _hybrid_rrf_fuse(vector_docs, lexical_docs, top_k=search_k)
    mode = "hybrid" if lexical_docs else "vector"

    history = state.get("history", []) + [f"retrieve: {query} -> {len(documents)} docs (k={search_k}, mode={mode})"]
    return {"query": query, "documents": documents, "history": history}


def search_k_for_query(query: str, app_settings: Settings = settings) -> int:
    if any(keyword in query for keyword in _AGGREGATION_KEYWORDS):
        return max(app_settings.top_k, 8)
    return app_settings.top_k


def generate_baseline(state: AgentState) -> AgentState:
    docs = state.get("documents", [])
    prompt = ChatPromptTemplate.from_messages(
        [
            (
        "system",
        "你是 DocAgent，一个 AI 文档问答助手，不是知识库中任何文档所描述的人物或实体。"
        "资料是你回答用户问题的参考来源，不代表你自身的身份。"
        "如果被问及“你是谁”或“你是什么”，请介绍自己是 DocAgent AI 文档问答助手。"
        "只能基于给定资料回答其他问题；资料不足时直接说明资料中未找到相关信息。",
    ),
            ("human", "问题：{question}\n\n资料：\n{context}\n\n请给出中文答案，并在末尾列出依据编号。"),
        ]
    )
    chain = prompt | build_chat_model()
    response = chain.invoke({"question": question_for_prompt(state), "context": format_documents(docs)})
    history = state.get("history", []) + [f"baseline_generate: using {len(docs)} retrieved docs"]
    return {"answer": response.content, "history": history}


def grade_documents(state: AgentState, app_settings: Settings = settings) -> AgentState:
    documents = state.get("documents", [])
    if not documents:
        history = state.get("history", []) + ["grade: 0/0 relevant docs"]
        return {"grades": [], "relevant_documents": [], "history": history}

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是 RAG 检索质量评估器。判断每个片段是否包含回答问题所需的信息。"
                "如果问题在核实列表、数量或是否遗漏，包含相关候选条目或细节的片段也算相关，"
                "即使单个片段没有直接写出总数。"
                "只输出 JSON 对象，格式为 {{\"grades\": [...]}}，不要输出 Markdown。每项格式："
                '{{"doc_index": 0, "relevant": true, "confidence": 0.0, "reason": "简短原因"}}。'
                "confidence 是 0 到 1 的小数，表示该片段足以回答问题的把握。",
            ),
            ("human", "问题：{question}\n\n候选片段：\n{context}"),
        ]
    )
    # Bind JSON mode to eliminate markdown-wrapping and prose around the array.
    grader = build_chat_model().bind(response_format={"type": "json_object"})
    response = (prompt | grader).invoke(
        {"question": question_for_prompt(state), "context": format_documents(documents)}
    )
    raw_content = str(response.content)
    grades = _parse_grades(raw_content, len(documents))
    newly_relevant = [
        documents[item["doc_index"]]
        for item in grades
        if item["relevant"] and item["confidence"] >= app_settings.min_relevance_confidence
    ]
    relevant_docs = _merge_relevant_documents(state.get("relevant_documents", []), newly_relevant)
    avg_confidence = _avg_relevant_confidence(grades)
    grade_summary = (
        f"grade: {len(newly_relevant)}/{len(documents)} relevant docs "
        f"(total_relevant={len(relevant_docs)}, avg_confidence={_format_confidence(avg_confidence)}, "
        f"threshold={app_settings.min_relevance_confidence:.2f})"
    )
    extra_notes = []
    if not grades and raw_content.strip():
        extra_notes.append("grade_warning: failed to parse structured grades JSON")
    history = state.get("history", []) + [
        grade_summary,
        *extra_notes,
        *_format_grade_reasons(grades),
    ]
    return {"grades": grades, "relevant_documents": relevant_docs, "history": history}


def _parse_grades(raw: str, doc_count: int) -> list[Grade]:
    try:
        data = json.loads(_extract_json_payload(raw))
    except json.JSONDecodeError:
        return []

    if isinstance(data, dict):
        data = data.get("grades") or data.get("documents") or data.get("items")

    grades: list[Grade] = []
    if not isinstance(data, list):
        return grades

    seen_indexes: set[int] = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        index = item.get("doc_index")
        if not isinstance(index, int) or index < 0 or index >= doc_count or index in seen_indexes:
            continue
        seen_indexes.add(index)
        grades.append(
            {
                "doc_index": index,
                "relevant": bool(item.get("relevant")),
                "confidence": _parse_confidence(item.get("confidence"), bool(item.get("relevant"))),
                "reason": str(item.get("reason", "")),
            }
        )
    return grades


def _parse_confidence(raw: object, relevant: bool) -> float:
    if raw is None:
        return 1.0 if relevant else 0.0
    try:
        confidence = float(raw)
    except (TypeError, ValueError):
        return 1.0 if relevant else 0.0
    return max(0.0, min(1.0, confidence))


def _avg_relevant_confidence(grades: list[Grade]) -> float | None:
    confidences = [grade["confidence"] for grade in grades if grade["relevant"]]
    if not confidences:
        return None
    return sum(confidences) / len(confidences)


def _format_confidence(confidence: float | None) -> str:
    if confidence is None:
        return "n/a"
    return f"{confidence:.2f}"


def _extract_json_payload(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    if cleaned.startswith(("{", "[")):
        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            pass

    object_start = cleaned.find("{")
    object_end = cleaned.rfind("}")
    array_start = cleaned.find("[")
    array_end = cleaned.rfind("]")

    has_object = object_start != -1 and object_end > object_start
    has_array = array_start != -1 and array_end > array_start

    # Prefer whichever outer container appears first so `[1]` inside a JSON string
    # field does not truncate an outer `{"grades": [...]}` object.
    if has_object and (not has_array or object_start < array_start):
        return cleaned[object_start : object_end + 1]
    if has_array:
        return cleaned[array_start : array_end + 1]

    return cleaned


def decide(state: AgentState, app_settings: Settings = settings) -> Route:
    relevant_count = len(state.get("relevant_documents", []))
    if relevant_count >= app_settings.min_relevant_docs:
        return "generate"
    if state.get("retry_count", 0) < app_settings.max_retries:
        return "rewrite"
    return "fallback"


def decide_node(state: AgentState, app_settings: Settings = settings) -> AgentState:
    route = decide(state, app_settings)
    relevant_count = len(state.get("relevant_documents", []))
    retry_count = state.get("retry_count", 0)
    avg_confidence = _avg_relevant_confidence(state.get("grades", []))
    history = state.get("history", []) + [
        (
            f"decide: {route} "
            f"(relevant={relevant_count}, avg_confidence={_format_confidence(avg_confidence)}, "
            f"retry={retry_count}/{app_settings.max_retries})"
        )
    ]
    return {"route": route, "history": history}


def route_from_state(state: AgentState) -> Route:
    return state.get("route", "fallback")


def _format_grade_reasons(grades: list[Grade]) -> list[str]:
    reasons = []
    for grade in grades:
        verdict = "relevant" if grade["relevant"] else "irrelevant"
        reason = grade["reason"].strip()
        confidence = f"confidence={grade['confidence']:.2f}"
        if reason:
            reasons.append(f"grade_doc[{grade['doc_index']}]: {verdict} {confidence} - {reason}")
        else:
            reasons.append(f"grade_doc[{grade['doc_index']}]: {verdict} {confidence}")
    return reasons


def rewrite_query(state: AgentState) -> AgentState:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是检索 query 改写助手。基于原问题和失败原因，改写成更适合文档检索的中文查询。"
                "只输出改写后的 query。",
            ),
            (
                "human",
                "原问题：{question}\n上一次 query：{query}\n评估结果：{grades}\n请改写 query：",
            ),
        ]
    )
    response = (prompt | build_chat_model()).invoke(
        {
            "question": question_for_prompt(state),
            "query": state.get("query", state["question"]),
            "grades": json.dumps(state.get("grades", []), ensure_ascii=False),
        }
    )
    retry_count = state.get("retry_count", 0) + 1
    rewritten = str(response.content).strip()
    if not rewritten:
        rewritten = state.get("query") or state["question"]
    history = state.get("history", []) + [f"rewrite[{retry_count}]: {rewritten}"]
    return {"query": rewritten, "retry_count": retry_count, "history": history}


def make_generate_node(on_token: TokenCallback | None = None) -> Callable[[AgentState], AgentState]:
    def _generate(state: AgentState) -> AgentState:
        docs = state.get("relevant_documents") or state.get("documents", [])
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是 DocAgent，一个 AI 文档问答助手，不是知识库中任何文档所描述的人物或实体。"
                    "资料是你回答用户问题的参考来源，不代表你自身的身份。"
                    "如果被问及“你是谁”或“你是什么”，请介绍自己是 DocAgent AI 文档问答助手，"
                    "并说明当前知识库包含的文档内容供用户参考。"
                    "其他问题必须只基于资料回答，不要补充资料外事实；资料不足时明确说资料中未找到相关信息。"
                    "当问题要求统计、核实数量或列举条目时，可以基于资料中明确出现的不同条目名称计数，"
                    "同时严格区分文档中的不同栏目或类别，并在回答中说明计数口径。"
                    "答案末尾用“依据：”列出来源（标注文件名、页码与片段编号）。",
                ),
                ("human", "问题：{question}\n\n可用资料：\n{context}\n\n请回答："),
            ]
        )
        chain = prompt | build_chat_model()
        q = question_for_prompt(state)
        history_block = _format_chat_history_block(state.get("chat_history") or [])
        if history_block:
            q = f"[历史对话]\n{history_block}\n\n[当前问题]\n{q}"
        input_dict = {"question": q, "context": format_documents(docs)}
        if on_token:
            chunks: list[str] = []
            for chunk in chain.stream(input_dict):
                if chunk.content:
                    text = str(chunk.content)
                    chunks.append(text)
                    on_token(text)
            answer = "".join(chunks)
        else:
            answer = str(chain.invoke(input_dict).content)
        history = state.get("history", []) + [f"generate: using {len(docs)} relevant docs"]
        return {"answer": answer, "streamed": on_token is not None, "history": history}

    return _generate


def make_revise_node(on_token: TokenCallback | None = None) -> Callable[[AgentState], AgentState]:
    def _revise(state: AgentState) -> AgentState:
        docs = state.get("relevant_documents") or state.get("documents", [])
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是 DocAgent 的答案纠错器，是一个 AI 助手，不是知识库中描述的任何人物。"
                    "上一版答案已被 self-check 判定为 unsupported。"
                    "请根据资料和 self-check 的批评重写答案。必须修正遗漏、误数、误分类或无依据推断等问题。"
                    "如果资料支持通过枚举条目得到数量，可以明确给出数量，并严格按文档原有栏目/类别说明计数口径。"
                    "不要保留上一版答案中的错误说法。",
                ),
                (
                    "human",
                    "问题：{question}\n\n资料：\n{context}\n\n上一版答案：\n{answer}\n\nSelf-check 批评：\n{self_check}\n\n请给出修正版答案：",
                ),
            ]
        )
        chain = prompt | build_chat_model()
        q = question_for_prompt(state)
        history_block = _format_chat_history_block(state.get("chat_history") or [])
        if history_block:
            q = f"[历史对话]\n{history_block}\n\n[当前问题]\n{q}"
        input_dict = {
            "question": q,
            "context": format_documents(docs),
            "answer": state.get("answer", ""),
            "self_check": state.get("self_check", ""),
        }
        if on_token:
            on_token("\n\n[答案已修正]\n")
            chunks: list[str] = []
            for chunk in chain.stream(input_dict):
                if chunk.content:
                    text = str(chunk.content)
                    chunks.append(text)
                    on_token(text)
            answer = "".join(chunks)
        else:
            answer = str(chain.invoke(input_dict).content)
        history = state.get("history", []) + ["revise: regenerated answer after unsupported self-check"]
        return {"answer": answer, "revised": True, "streamed": on_token is not None, "history": history}

    return _revise


generate = make_generate_node()
revise_answer = make_revise_node()


def fallback(state: AgentState) -> AgentState:
    history = state.get("history", []) + ["fallback: no sufficiently relevant evidence after retries"]
    return {
        "answer": "资料中未找到相关信息。为了避免编造答案，DocAgent 不会基于当前知识库继续推测。",
        "history": history,
    }


def self_check(state: AgentState) -> AgentState:
    docs = state.get("relevant_documents") or state.get("documents", [])
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是答案事实性检查器。判断答案是否完全由资料支持。"
                "如果答案中的数量是通过枚举资料里明确出现的不同条目得到的，且条目名称和归类都能在资料中找到依据，"
                "应视为 supported。同时检查是否把不同栏目或类别混为一谈。"
                "只输出 supported 或 unsupported，并附一句简短原因。",
            ),
            ("human", "问题：{question}\n答案：{answer}\n资料：\n{context}"),
        ]
    )
    response = (prompt | build_chat_model()).invoke(
        {
            "question": question_for_prompt(state),
            "answer": state.get("answer", ""),
            "context": format_documents(docs),
        }
    )
    history = state.get("history", []) + [f"self_check: {response.content}"]
    return {"self_check": str(response.content), "history": history}


def should_revise(state: AgentState) -> str:
    self_check_result = str(state.get("self_check", "")).lower()
    if self_check_result.startswith("unsupported") and not state.get("revised", False):
        return "revise"
    return "end"
