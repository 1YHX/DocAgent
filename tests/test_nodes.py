from docagent import nodes
from docagent.config import Settings
from docagent.nodes import (
    _extract_json_payload,
    _parse_grades,
    contextualize_query,
    decide,
    decide_node,
    fallback,
    format_documents,
    make_generate_node,
    retrieve,
    route_from_state,
    search_k_for_query,
    should_revise,
)
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda


def test_parse_grades_filters_invalid_items():
    raw = '[{"doc_index": 0, "relevant": true, "reason": "命中"}, {"doc_index": 9, "relevant": true}]'

    assert _parse_grades(raw, doc_count=1) == [
        {"doc_index": 0, "relevant": True, "confidence": 1.0, "reason": "命中"}
    ]


def test_parse_grades_accepts_fenced_json():
    raw = """```json
[
  {"doc_index": 0, "relevant": false, "reason": "只提到背景"},
  {"doc_index": 1, "relevant": true, "reason": "包含答案"}
]
```"""

    assert _parse_grades(raw, doc_count=2) == [
        {"doc_index": 0, "relevant": False, "confidence": 0.0, "reason": "只提到背景"},
        {"doc_index": 1, "relevant": True, "confidence": 1.0, "reason": "包含答案"},
    ]


def test_parse_grades_accepts_wrapped_json_object():
    raw = '{"grades": [{"doc_index": 0, "relevant": true, "confidence": 0.82, "reason": "命中"}]}'

    assert _parse_grades(raw, doc_count=1) == [
        {"doc_index": 0, "relevant": True, "confidence": 0.82, "reason": "命中"}
    ]


def test_parse_grades_ignores_duplicate_indexes():
    raw = '[{"doc_index": 0, "relevant": true}, {"doc_index": 0, "relevant": false}]'

    assert _parse_grades(raw, doc_count=1) == [
        {"doc_index": 0, "relevant": True, "confidence": 1.0, "reason": ""}
    ]


def test_parse_grades_clamps_confidence():
    raw = '[{"doc_index": 0, "relevant": true, "confidence": 2}, {"doc_index": 1, "relevant": true, "confidence": -1}]'

    assert _parse_grades(raw, doc_count=2) == [
        {"doc_index": 0, "relevant": True, "confidence": 1.0, "reason": ""},
        {"doc_index": 1, "relevant": True, "confidence": 0.0, "reason": ""},
    ]


def test_decide_generates_when_relevant_docs_are_enough():
    config = Settings(min_relevant_docs=1, max_retries=2)

    assert decide({"relevant_documents": [object()], "retry_count": 0}, config) == "generate"


def test_decide_rewrites_before_retry_limit():
    config = Settings(min_relevant_docs=1, max_retries=2)

    assert decide({"relevant_documents": [], "retry_count": 1}, config) == "rewrite"


def test_decide_falls_back_after_retry_limit():
    config = Settings(min_relevant_docs=1, max_retries=2)

    assert decide({"relevant_documents": [], "retry_count": 2}, config) == "fallback"


def test_decide_node_records_route_and_history():
    config = Settings(min_relevant_docs=1, max_retries=2)

    result = decide_node(
        {
            "relevant_documents": [],
            "grades": [{"doc_index": 0, "relevant": True, "confidence": 0.4, "reason": "弱相关"}],
            "retry_count": 0,
            "history": ["grade: 0/1 relevant docs"],
        },
        config,
    )

    assert result["route"] == "rewrite"
    assert result["history"][-1] == "decide: rewrite (relevant=0, avg_confidence=0.40, retry=0/2)"
    assert route_from_state(result) == "rewrite"


def test_aggregation_queries_expand_retrieval_k():
    config = Settings(top_k=4)

    assert search_k_for_query("DocAgent 支持哪些命令", config) == 8
    assert search_k_for_query("DocAgent 的核心流程是什么", config) == 4


def test_should_revise_only_once():
    assert should_revise({"self_check": "unsupported。遗漏证据"}) == "revise"
    assert should_revise({"self_check": "unsupported。仍有问题", "revised": True}) == "end"
    assert should_revise({"self_check": "supported。"}) == "end"


def test_extract_json_payload_strips_markdown_fence():
    raw = "```json\n[{\"a\": 1}]\n```"
    assert _extract_json_payload(raw) == '[{"a": 1}]'


def test_extract_json_payload_extracts_array_from_prose():
    raw = 'here is the result: [{"doc_index": 0, "relevant": true}] done.'
    assert _extract_json_payload(raw) == '[{"doc_index": 0, "relevant": true}]'


def test_extract_json_payload_preserves_outer_object():
    raw = '{"grades": []}'
    assert _extract_json_payload(raw) == '{"grades": []}'


def test_parse_grades_handles_brackets_inside_reason():
    raw = 'prefix {"grades": [{"doc_index": 0, "relevant": true, "confidence": 0.9, "reason": "参考[1]的内容"}]} suffix'
    assert _parse_grades(raw, doc_count=1) == [
        {"doc_index": 0, "relevant": True, "confidence": 0.9, "reason": "参考[1]的内容"}
    ]


def test_extract_json_payload_extracts_pure_object_when_no_array():
    raw = '{"key": "value"}'
    assert _extract_json_payload(raw) == '{"key": "value"}'


def test_extract_json_payload_returns_cleaned_on_no_match():
    raw = "  no json here  "
    assert _extract_json_payload(raw) == "no json here"


def test_parse_grades_returns_empty_list_on_malformed_json():
    assert _parse_grades("not json at all", doc_count=3) == []


def test_format_documents_includes_source_and_chunk_id():
    docs = [
        Document(page_content="Hello world", metadata={"source": "a.md", "chunk_id": 0}),
        Document(page_content="Second chunk", metadata={"source": "b.md", "chunk_id": 1}),
    ]
    output = format_documents(docs)
    assert "[1] source=a.md chunk=0" in output
    assert "[2] source=b.md chunk=1" in output
    assert "Hello world" in output


def test_format_documents_includes_one_based_pdf_page():
    docs = [Document(page_content="PDF text", metadata={"source": "resume.pdf", "page": 0, "chunk_id": 3})]
    output = format_documents(docs)

    assert "[1] source=resume.pdf page=1 chunk=3" in output


def test_format_documents_keeps_non_numeric_page_metadata():
    docs = [Document(page_content="PDF text", metadata={"source": "resume.pdf", "page": "cover", "chunk_id": 3})]
    output = format_documents(docs)

    assert "page=cover" in output


def test_format_documents_handles_missing_metadata():
    docs = [Document(page_content="bare")]
    output = format_documents(docs)
    assert "source=unknown" in output
    assert "chunk=?" in output


def test_fallback_returns_fixed_answer():
    result = fallback({"question": "test", "history": []})
    assert "资料中未找到" in result["answer"]
    assert result["history"][-1].startswith("fallback:")


def test_grade_documents_accumulates_relevant_docs_across_retries(monkeypatch):
    doc1 = Document(page_content="A 内容", metadata={"source": "a.md", "chunk_id": 0})
    doc2 = Document(page_content="B 内容", metadata={"source": "b.md", "chunk_id": 1})

    class _Resp:
        content = '{"grades": [{"doc_index": 0, "relevant": true, "confidence": 0.9, "reason": "命中 B"}]}'

    monkeypatch.setattr(nodes, "build_chat_model", lambda *_a, **_kw: RunnableLambda(lambda _x, **_kw: _Resp()))

    result = nodes.grade_documents(
        {
            "question": "对比 A 和 B",
            "documents": [doc2],
            "relevant_documents": [doc1],
            "history": [],
        }
    )

    assert result["relevant_documents"] == [doc1, doc2]
    assert "total_relevant=2" in result["history"][0]


def test_grade_documents_logs_warning_when_json_parse_fails(monkeypatch):
    doc = Document(page_content="内容", metadata={"source": "a.md", "chunk_id": 0})

    class _Resp:
        content = "not valid json"

    monkeypatch.setattr(nodes, "build_chat_model", lambda *_a, **_kw: RunnableLambda(lambda _x, **_kw: _Resp()))

    result = nodes.grade_documents({"question": "q", "documents": [doc], "history": []})

    assert result["relevant_documents"] == []
    assert any("grade_warning:" in item for item in result["history"])


def test_contextualize_query_skips_without_history():
    assert contextualize_query({"question": "DocAgent 是什么", "chat_history": []}) == {}


def test_contextualize_query_rewrites_followup_with_history(monkeypatch):
    class _Resp:
        content = "DocAgent 使用什么向量数据库？"

    monkeypatch.setattr(nodes, "build_chat_model", lambda *_a, **_kw: RunnableLambda(lambda _x: _Resp()))

    result = contextualize_query(
        {
            "question": "那它用什么向量库？",
            "standalone_question": "那它用什么向量库？",
            "chat_history": [{"question": "DocAgent 是什么？", "answer": "是一个文档问答 Agent。"}],
            "history": [],
        }
    )

    assert result["standalone_question"] == "DocAgent 使用什么向量数据库？"
    assert result["query"] == "DocAgent 使用什么向量数据库？"
    assert result["history"][-1] == "contextualize: DocAgent 使用什么向量数据库？"


def test_retrieve_uses_hybrid_bm25_and_vector_rrf(monkeypatch):
    doc_vec = Document(page_content="向量检索命中文档", metadata={"source": "a.md", "chunk_id": 0})
    doc_kw = Document(page_content="配置项 DOCAGENT_MAX_RETRIES 默认值为 2", metadata={"source": "b.md", "chunk_id": 1})

    class FakeRetriever:
        def invoke(self, _query):
            return [doc_vec]

    class FakeVectorStore:
        def as_retriever(self, **_kwargs):
            return FakeRetriever()

        def get(self, **_kwargs):
            return {
                "documents": [doc_vec.page_content, doc_kw.page_content],
                "metadatas": [doc_vec.metadata, doc_kw.metadata],
            }

    monkeypatch.setattr(nodes, "get_vectorstore", lambda *_a, **_kw: FakeVectorStore())

    result = retrieve({"question": "DOCAGENT_MAX_RETRIES 是多少", "history": []}, Settings(top_k=2))
    contents = [d.page_content for d in result["documents"]]

    assert doc_vec.page_content in contents
    assert doc_kw.page_content in contents
    assert "mode=hybrid" in result["history"][-1]


def test_make_generate_node_streams_tokens_incrementally(monkeypatch):
    from langchain_core.runnables import RunnableGenerator

    class _Chunk:
        def __init__(self, content):
            self.content = content

    def _stream_fn(input_iter):
        for _ in input_iter:
            pass
        for part in ["第", "一", "句"]:
            yield _Chunk(part)

    monkeypatch.setattr(nodes, "build_chat_model", lambda *_a, **_kw: RunnableGenerator(_stream_fn))

    received = []
    node = make_generate_node(on_token=received.append)
    result = node({"question": "q", "relevant_documents": [Document(page_content="ctx")], "history": []})

    assert received == ["第", "一", "句"]
    assert result["answer"] == "第一句"
    assert result["streamed"] is True
