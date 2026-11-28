from langchain_core.documents import Document

from docagent import main


def test_ask_uses_contextual_query_for_initial_state(monkeypatch):
    captured = {}

    class FakeGraph:
        def invoke(self, state):
            captured.update(state)
            return state

    monkeypatch.setattr(main, "build_graph", lambda **_kw: FakeGraph())

    result = main.ask("还有哪些节点？", query="DocAgent 流程；还有哪些节点？")

    assert result["question"] == "还有哪些节点？"
    assert result["standalone_question"] == "DocAgent 流程；还有哪些节点？"
    assert result["query"] == "DocAgent 流程；还有哪些节点？"
    assert result["history"] == ["contextual_query: DocAgent 流程；还有哪些节点？"]
    assert result["elapsed_seconds"] >= 0


def test_print_result_shows_evidence_trace_and_elapsed(capsys):
    result = {
        "answer": "答案文本",
        "self_check": "supported。有依据。",
        "relevant_documents": [
            Document(page_content="DocAgent 使用 Chroma 作为向量库。", metadata={"source": "a.md", "chunk_id": 2})
        ],
        "history": ["retrieve: q -> 1 docs"],
        "elapsed_seconds": 1.25,
    }

    main.print_result(result, show_trace=True)
    out = capsys.readouterr().out

    assert "答案文本" in out
    assert "Evidence:" in out
    assert "a.md chunk=2: DocAgent 使用 Chroma 作为向量库。" in out
    assert "Trace:" in out
    assert "Elapsed: 1.25s" in out
