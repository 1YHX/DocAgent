from __future__ import annotations

import argparse
from collections.abc import Callable
import time

from docagent.cli import print_cli_error, run_chat, run_compare, run_demo, run_doctor, run_sources, run_status
from docagent.graph import build_graph
from docagent.ingest import ingest
from docagent.nodes import generate_baseline, retrieve
from docagent.state import AgentState, ConversationTurn

_IDENTITY_TRIGGERS = (
    "你是谁", "你是什么", "介绍一下你自己", "你叫什么", "你是哪个",
    "who are you", "what are you", "introduce yourself",
)

_IDENTITY_ANSWER = (
    "我是 **DocAgent**，一个带自我反思的文档问答 AI 助手。\n\n"
    "**工作流程**：Retrieve 检索 → Grade 评估相关性 → Decide 决策 "
    "（生成 / 改写重查 / 兜底）→ Generate 生成答案 → Self-check 自检。\n\n"
    "与普通 RAG 不同，我会在生成前评估检索结果是否充分；不够会改写 query 重新检索；"
    "确实找不到时明确说「资料中未找到相关信息」，不会编造答案。\n\n"
    "你可以向我提问当前知识库中的内容。"
)


def _answer_identity_question(question: str) -> AgentState | None:
    if any(t in question.lower() for t in _IDENTITY_TRIGGERS):
        return {
            "question": question,
            "answer": _IDENTITY_ANSWER,
            "self_check": "supported。这是 DocAgent 的系统身份介绍，不依赖知识库内容。",
            "history": ["identity_shortcut: answered identity question directly"],
        }
    return None


def ask(
    question: str,
    baseline: bool = False,
    query: str | None = None,
    on_token: Callable[[str], None] | None = None,
    chat_history: list[ConversationTurn] | None = None,
) -> AgentState:
    search_query = query or question
    history = [] if query is None else [f"contextual_query: {search_query}"]
    initial: AgentState = {
        "question": question,
        "standalone_question": search_query,
        "query": search_query,
        "retry_count": 0,
        "history": history,
        "chat_history": chat_history or [],
    }
    t0 = time.perf_counter()
    if baseline:
        retrieved = retrieve(initial)
        answer = generate_baseline({**initial, **retrieved})
        return {**initial, **retrieved, **answer, "elapsed_seconds": time.perf_counter() - t0}
    identity_answer = _answer_identity_question(question)
    if identity_answer:
        return {**identity_answer, "elapsed_seconds": time.perf_counter() - t0}
    result = build_graph(on_token=on_token).invoke(initial)
    return {**result, "elapsed_seconds": time.perf_counter() - t0}


def _format_evidence_preview(doc) -> str:
    source = doc.metadata.get("source", "unknown")
    chunk_id = doc.metadata.get("chunk_id", "?")
    page_part = ""
    if "page" in doc.metadata:
        try:
            page_part = f" page={int(doc.metadata['page']) + 1}"
        except (TypeError, ValueError):
            page_part = f" page={doc.metadata['page']}"
    snippet = " ".join(str(doc.page_content).split())
    if len(snippet) > 80:
        snippet = snippet[:77] + "..."
    return f"{source}{page_part} chunk={chunk_id}: {snippet}"


def print_result(result: AgentState, show_trace: bool = False) -> None:
    if not result.get("streamed"):
        print(result.get("answer", ""))
    if result.get("self_check"):
        print(f"\nSelf-check: {result['self_check']}")
        if str(result["self_check"]).lower().startswith("unsupported"):
            print("Warning: self-check marked this answer as unsupported by the retrieved evidence.")
    if show_trace:
        evidence_docs = result.get("relevant_documents") or result.get("documents") or []
        if evidence_docs:
            print("\nEvidence:")
            for index, doc in enumerate(evidence_docs, start=1):
                print(f"- [{index}] {_format_evidence_preview(doc)}")
        if result.get("history"):
            print("\nTrace:")
            for item in result["history"]:
                print(f"- {item}")
        if "elapsed_seconds" in result:
            print(f"\nElapsed: {result['elapsed_seconds']:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="DocAgent CLI")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("doctor", help="Check .env and local configuration.")
    subparsers.add_parser("demo", help="Run the bundled mini knowledge-base demo.")
    subparsers.add_parser("status", help="Show data files and indexed Chroma sources.")
    subparsers.add_parser("sources", help="List sources currently stored in Chroma.")

    chat_parser = subparsers.add_parser("chat", help="Start an interactive DocAgent chat session.")
    chat_parser.add_argument("--show-trace", action="store_true", help="Show retrieve/rewrite trace by default.")
    chat_parser.add_argument("--baseline", action="store_true", help="Start in baseline RAG mode.")

    compare_parser = subparsers.add_parser("compare", help="Compare baseline RAG with DocAgent.")
    compare_parser.add_argument("question")
    compare_parser.add_argument("--no-trace", action="store_true", help="Hide retrieve/rewrite traces.")

    ingest_parser = subparsers.add_parser("ingest", help="Load data/ documents into Chroma.")
    ingest_parser.add_argument("--reset", action="store_true", help="Clear the existing Chroma collection first.")

    ask_parser = subparsers.add_parser("ask", help="Ask a question.")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--baseline", action="store_true", help="Run one-shot baseline RAG without reflection.")
    ask_parser.add_argument("--show-trace", action="store_true", help="Print retrieve/rewrite trace.")

    args = parser.parse_args()

    try:
        if args.command is None:
            run_chat()
            return

        if args.command == "doctor":
            raise SystemExit(run_doctor())

        if args.command == "demo":
            run_demo()
            return

        if args.command == "status":
            run_status()
            return

        if args.command == "sources":
            run_sources()
            return

        if args.command == "chat":
            run_chat(show_trace=args.show_trace, baseline=args.baseline)
            return

        if args.command == "compare":
            run_compare(args.question, show_trace=not args.no_trace)
            return

        if args.command == "ingest":
            count = ingest(reset=args.reset)
            print(f"Ingested {count} chunks.")
            return

        result = ask(args.question, baseline=args.baseline)
        print_result(result, show_trace=args.show_trace)
    except Exception as error:
        raise SystemExit(print_cli_error(error)) from error


if __name__ == "__main__":
    main()
