from __future__ import annotations

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from docagent.nodes import (
    TokenCallback,
    contextualize_query,
    decide,
    decide_node,
    fallback,
    generate,
    grade_documents,
    make_generate_node,
    make_revise_node,
    retrieve,
    rewrite_query,
    route_from_state,
    revise_answer,
    self_check,
    should_revise,
)
from docagent.state import AgentState, Route


Node = Callable[[AgentState], AgentState]
Router = Callable[[AgentState], Route]


def build_graph(
    contextualize_node: Node = contextualize_query,
    retrieve_node: Node = retrieve,
    grade_node: Node = grade_documents,
    decide_node_fn: Node = decide_node,
    decide_router: Router = route_from_state,
    rewrite_node: Node = rewrite_query,
    generate_node: Node | None = None,
    fallback_node: Node = fallback,
    self_check_node: Node = self_check,
    revise_node: Node | None = None,
    on_token: TokenCallback | None = None,
):
    _generate_node = generate_node or (make_generate_node(on_token) if on_token else generate)
    _revise_node = revise_node or (make_revise_node(on_token) if on_token else revise_answer)

    graph = StateGraph(AgentState)

    graph.add_node("contextualize", contextualize_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("decide", decide_node_fn)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("generate", _generate_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("self_check", self_check_node)
    graph.add_node("revise", _revise_node)

    graph.add_edge(START, "contextualize")
    graph.add_edge("contextualize", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_edge("grade", "decide")
    graph.add_conditional_edges(
        "decide",
        decide_router,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "fallback": "fallback",
        },
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "self_check")
    graph.add_conditional_edges(
        "self_check",
        should_revise,
        {
            "revise": "revise",
            "end": END,
        },
    )
    graph.add_edge("revise", "self_check")
    graph.add_edge("fallback", END)

    return graph.compile()
