"""LangGraph StateGraph construction for the bounded research workflow."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.modules.research.workflow.nodes import AgenticWorkflowDependencies, build_nodes
from app.modules.research.workflow.routing import (
    route_after_approval,
    route_after_refinement,
    route_after_sufficiency,
)
from app.modules.research.workflow.state import AgenticResearchState


def build_research_workflow_graph(
    deps: AgenticWorkflowDependencies,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AgenticResearchState, None, AgenticResearchState, AgenticResearchState]:
    """Build and compile the bounded LangGraph workflow with optional checkpointing."""
    nodes = build_nodes(deps)
    graph = StateGraph(AgenticResearchState)

    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "plan_research")
    graph.add_edge("plan_research", "discover_literature")
    graph.add_edge("discover_literature", "evaluate_sufficiency")
    graph.add_conditional_edges(
        "evaluate_sufficiency",
        route_after_sufficiency,
        {
            "refine_queries": "refine_queries",
            "request_approval": "request_approval",
            "synthesize_research": "synthesize_research",
            "persist_artifacts": "persist_artifacts",
        },
    )
    graph.add_conditional_edges(
        "request_approval",
        route_after_approval,
        {
            "synthesize_research": "synthesize_research",
            "end": END,
        },
    )
    graph.add_conditional_edges(
        "refine_queries",
        route_after_refinement,
        {
            "discover_literature": "discover_literature",
            "persist_artifacts": "persist_artifacts",
        },
    )
    graph.add_edge("synthesize_research", "validate_citations")
    graph.add_edge("validate_citations", "persist_artifacts")
    graph.add_edge("persist_artifacts", END)

    return graph.compile(checkpointer=checkpointer)
