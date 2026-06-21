"""LangGraph multi-agent workflow.

This is the orchestration layer — a state machine where:
  User Request → Planner → [Researcher / Coder] → Critic → Final Answer

Key agentic patterns demonstrated:
  - State machine routing (LangGraph)
  - Agent handoffs (planner decides who works next)
  - Feedback loops (critic can send work back for revision)
  - Shared state (all agents read/write the same state object)
"""

from __future__ import annotations

import json
import operator
from typing import Annotated, Literal

from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agents.planner import PlannerAgent
from agents.researcher import ResearcherAgent
from agents.coder import CoderAgent
from agents.critic import CriticAgent
from core.llm import get_llm

console = Console()


class AgentState(BaseModel):
    user_request: str = ""
    plan: str = ""
    current_step: str = ""
    research_output: str = ""
    code_output: str = ""
    critic_review: str = ""
    final_answer: str = ""
    revision_count: int = 0
    max_revisions: int = 2
    messages: Annotated[list[str], operator.add] = Field(default_factory=list)
    next_agent: str = ""


def _create_agents():
    llm = get_llm()
    return {
        "planner": PlannerAgent(llm),
        "researcher": ResearcherAgent(llm),
        "coder": CoderAgent(llm),
        "critic": CriticAgent(llm),
    }


def plan_node(state: AgentState) -> dict:
    console.print(Panel("📋 Planning phase", border_style="magenta"))
    agents = _create_agents()
    plan = agents["planner"].invoke(
        f"Create a plan for this request:\n\n{state.user_request}"
    )

    needs_research = any(kw in plan.lower() for kw in ["researcher", "research", "search", "find"])
    needs_code = any(kw in plan.lower() for kw in ["coder", "code", "write", "implement", "build"])

    if needs_research:
        next_agent = "researcher"
    elif needs_code:
        next_agent = "coder"
    else:
        next_agent = "researcher"

    return {
        "plan": plan,
        "next_agent": next_agent,
        "messages": [f"[Planner] Created plan → routing to {next_agent}"],
    }


def research_node(state: AgentState) -> dict:
    console.print(Panel("🔍 Research phase", border_style="green"))
    agents = _create_agents()
    context = f"Plan:\n{state.plan}\n\nUser request: {state.user_request}"
    if state.critic_review and state.revision_count > 0:
        context += f"\n\nPrevious review feedback:\n{state.critic_review}"

    result = agents["researcher"].invoke(context)
    return {
        "research_output": result,
        "messages": [f"[Researcher] Completed research ({len(result)} chars)"],
    }


def code_node(state: AgentState) -> dict:
    console.print(Panel("💻 Coding phase", border_style="blue"))
    agents = _create_agents()
    context = f"Plan:\n{state.plan}\n\nUser request: {state.user_request}"
    if state.research_output:
        context += f"\n\nResearch findings:\n{state.research_output}"
    if state.critic_review and state.revision_count > 0:
        context += f"\n\nPrevious review feedback:\n{state.critic_review}"

    result = agents["coder"].invoke(context)
    return {
        "code_output": result,
        "messages": [f"[Coder] Generated code ({len(result)} chars)"],
    }


def critic_node(state: AgentState) -> dict:
    console.print(Panel("🔍 Review phase", border_style="red"))
    agents = _create_agents()

    work_to_review = ""
    if state.research_output:
        work_to_review += f"Research output:\n{state.research_output}\n\n"
    if state.code_output:
        work_to_review += f"Code output:\n{state.code_output}\n\n"

    review = agents["critic"].invoke(
        f"Review this work against the original request.\n\n"
        f"Original request: {state.user_request}\n"
        f"Plan: {state.plan}\n\n"
        f"Work to review:\n{work_to_review}"
    )

    return {
        "critic_review": review,
        "revision_count": state.revision_count + 1,
        "messages": [f"[Critic] Review complete (revision #{state.revision_count + 1})"],
    }


def synthesize_node(state: AgentState) -> dict:
    console.print(Panel("✨ Synthesizing final answer", border_style="yellow"))
    llm = get_llm()
    from langchain_core.messages import HumanMessage

    response = llm.invoke([HumanMessage(content=(
        f"Synthesize a clear, comprehensive final answer for the user.\n\n"
        f"Original request: {state.user_request}\n"
        f"Plan: {state.plan}\n"
        f"Research: {state.research_output}\n"
        f"Code: {state.code_output}\n"
        f"Review: {state.critic_review}\n\n"
        f"Provide the final polished response."
    ))])

    return {
        "final_answer": response.content,
        "messages": [f"[Synthesizer] Final answer ready"],
    }


def route_after_plan(state: AgentState) -> str:
    if state.next_agent == "coder":
        return "coder"
    return "researcher"


def route_after_critic(state: AgentState) -> str:
    review_lower = state.critic_review.lower()
    if "approve" in review_lower or state.revision_count >= state.max_revisions:
        return "synthesize"
    if "revise" in review_lower:
        if state.code_output:
            return "coder"
        return "researcher"
    return "synthesize"


def build_workflow() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("planner", plan_node)
    graph.add_node("researcher", research_node)
    graph.add_node("coder", code_node)
    graph.add_node("critic", critic_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("planner")

    graph.add_conditional_edges("planner", route_after_plan, {"researcher": "researcher", "coder": "coder"})
    graph.add_edge("researcher", "coder")
    graph.add_edge("coder", "critic")
    graph.add_conditional_edges("critic", route_after_critic, {"synthesize": "synthesize", "coder": "coder", "researcher": "researcher"})
    graph.add_edge("synthesize", END)

    return graph.compile()


def run_workflow(user_request: str) -> AgentState:
    console.print(Panel(
        f"[bold white]{user_request}[/bold white]",
        title="🚀 AgenticFlow",
        border_style="bold cyan",
    ))

    workflow = build_workflow()
    initial_state = AgentState(user_request=user_request)
    final_state = workflow.invoke(initial_state)

    table = Table(title="📊 Workflow Summary", border_style="cyan")
    table.add_column("Phase", style="bold")
    table.add_column("Status", style="green")
    for msg in final_state["messages"]:
        parts = msg.split("] ", 1)
        agent = parts[0].strip("[") if len(parts) > 1 else "System"
        detail = parts[1] if len(parts) > 1 else msg
        table.add_row(agent, detail)
    console.print(table)

    console.print(Panel(
        final_state["final_answer"],
        title="✅ Final Answer",
        border_style="bold green",
    ))

    return final_state
