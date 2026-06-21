"""Example 1: Single Agent with Tool Use

This is the simplest agentic pattern — one agent with tools.
The agent follows the ReAct (Reason + Act) loop:
  1. Observe the user's request
  2. Think about what tool to use
  3. Act by calling the tool
  4. Observe the result
  5. Repeat or respond

Open-source stack: Ollama + LangChain
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from core.llm import get_llm
from agents.researcher import ResearcherAgent

console = Console()

console.print("[bold cyan]Example 1: Single Agent with Tool Use[/bold cyan]\n")
console.print("[dim]This agent can search the web and store/recall memories.[/dim]\n")

llm = get_llm()
agent = ResearcherAgent(llm)

result = agent.invoke(
    "What are the top 3 open-source LLM frameworks for building agents in 2025? "
    "Search the web and summarize your findings."
)

console.print(f"\n[bold green]Agent output length: {len(result)} chars[/bold green]")
