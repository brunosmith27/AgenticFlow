"""Example 3: LangGraph Orchestrated Workflow

This uses LangGraph to create a state machine that automatically
routes between agents. Key features:
  - Conditional routing (planner decides which agent goes next)
  - Feedback loops (critic can send work back for revision)
  - Shared state (all agents read/write the same state)

This is the most advanced pattern — production agent systems use this.

Open-source stack: Ollama + LangGraph + ChromaDB + DuckDuckGo
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from graph.workflow import run_workflow

console = Console()

console.print("[bold cyan]Example 3: LangGraph Orchestrated Workflow[/bold cyan]\n")
console.print("[dim]Agents are orchestrated by a state machine with conditional routing.[/dim]\n")

result = run_workflow(
    "Research the best practices for building REST APIs in Python "
    "and create a simple FastAPI example with proper error handling"
)

console.print(f"\n[bold green]Workflow completed with {len(result['messages'])} agent actions[/bold green]")
