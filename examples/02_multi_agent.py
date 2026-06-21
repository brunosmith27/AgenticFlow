"""Example 2: Multi-Agent Collaboration

Multiple specialized agents work together on a task:
  Planner → Researcher → Coder → Critic

Each agent has different tools and expertise. The output of one
feeds into the next. This is the "assembly line" pattern.

Open-source stack: Ollama + LangChain + DuckDuckGo
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from core.llm import get_llm
from agents import PlannerAgent, ResearcherAgent, CoderAgent, CriticAgent

console = Console()

console.print("[bold cyan]Example 2: Multi-Agent Collaboration[/bold cyan]\n")

llm = get_llm()

task = "Create a Python function that fetches the current weather for a city using a free API"

console.print(Panel(task, title="Task", border_style="white"))

# Step 1: Plan
console.print("\n[magenta]━━━ Step 1: Planning ━━━[/magenta]")
planner = PlannerAgent(llm)
plan = planner.invoke(f"Create a plan for: {task}")

# Step 2: Research
console.print("\n[green]━━━ Step 2: Research ━━━[/green]")
researcher = ResearcherAgent(llm)
research = researcher.invoke(f"Research for: {task}\n\nPlan:\n{plan}")

# Step 3: Code
console.print("\n[blue]━━━ Step 3: Coding ━━━[/blue]")
coder = CoderAgent(llm)
code = coder.invoke(
    f"Implement this:\nTask: {task}\nPlan: {plan}\nResearch: {research}"
)

# Step 4: Review
console.print("\n[red]━━━ Step 4: Review ━━━[/red]")
critic = CriticAgent(llm)
review = critic.invoke(
    f"Review:\nTask: {task}\nCode: {code}"
)

console.print(Panel("[bold green]Multi-agent workflow complete![/bold green]", border_style="green"))
