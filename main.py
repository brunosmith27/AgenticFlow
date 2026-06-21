"""AgenticFlow — CLI Entry Point

Run modes:
  python main.py chat          — Interactive chat with multi-agent system
  python main.py workflow      — Run a one-shot multi-agent workflow
  python main.py research      — Research-only mode
  python main.py code          — Code-only mode
  python main.py ui            — Launch Streamlit dashboard
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

console = Console()


def print_banner():
    console.print(Panel.fit(
        "[bold cyan]AgenticFlow[/bold cyan] — 100% Open-Source Multi-Agent Platform\n\n"
        "[dim]Stack: Ollama + LangGraph + ChromaDB + DuckDuckGo + sentence-transformers[/dim]\n"
        "[dim]Patterns: ReAct Loop • Tool Use • Multi-Agent • Memory • Planning • Critic[/dim]",
        border_style="cyan",
    ))


def interactive_chat():
    from core.llm import get_llm
    from agents import PlannerAgent, ResearcherAgent, CoderAgent, CriticAgent

    print_banner()
    console.print("[bold green]Interactive Multi-Agent Chat[/bold green]")
    console.print("[dim]Type 'quit' to exit, 'mode <name>' to switch agents[/dim]\n")

    llm = get_llm()
    agents = {
        "planner": PlannerAgent(llm),
        "researcher": ResearcherAgent(llm),
        "coder": CoderAgent(llm),
        "critic": CriticAgent(llm),
    }
    current_agent = "researcher"

    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
        except (KeyboardInterrupt, EOFError):
            break

        if user_input.lower() in ("quit", "exit", "q"):
            break

        if user_input.lower().startswith("mode "):
            name = user_input.split(" ", 1)[1].strip().lower()
            if name in agents:
                current_agent = name
                console.print(f"[yellow]Switched to {name} agent[/yellow]")
            else:
                console.print(f"[red]Unknown agent. Available: {', '.join(agents.keys())}[/red]")
            continue

        if user_input.lower() == "agents":
            for name, agent in agents.items():
                marker = " ← active" if name == current_agent else ""
                console.print(f"  [{agent.color}]{name}[/{agent.color}]: {agent.role}{marker}")
            continue

        agents[current_agent].invoke(user_input)

    console.print("\n[dim]Goodbye![/dim]")


def run_workflow():
    from graph.workflow import run_workflow as _run

    print_banner()
    request = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else Prompt.ask("[bold]Enter your request[/bold]")
    _run(request)


def run_research():
    from core.llm import get_llm
    from agents import ResearcherAgent

    print_banner()
    llm = get_llm()
    agent = ResearcherAgent(llm)
    query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else Prompt.ask("[bold]Research query[/bold]")
    agent.invoke(query)


def run_code():
    from core.llm import get_llm
    from agents import CoderAgent

    print_banner()
    llm = get_llm()
    agent = CoderAgent(llm)
    task = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else Prompt.ask("[bold]Coding task[/bold]")
    agent.invoke(task)


def launch_ui():
    import subprocess
    ui_path = Path(__file__).parent / "ui" / "app.py"
    subprocess.run(["streamlit", "run", str(ui_path)], cwd=str(Path(__file__).parent))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "chat"

    commands = {
        "chat": interactive_chat,
        "workflow": run_workflow,
        "research": run_research,
        "code": run_code,
        "ui": launch_ui,
    }

    if command in commands:
        commands[command]()
    else:
        console.print(f"[red]Unknown command: {command}[/red]")
        console.print(f"Available: {', '.join(commands.keys())}")
