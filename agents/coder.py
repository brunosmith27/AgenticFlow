import re

from langchain_core.tools import BaseTool
from rich.console import Console

from agents.base import BaseAgent

console = Console()


class CoderAgent(BaseAgent):
    """Code generation, execution, and file management specialist.
    Writes code, runs it in a sandbox, and iterates on errors.

    Uses auto-execution: if the model writes a Python code block but doesn't
    call the tool, we extract and run it automatically. This makes it reliable
    with smaller models that struggle with native tool calling."""

    name = "Coder"
    role = "code generation and software engineering specialist"
    color = "blue"

    def __init__(self, llm, tools: list[BaseTool] | None = None) -> None:
        self.llm = llm
        self.llm_with_tools = llm
        self.tools = []
        self.message_history = []

    def system_prompt(self) -> str:
        return (
            "You are Coder, a software engineering specialist.\n\n"
            "Write complete, runnable Python code for every request.\n"
            "Put your code in a ```python code block.\n"
            "Only use standard library + numpy + scipy (no matplotlib, pandas, or other libs).\n"
            "Always include print() statements so the output is visible.\n"
            "For ASCII charts/histograms, build them with string manipulation.\n"
        )

    def invoke(self, user_input: str) -> str:
        from tools.code_runner import run_python_code

        response = super().invoke(user_input)

        if not self._has_tool_calls(response):
            code = self._extract_python_code(response)
            if code:
                console.print(f"  [yellow]🔧 Auto-executing extracted code...[/yellow]")
                result = run_python_code.invoke({"code": code})
                console.print(f"  [green]📤 Execution result:[/green]\n{result}")
                response += f"\n\n**Execution Output:**\n```\n{result}\n```"

        return response

    def _has_tool_calls(self, response: str) -> bool:
        return "STDOUT:" in response or "STDERR:" in response or "Exit code:" in response

    def _extract_python_code(self, text: str) -> str | None:
        pattern = r"```python\s*\n(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            longest = max(matches, key=len)
            if len(longest.strip()) > 20:
                return longest.strip()
        return None
