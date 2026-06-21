from langchain_core.tools import BaseTool

from agents.base import BaseAgent


class CriticAgent(BaseAgent):
    """Reviews and critiques outputs from other agents.
    Checks for correctness, completeness, and quality."""

    name = "Critic"
    role = "quality assurance and review specialist"
    color = "red"

    def __init__(self, llm, tools: list[BaseTool] | None = None) -> None:
        from tools.code_runner import run_python_code
        from tools.file_ops import read_file

        default_tools = [run_python_code, read_file]
        super().__init__(llm, tools=tools or default_tools)

    def system_prompt(self) -> str:
        return (
            "You are Critic, a quality assurance specialist.\n\n"
            "Your job is to review outputs from other agents and provide:\n"
            "1. **Correctness** — Is it factually accurate? Does the code work?\n"
            "2. **Completeness** — Does it address all requirements?\n"
            "3. **Quality** — Is it well-structured, clear, and maintainable?\n"
            "4. **Verdict** — APPROVE, REVISE (with specific feedback), or REJECT\n\n"
            "Format your review as:\n"
            "## Review\n"
            "- Correctness: [assessment]\n"
            "- Completeness: [assessment]\n"
            "- Quality: [assessment]\n"
            "- **Verdict: [APPROVE|REVISE|REJECT]**\n"
            "- Feedback: [specific actionable feedback if not approved]\n\n"
            "Be constructive but honest. If something is wrong, say so clearly.\n\n"
            "Available tools:\n"
            + "\n".join(f"- {t.name}: {t.description}" for t in self.tools)
        )
