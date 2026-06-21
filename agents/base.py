from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import BaseTool
from rich.console import Console
from rich.panel import Panel

console = Console()


class BaseAgent:
    """Base agent implementing the ReAct (Reason + Act) pattern.

    Every agent has: a role, a system prompt, tools, and an LLM.
    The observe-think-act loop is the fundamental agentic pattern."""

    name: str = "base"
    role: str = "assistant"
    color: str = "cyan"

    def __init__(self, llm: ChatOllama, tools: list[BaseTool] | None = None) -> None:
        self.llm = llm
        self.tools = tools or []
        if self.tools:
            self.llm_with_tools = llm.bind_tools(self.tools)
        else:
            self.llm_with_tools = llm
        self.message_history: list = []

    def system_prompt(self) -> str:
        tool_desc = ""
        if self.tools:
            tool_desc = "\n\nAvailable tools:\n"
            for t in self.tools:
                tool_desc += f"- {t.name}: {t.description}\n"
        return (
            f"You are {self.name}, a specialized {self.role}.\n"
            f"Think step-by-step. Use tools when they would help.\n"
            f"Be concise and actionable in your responses."
            f"{tool_desc}"
        )

    def invoke(self, user_input: str) -> str:
        console.print(
            Panel(f"[bold]{user_input}[/bold]", title=f"🤖 {self.name}", border_style=self.color)
        )

        messages = [
            SystemMessage(content=self.system_prompt()),
            *self.message_history,
            HumanMessage(content=user_input),
        ]

        response = self.llm_with_tools.invoke(messages)

        if hasattr(response, "tool_calls") and response.tool_calls:
            return self._handle_tool_calls(messages, response)

        self.message_history.append(HumanMessage(content=user_input))
        self.message_history.append(response)

        console.print(f"[{self.color}]{response.content}[/{self.color}]")
        return response.content

    def _handle_tool_calls(self, messages: list, response: AIMessage) -> str:
        from langchain_core.messages import ToolMessage

        messages.append(response)
        tool_map = {t.name: t for t in self.tools}

        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            console.print(f"  [yellow]🔧 {self.name} → {tool_name}({tool_args})[/yellow]")

            if tool_name in tool_map:
                result = tool_map[tool_name].invoke(tool_args)
            else:
                result = f"Tool '{tool_name}' not found"

            console.print(f"  [dim]   ↳ {str(result)[:200]}[/dim]")
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        final = self.llm_with_tools.invoke(messages)
        self.message_history.append(HumanMessage(content=messages[1].content if len(messages) > 1 else ""))
        self.message_history.append(final)

        console.print(f"[{self.color}]{final.content}[/{self.color}]")
        return final.content
