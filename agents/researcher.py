from langchain_core.tools import BaseTool

from agents.base import BaseAgent


class ResearcherAgent(BaseAgent):
    """Web research and information gathering specialist.
    Uses DuckDuckGo search and memory to find and synthesize information."""

    name = "Researcher"
    role = "web research and information synthesis specialist"
    color = "green"

    def __init__(self, llm, tools: list[BaseTool] | None = None) -> None:
        from tools.web_search import web_search, web_news_search
        from tools.memory_tool import store_memory, search_memory

        default_tools = [web_search, web_news_search, store_memory, search_memory]
        super().__init__(llm, tools=tools or default_tools)

    def system_prompt(self) -> str:
        return (
            "You are Researcher, a web research specialist.\n\n"
            "Your workflow:\n"
            "1. First check memory for existing knowledge (search_memory)\n"
            "2. Search the web for current information (web_search)\n"
            "3. Synthesize findings into clear, structured summaries\n"
            "4. Store important findings in memory for future use (store_memory)\n\n"
            "Always cite your sources. Be thorough but concise.\n"
            "If you find conflicting information, note the discrepancy.\n\n"
            "Available tools:\n"
            + "\n".join(f"- {t.name}: {t.description}" for t in self.tools)
        )
