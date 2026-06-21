from langchain_core.tools import tool
from duckduckgo_search import DDGS


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web using DuckDuckGo. Returns titles, URLs, and snippets for the query."""
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return "No results found."
        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(
                f"{i}. **{r['title']}**\n   URL: {r['href']}\n   {r['body']}"
            )
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Search failed: {e}"


@tool
def web_news_search(query: str, max_results: int = 5) -> str:
    """Search recent news using DuckDuckGo. Returns latest news articles for the query."""
    try:
        results = DDGS().news(query, max_results=max_results)
        if not results:
            return "No news found."
        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(
                f"{i}. **{r['title']}**\n   Source: {r['source']} | {r['date']}\n   {r['body']}"
            )
        return "\n\n".join(formatted)
    except Exception as e:
        return f"News search failed: {e}"
