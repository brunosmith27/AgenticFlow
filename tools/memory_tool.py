from langchain_core.tools import tool


_memory_store = None


def _get_store():
    global _memory_store
    if _memory_store is None:
        from core.memory import MemoryStore
        _memory_store = MemoryStore()
    return _memory_store


@tool
def store_memory(text: str, category: str = "general") -> str:
    """Store information in long-term memory for future retrieval.
    Use this to remember research findings, decisions, code snippets, or any
    important context that should persist across conversations."""
    store = _get_store()
    doc_id = store.store(text, metadata={"category": category})
    count = store.count()
    return f"Stored in memory (id={doc_id[:8]}...). Total memories: {count}"


@tool
def search_memory(query: str, top_k: int = 3) -> str:
    """Search long-term memory for relevant past information.
    Use this before starting work to check what was previously learned or decided."""
    store = _get_store()
    results = store.search(query, top_k=top_k)
    if not results:
        return "No relevant memories found."
    formatted = []
    for i, r in enumerate(results, 1):
        score = f"{r['score']:.2f}"
        cat = r["metadata"].get("category", "general")
        formatted.append(f"{i}. [{cat}] (relevance: {score})\n   {r['text']}")
    return "\n\n".join(formatted)
