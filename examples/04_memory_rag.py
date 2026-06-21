"""Example 4: Agent Memory with RAG (Retrieval-Augmented Generation)

Agents can store and retrieve knowledge using ChromaDB vector memory.
This demonstrates:
  - Storing research findings for later use
  - Retrieving relevant context before answering
  - Building up knowledge over multiple interactions

Open-source stack: Ollama + ChromaDB + sentence-transformers
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from core.memory import MemoryStore

console = Console()

console.print("[bold cyan]Example 4: Agent Memory with RAG[/bold cyan]\n")

store = MemoryStore()

# Store some knowledge
console.print("[yellow]Storing knowledge...[/yellow]")
docs = [
    ("LangGraph is a library for building stateful multi-agent workflows with LLMs. "
     "It uses a graph-based approach where nodes are agents and edges define transitions.",
     "framework"),
    ("ChromaDB is an open-source vector database designed for AI applications. "
     "It stores embeddings and supports similarity search for RAG pipelines.",
     "database"),
    ("The ReAct pattern combines reasoning and acting in LLM agents. "
     "The agent thinks step-by-step, decides on an action, observes the result, and repeats.",
     "pattern"),
    ("Ollama runs large language models locally on your machine. "
     "It supports models like Llama, Qwen, Gemma, and Mistral without needing API keys.",
     "tool"),
    ("sentence-transformers provides pre-trained models for generating text embeddings. "
     "The all-MiniLM-L6-v2 model is a good balance of speed and quality for RAG.",
     "tool"),
]

for text, category in docs:
    store.store(text, metadata={"category": category})
    console.print(f"  [dim]Stored: {text[:60]}...[/dim]")

console.print(f"\n[green]Total memories: {store.count()}[/green]\n")

# Search for relevant knowledge
queries = [
    "How do I build multi-agent systems?",
    "What database should I use for AI embeddings?",
    "How do agents decide what to do next?",
]

for query in queries:
    console.print(Panel(query, title="Query", border_style="cyan"))
    results = store.search(query, top_k=2)
    for r in results:
        console.print(f"  [green]Score: {r['score']:.2f}[/green] [{r['metadata']['category']}]")
        console.print(f"  {r['text'][:100]}...\n")
