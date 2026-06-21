# AgenticFlow — 100% Open-Source Multi-Agent Platform

Learn agentic engineering hands-on with a fully local, zero-API-key multi-agent system.

## Open-Source Stack

| Layer | Tool | Purpose |
|-------|------|---------|
| LLM | **Ollama** (qwen2.5:7b) | Local inference — free, private |
| Embeddings | **sentence-transformers** | Local text embeddings |
| Memory | **ChromaDB** | Vector DB for agent RAG memory |
| Orchestration | **LangGraph** | State machine agent workflows |
| Web Search | **DuckDuckGo** | Free search, no API key |
| UI | **Streamlit** | Real-time agent dashboard |
| Terminal | **Rich** | Beautiful CLI output |
| API | **FastAPI** | Backend API layer |

## Agentic Patterns Demonstrated

1. **ReAct Loop** — Observe → Think → Act → Repeat
2. **Tool Use** — Agents call web search, code execution, file ops, memory
3. **Multi-Agent Collaboration** — Planner → Researcher → Coder → Critic
4. **Memory / RAG** — ChromaDB vector memory with semantic search
5. **Planning** — Task decomposition before execution
6. **Feedback Loops** — Critic reviews work, can request revisions
7. **State Machine Routing** — LangGraph orchestrates agent handoffs

## Quick Start

```bash
# 1. Activate the environment
source .venv/bin/activate

# 2. Make sure Ollama is running with the model
ollama pull qwen2.5:7b

# 3. Choose your mode:

# Interactive CLI chat
python main.py chat

# Full multi-agent workflow
python main.py workflow "Build a todo app in Python"

# Research-only mode
python main.py research "Best Python web frameworks 2025"

# Code-only mode
python main.py code "Create a sorting algorithm visualizer"

# Streamlit web dashboard
python main.py ui
```

## Project Structure

```
AgenticFlow/
├── main.py                 # CLI entry point (5 modes)
├── core/
│   ├── config.py           # Settings (Pydantic)
│   ├── llm.py              # Ollama LLM integration
│   └── memory.py           # ChromaDB vector memory
├── agents/
│   ├── base.py             # BaseAgent with ReAct loop
│   ├── planner.py          # Task decomposition agent
│   ├── researcher.py       # Web research agent
│   ├── coder.py            # Code generation agent
│   └── critic.py           # Quality review agent
├── tools/
│   ├── registry.py         # Tool discovery system
│   ├── web_search.py       # DuckDuckGo search
│   ├── code_runner.py      # Sandboxed Python execution
│   ├── file_ops.py         # File read/write/list
│   └── memory_tool.py      # ChromaDB store/search
├── graph/
│   └── workflow.py         # LangGraph state machine
├── ui/
│   └── app.py              # Streamlit dashboard
└── examples/
    ├── 01_single_agent.py  # Single agent + tools
    ├── 02_multi_agent.py   # Multi-agent pipeline
    ├── 03_langgraph_workflow.py  # LangGraph orchestration
    └── 04_memory_rag.py    # Vector memory + RAG
```

## Learning Path

Start with the examples in order:

1. **`examples/01_single_agent.py`** — Understand the ReAct loop and tool use
2. **`examples/02_multi_agent.py`** — See agents collaborate in a pipeline
3. **`examples/03_langgraph_workflow.py`** — Learn state machine orchestration
4. **`examples/04_memory_rag.py`** — Understand vector memory and RAG

Then explore the source code:
- `agents/base.py` — How the ReAct loop works
- `tools/` — How agents interact with the outside world
- `graph/workflow.py` — How LangGraph routes between agents

## Switching Models

Any Ollama model works. Pull and switch:

```bash
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull gemma3:4b
```

Set via environment variable or in the Streamlit sidebar:
```bash
AF_OLLAMA_MODEL=llama3.1:8b python main.py chat
```
