"""AgenticFlow — Streamlit Dashboard

Real-time multi-agent orchestration UI.
Run with: streamlit run ui/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

st.set_page_config(
    page_title="AgenticFlow",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "mode" not in st.session_state:
        st.session_state.mode = "multi_agent"


def get_configured_llm(provider, model, temperature, api_key=""):
    from core.llm import get_llm
    from core.config import settings

    if provider == "OpenRouter" and api_key:
        settings.openrouter_api_key = api_key
        settings.llm_provider = "openrouter"
        return get_llm(model=model, temperature=temperature, provider="openrouter")
    else:
        settings.llm_provider = "ollama"
        return get_llm(model=model, temperature=temperature, provider="ollama")


def run_multi_agent(prompt, llm):
    plan = research = code = review = None
    error = None

    with st.status("🚀 Multi-Agent Workflow Running...", expanded=True) as status:
        try:
            from agents.planner import PlannerAgent
            from agents.researcher import ResearcherAgent
            from agents.coder import CoderAgent
            from agents.critic import CriticAgent

            st.write("📋 **Step 1/4**: Planner is decomposing the task...")
            planner = PlannerAgent(llm)
            plan = planner.invoke(f"Create a plan for: {prompt}")
            st.write("✅ Plan created")

            st.write("🔍 **Step 2/4**: Researcher is gathering information...")
            researcher = ResearcherAgent(llm)
            research = researcher.invoke(
                f"Research for this plan:\n{plan}\n\nOriginal request: {prompt}"
            )
            st.write("✅ Research complete")

            st.write("💻 **Step 3/4**: Coder is implementing...")
            coder = CoderAgent(llm)
            code = coder.invoke(
                f"Implement based on:\nPlan: {plan}\nResearch: {research}\nRequest: {prompt}"
            )
            st.write("✅ Code generated")

            st.write("🔍 **Step 4/4**: Critic is reviewing...")
            critic = CriticAgent(llm)
            review = critic.invoke(
                f"Review this work:\nRequest: {prompt}\nPlan: {plan}\n"
                f"Research: {research}\nCode: {code}"
            )
            st.write("✅ Review complete")
            status.update(label="✅ Workflow Complete!", state="complete")

        except Exception as e:
            error = e
            status.update(label=f"❌ Error: {e}", state="error")

    if error:
        st.error(f"Workflow failed: {error}")
        return

    st.divider()
    if plan:
        with st.expander("📋 Plan", expanded=True):
            st.markdown(plan)
    if research:
        with st.expander("🔍 Research", expanded=True):
            st.markdown(research)
    if code:
        with st.expander("💻 Implementation", expanded=True):
            st.markdown(code)
    if review:
        with st.expander("🔍 Review", expanded=True):
            st.markdown(review)

    final = (
        f"## Results\n\n### Plan\n{plan}\n\n### Research\n{research}\n\n"
        f"### Implementation\n{code}\n\n### Review\n{review}"
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": final, "avatar": "🤖"}
    )


def run_single_agent(prompt, llm):
    from langchain_core.messages import HumanMessage

    with st.spinner("Thinking..."):
        response = llm.invoke([HumanMessage(content=prompt)])
    st.markdown(response.content)
    st.session_state.messages.append(
        {"role": "assistant", "content": response.content, "avatar": "🤖"}
    )


def run_researcher(prompt, llm):
    from agents.researcher import ResearcherAgent

    with st.spinner("🔍 Researching..."):
        researcher = ResearcherAgent(llm)
        result = researcher.invoke(prompt)
    st.markdown(result)
    st.session_state.messages.append(
        {"role": "assistant", "content": result, "avatar": "🔍"}
    )


def run_coder(prompt, llm):
    from agents.coder import CoderAgent

    with st.spinner("💻 Coding..."):
        coder = CoderAgent(llm)
        result = coder.invoke(prompt)
    st.markdown(result)
    st.session_state.messages.append(
        {"role": "assistant", "content": result, "avatar": "💻"}
    )


# --- Initialize ---
init_session_state()

# --- Sidebar ---
with st.sidebar:
    st.title("🤖 AgenticFlow")
    st.caption("Open-Source Multi-Agent Platform")

    st.divider()

    st.subheader("⚙️ LLM Provider")
    provider = st.radio(
        "Provider",
        ["Ollama (Local)", "OpenRouter (Cloud)"],
        index=0,
        captions=["Free, private, runs on your Mac", "Free tier, much smarter models"],
    )

    if "OpenRouter" in provider:
        api_key = st.text_input(
            "OpenRouter API Key",
            type="password",
            help="Get free key at https://openrouter.ai/keys",
        )
        model = st.selectbox(
            "Model",
            [
                "nvidia/nemotron-3-super-120b-a12b:free",
                "nousresearch/hermes-3-llama-3.1-405b:free",
                "meta-llama/llama-3.3-70b-instruct:free",
                "deepseek/deepseek-v4-flash:free",
                "google/gemma-4-31b-it:free",
                "minimax/minimax-m2.5:free",
            ],
            index=0,
        )
        provider_name = "OpenRouter"
    else:
        api_key = ""
        model = st.selectbox(
            "Ollama Model",
            ["qwen2.5:7b", "gemma3:4b", "llama3.1:8b", "mistral:7b"],
            index=0,
        )
        provider_name = "Ollama"

    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)

    st.divider()

    st.subheader("🎯 Mode")
    mode = st.radio(
        "Agent Mode",
        ["multi_agent", "single_agent", "researcher", "coder"],
        index=0,
        captions=[
            "Plan → Research → Code → Review",
            "Direct chat with the LLM",
            "Research agent with web search",
            "Coding agent with auto-execution",
        ],
    )
    st.session_state.mode = mode

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("📊 Stack")
    st.markdown(
        f"**🧠 LLM**: {provider_name} ({model.split('/')[-1]})\n"
        "**📦 Embeddings**: sentence-transformers\n"
        "**💾 Memory**: ChromaDB\n"
        "**🔀 Orchestration**: LangGraph\n"
        "**🔍 Search**: DuckDuckGo\n"
        "**🖥️ UI**: Streamlit"
    )

# --- Main Chat Area ---
st.header("💬 Chat")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=msg.get("avatar")):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything — agents will collaborate to help..."):
    st.session_state.messages.append({"role": "user", "content": prompt, "avatar": "👤"})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    llm = get_configured_llm(provider_name, model, temperature, api_key)

    with st.chat_message("assistant", avatar="🤖"):
        if st.session_state.mode == "multi_agent":
            run_multi_agent(prompt, llm)
        elif st.session_state.mode == "single_agent":
            run_single_agent(prompt, llm)
        elif st.session_state.mode == "researcher":
            run_researcher(prompt, llm)
        elif st.session_state.mode == "coder":
            run_coder(prompt, llm)
