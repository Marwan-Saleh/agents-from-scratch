"""
llm_config.py
=============
Shared, free-tier LLM configuration for all course modules.

This replaces the original notebooks' `init_chat_model("openai:gpt-4.1", ...)`
calls (which require a paid OpenAI key) with a config that supports two
100%-free options:

  1. OLLAMA  - runs a model fully locally, no API key, no cost. Default.
  2. GROQ    - a hosted API with a generous free tier (fast open models).

Toggle between them with a single environment variable: LLM_PROVIDER.

Usage
-----
    from llm_config import get_llm

    llm = get_llm()                       # uses LLM_PROVIDER / LLM_MODEL / LLM_TEMPERATURE env vars
    llm = get_llm(temperature=0.7)         # override temperature only
    llm = get_llm(model="llama3.1")        # override model only

Environment variables (see .env.example)
-----------------------------------------
LLM_PROVIDER      "ollama" (default) or "groq"
LLM_MODEL         model name for the chosen provider. Sensible defaults are
                   picked automatically if unset:
                     - ollama -> "llama3.1"
                     - groq   -> "llama-3.3-70b-versatile"
LLM_TEMPERATURE    default sampling temperature (default: 0.0)
OLLAMA_BASE_URL    base url for a local/remote Ollama server (default:
                   "http://localhost:11434")
GROQ_API_KEY       your free Groq API key (https://console.groq.com/keys)

Setup notes
-----------
Ollama:
    1. Install Ollama: https://ollama.com/download
    2. Pull a model:    `ollama pull llama3.1`
    3. Make sure the Ollama server is running (it starts automatically on
       most installs, or run `ollama serve`).

Groq:
    1. Create a free account at https://console.groq.com
    2. Generate an API key and put it in your `.env` file as GROQ_API_KEY.
"""

import os
from dotenv import load_dotenv

# Load environment variables from a .env file in the project root, if present.
load_dotenv(override=False)

DEFAULT_MODELS = {
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.1",
}


def get_llm(model: str | None = None, temperature: float | None = None, **kwargs):
    """Return a LangChain chat model configured for the selected provider."""

    provider = os.getenv("LLM_PROVIDER", "groq").lower().strip()

    if temperature is None:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))

    if provider == "groq":
        from langchain_groq import ChatGroq

        model_name = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS["groq"]

        return ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
            **kwargs,
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama

        model_name = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS["ollama"]
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        return ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url,
            **kwargs,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER='{provider}'. Use 'groq' or 'ollama'."
    )

def print_mermaid(graph, title: str = "Graph"):
    """Print the Mermaid.js representation of a compiled LangGraph graph.

    Copy/paste the printed text into https://mermaid.live (or a Markdown
    file/README that renders Mermaid) to view and print the graph diagram.
    """
    print(f"\n===== Mermaid diagram: {title} =====")
    try:
        print(graph.get_graph().draw_mermaid())
    except Exception as e:
        print(f"(Could not draw mermaid graph: {e})")
    print(f"===== end {title} =====\n")


if __name__ == "__main__":
    # Quick smoke test: `python llm_config.py`
    llm = get_llm()
    resp = llm.invoke("Say hello in five words.")
    print(resp.content)
