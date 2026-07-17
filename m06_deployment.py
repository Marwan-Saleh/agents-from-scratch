import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(override=False)

from llm_config import print_mermaid


def visualize_all_deployed_graphs():
    """Import and print the Mermaid diagram for every graph exposed in
    langgraph.json, so you can confirm your deployment structure and study
    each graph's shape before running `langgraph dev`."""

    # Module 1 - LangGraph 101
    from email_assistant.langgraph_101 import app as langgraph101_app
    print_mermaid(langgraph101_app, "langgraph101 (Module 1)")

    # Module 2 - Building Agents
    from email_assistant.email_assistant import email_assistant as email_assistant_graph
    print_mermaid(email_assistant_graph, "email_assistant (Module 2)")

    # Module 4 - Human-in-the-Loop
    from email_assistant.email_assistant_hitl import email_assistant as email_assistant_hitl_graph
    print_mermaid(email_assistant_hitl_graph, "email_assistant_hitl (Module 4)")

    # Module 5 - Memory
    from email_assistant.email_assistant_hitl_memory import email_assistant as email_assistant_memory_graph
    print_mermaid(email_assistant_memory_graph, "email_assistant_hitl_memory (Module 5)")

    # cron.py - scheduled ingestion graph
    try:
        from email_assistant.cron import graph as cron_graph
        print_mermaid(cron_graph, "cron")
    except Exception as e:
        print(f"(Skipping cron graph - likely needs Gmail credentials: {e})")


if __name__ == "__main__":
    print("Studying and verifying the deployment configuration for Modules 1-5...")
    print(f"langgraph.json graphs are served from: {os.path.dirname(__file__)}")
    visualize_all_deployed_graphs()
    print(
        "\nAll good. From this project root, run `langgraph dev` to start the "
        "local server and open LangSmith Studio to visually trace, time-travel, "
        "and test each of the graphs above."
    )
