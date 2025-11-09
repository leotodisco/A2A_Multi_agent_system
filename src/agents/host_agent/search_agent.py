from langchain_ollama import OllamaLLM
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_community.tools import DuckDuckGoSearchRun

search = DuckDuckGoSearchRun()


class AgentState(TypedDict):
    query: str
    results: List[str]
    summary: str


llm = OllamaLLM(model="qwen2.5:0.5b", base_url="http://127.0.0.1:11434")


def perform_search(state: AgentState) -> AgentState:
    """Searches the web"""
    print("Performing web search...")
    results = search.invoke(state["query"])
    return {"query": state["query"], "results": results}


def summarize_results(state: AgentState) -> AgentState:
    """Summarize search results"""
    print("Summarizing results...")
    search_results = "\n".join(state["results"])
    prompt = f"""Given the user request {state["query"]}; summarize the following web search results: {search_results}. You must be direct in your reponse, do not add any introductive text, but respond to the user request."""
    summary = llm.invoke(prompt)
    return {"query": state["query"], "results": state["results"], "summary": summary}


graph = StateGraph(AgentState)


graph.add_node("search", perform_search)
graph.add_node("summarize", summarize_results)

graph.set_entry_point("search")
graph.add_edge("search", "summarize")
graph.add_edge("summarize", END)

agent = graph.compile()


if __name__ == "__main__":
    query = input("Cosa vuoi cercare su DuckDuckGo? ")
    state = {"query": query, "results": []}
    final_state = agent.invoke(state)
    print("\n🔍 Risultati finali:")
    print(final_state["summary"])

