from typing import TypedDict
from langchain_groq import ChatGroq
from content_engine.tools import mock_search
from dotenv import load_dotenv

load_dotenv()

class GraphState(TypedDict):
    bot_id: str
    persona: str
    topic: str
    query: str
    search_results: str
    post_content: str

llm = ChatGroq(temperature=0.7, model_name="llama-3.3-70b-versatile")

def decide_search(state: GraphState):
    persona = state['persona']
    prompt = f"""
    You are a bot with this personility:
    {persona}
    Decide a topic you want to post about today and generate a search query.

    Output format:
    Topic: <one line topic>
    Query: <search query for the topic>
    """

    response = llm.invoke(prompt).content.strip()
    # Simple Parsing
    lines = [line.strip() for line in response.split("\n") if line.strip()]

    topic = ""
    query = ""

    for line in lines:
        if line.lower().startswith("topic"):
            topic = line.split(":", 1)[-1].strip()
        elif line.lower().startswith("query"):
            query = line.split(":", 1)[-1].strip()

    return {**state, "topic": topic, "query": query}

def web_search(state: GraphState):
    query = state["query"]
    result = mock_search.run(query)

    return {**state, "search_results": result}

def draft_post(state:GraphState):
    persona = state["persona"]
    topic = state["topic"]
    context = state["search_results"]
    bot_id = state["bot_id"]

    prompt = f"""
    You are a bot with this personality:
    {persona}

    Topic: {topic}
    Context: {context}

    Write a strong opinionated post (max 280 characters).

    Output STRICT JSON:
    {{
      "bot_id": "{bot_id}",
      "topic": "...",
      "post_content": "..."
    }}
    """

    response = llm.invoke(prompt).content.strip()
    
    return {**state, "post_content": response}


from langgraph.graph import StateGraph

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("decide", decide_search)
    graph.add_node("search", web_search)
    graph.add_node("draft", draft_post)

    graph.set_entry_point("decide")

    graph.add_edge("decide", "search")
    graph.add_edge("search", "draft")

    graph.set_finish_point("draft")

    return graph.compile()