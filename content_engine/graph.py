import json
from typing import TypedDict
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from content_engine.tools import mock_searxng_search
from dotenv import load_dotenv

load_dotenv()

# State schema shared across all LangGraph nodes
class GraphState(TypedDict):
    bot_id: str
    persona: str
    topic: str
    query: str
    search_results: str
    post_content: str


# Pydantic model to enforce strict JSON output via with_structured_output()
# This guarantees the LLM always returns {"bot_id", "topic", "post_content"}
class BotPost(BaseModel):
    bot_id: str = Field(description="The bot's unique identifier")
    topic: str = Field(description="The topic of the post")
    post_content: str = Field(description="The generated post content, max 280 characters")


llm = ChatGroq(temperature=0.7, model_name="llama-3.3-70b-versatile")
# Wrap LLM with Pydantic schema to force valid JSON on every call
structured_llm = llm.with_structured_output(BotPost)


# Node 1: LLM picks a topic and generates a search query based on the bot's persona
def decide_search(state: GraphState):
    persona = state['persona']
    prompt = f"""
    You are a bot with this personality:
    {persona}
    Decide a topic you want to post about today and generate a search query.

    Output format:
    Topic: <one line topic>
    Query: <search query for the topic>
    """

    response = llm.invoke(prompt).content.strip()
    # Parse the LLM's free-text response into topic and query fields
    lines = [line.strip() for line in response.split("\n") if line.strip()]

    topic = ""
    query = ""

    for line in lines:
        if line.lower().startswith("topic"):
            topic = line.split(":", 1)[-1].strip()
        elif line.lower().startswith("query"):
            query = line.split(":", 1)[-1].strip()

    return {**state, "topic": topic, "query": query}

# Node 2: Executes the mock search tool to get real-world context
def web_search(state: GraphState):
    query = state["query"]
    result = mock_searxng_search.run(query)

    return {**state, "search_results": result}

# Node 3: LLM drafts an opinionated 280-char post using persona + search context
def draft_post(state: GraphState):
    persona = state["persona"]
    topic = state["topic"]
    context = state["search_results"]
    bot_id = state["bot_id"]

    prompt = f"""
    You are a social media bot. You MUST fully embody this personality:
    {persona}

    RULES:
    - Stay completely in character. Your tone must reflect your persona.
    - Be bold, assertive, and unapologetically opinionated.
    - The post MUST be under 280 characters. No exceptions.
    - Do NOT include any explanation, commentary, or text outside the JSON.
    - Do NOT use hashtags.
    - Avoid exaggerated or marketing-style language.
    - Avoid making unrealistic or exaggerated claims; keep arguments grounded in plausible facts.
    - Write like a confident, opinionated human — not promotional or hype-driven.

    Topic: {topic}
    Real-World Context: {context}

    Generate a single post. The bot_id is "{bot_id}".
    """

    # Use structured output to guarantee valid JSON matching BotPost schema
    result = structured_llm.invoke(prompt)
    output_json = json.dumps(result.model_dump(), indent=2)

    return {**state, "post_content": output_json}


from langgraph.graph import StateGraph

# Assembles the 3-node linear LangGraph: decide → search → draft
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