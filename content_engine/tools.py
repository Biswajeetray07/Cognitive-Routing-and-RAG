from langchain.tools import tool

# Mock tool simulating a SearXNG web search.
# Returns hardcoded headlines based on keyword matching to provide
# deterministic real-world context for the content engine.
@tool
def mock_searxng_search(query: str) -> str:
    """Returns mock news headlines based on query keywords."""
    query = query.lower()
    # Match keywords to simulate topic-relevant search results
    if "crypto" in query:
        return "Bitcoin hits new all-time high amid regulatory ETF approvals"
    elif "ai" in query:
        return "OpenAI releases new model impacting software jobs"
    elif "market" in query or "interest" in query:
        return "Federal Reserve signals potential rate hikes"
    else:
        return "No relevant news found"