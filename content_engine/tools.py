from langchain.tools import tool

@tool
def mock_search(query: str) -> str:
    """Returns mock news headlines based on query keywords."""
    query = query.lower()
    if "crypto" in query:
        return "Bitcoin hits new all-time high amid ETF approvals"
    elif "ai" in query:
        return "OpenAI releases new model impacting software jobs"
    elif "market" in query or "interest" in query:
        return "Federal Reserve signals potential rate hikes"
    else:
        return "No relevant news found"