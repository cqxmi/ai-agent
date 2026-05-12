from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from app.utils.config import TAVILY_API_KEY

# 定义工具
@tool
async def internet_search(
    query: str,
    max_results: int = 5,
    topic: str = "general",
    include_raw_content: bool = False
):
    """
    Run a web search.

    Args:
        query: The search query
        max_results: Maximum number of results to return
        topic: Search topic category
        include_raw_content: Whether to include raw content
    """

    tavily = TavilySearchResults(
        max_results=max_results,
        tavily_api_key=TAVILY_API_KEY,
        include_raw_content=include_raw_content,
        topic=topic
    )

    result = await tavily.ainvoke({
        "query": query
    })

    return result

# 🚀 tools 数组
tools = [
    internet_search
]