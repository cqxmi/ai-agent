from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from app.utils.config import TAVILY_API_KEY
from pypdf import PdfReader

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

@tool
def read_pdf(file_path: str) -> str:
    """读取本地PDF文件，返回全部文本内容
    
    参数：
        file_path: PDF文件路径
    """
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        return f"读取PDF失败: {str(e)}"

# 🚀 tools 数组
tools = [
    internet_search,
    read_pdf
]