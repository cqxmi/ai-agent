from dataclasses import dataclass
from langchain_openai import ChatOpenAI

from app.utils.config import CHAT_BASE_URL,API_KEY,MODE_NAME,REDIS_URL

from typing_extensions import TypedDict, Annotated
import operator
 
from langchain.messages import HumanMessage, SystemMessage, ToolMessage,AnyMessage

from typing import Literal
from langgraph.graph import StateGraph, START, END
from app.agent.tools import tools
import json

from langgraph.store.redis.aio import AsyncRedisStore  
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.runtime import Runtime  
import uuid

from app.agent.prompt import system_prompt

agent = None

model = ChatOpenAI(
      base_url=CHAT_BASE_URL,
      api_key=API_KEY,
      model=MODE_NAME,
      temperature=0.7
)

# 为 LLM 绑定工具
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

@dataclass
class Context:
    user_id: str

async def call_model(state: dict,runtime: Runtime):
    """
    LLM 节点
    """

    # =========================
    # 获取用户ID
    # =========================

    user_id = runtime.context.user_id

    namespace = ("memories", user_id)

    # =========================
    # 获取用户最近消息
    # =========================

    last_message = state["messages"][-1]

    # =========================
    # 搜索历史记忆
    # =========================

    memories = await runtime.store.asearch(
        namespace,
        query=str(last_message.content)
    )

    info = "\n".join(
        [
            d.value["data"]
            for d in memories
        ]
    )

    # =========================
    # system prompt
    # =========================

    system_msg = f"""{system_prompt}:{info}"""

    # =========================
    # 记忆写入
    # =========================

    if "remember" in last_message.content.lower():

        await runtime.store.aput(
            namespace,
            str(uuid.uuid4()),
            {
                "data": last_message.content
            }
        )

    # =========================
    # 调用模型 + tools
    # =========================

    response = await model_with_tools.ainvoke(
        [
            SystemMessage(content=system_msg)
        ] + state["messages"]
    )

    # =========================
    # 返回消息
    # =========================

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }

async def tool_node(state: dict):
    """执行工具调用"""

    result = []

    for tool_call in state["messages"][-1].tool_calls:

        tool = tools_by_name[tool_call["name"]]

        observation = await tool.ainvoke(tool_call["args"])

        result.append(
            ToolMessage(
                content=json.dumps(
                    observation,
                    ensure_ascii=False
                ),
                tool_call_id=tool_call["id"]
            )
        )

    return {
        "messages": result
    }

def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """根据 LLM 是否进行了工具调用来决定是继续循环还是停止"""

    messages = state["messages"]
    last_message = messages[-1]

    # 如果 LLM 进行了工具调用，则执行操作
    if last_message.tool_calls:
        return "tool_node"

    # 否则，我们停止（回复用户）
    return END

async def init_graph():
    global agent
    async with (
        AsyncRedisStore.from_conn_string(REDIS_URL) as store,
        AsyncRedisSaver.from_conn_string(REDIS_URL) as checkpointer,
    ):
        builder = StateGraph(MessagesState, context_schema=Context)

        # ===== 你的原始节点 =====
        builder.add_node("llm_call", call_model)
        builder.add_node("tool_node", tool_node)

        builder.add_edge(START, "llm_call")

        builder.add_conditional_edges(
            "llm_call",
            should_continue,
            ["tool_node", END]
        )

        builder.add_edge("tool_node", "llm_call")
        # ===== 关键整合点 =====
        agent = builder.compile(
            checkpointer=checkpointer,
            store=store,
        )

# 发消息
async def send(user_id,message):
    config = {"configurable": {"thread_id": user_id}}
    context = Context(user_id=user_id)

    return await agent.ainvoke(
            {"messages": [HumanMessage(content=message)]},
            config=config, 
            context=context
        )

# 拿历史记录
async def get_his(user_id):
    config = {"configurable":{"thread_id":user_id}}

    return await agent.aget_state(config)

# 清空历史记录
async def clear_his(user_id):
    if agent.checkpointer:
        await agent.checkpointer.adelete_thread(user_id)
    else:
        return False

    if agent.store:
        namespace = ("memories", user_id)
        memories = await agent.store.asearch(namespace, query="")
        for m in memories:
            await agent.store.adelete(m.key)
    else:
        return False

    return True
