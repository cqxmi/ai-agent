import string
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.agent.graph import clear_his, get_his, send,Context
# 调用
from langchain.messages import HumanMessage

# 🔥 定义路由（核心）
router = APIRouter(
    prefix="/chat",    # 所有接口前缀 /chat
    tags=["chat"]      # 文档里显示的分类
)

# 请求体模型
class ChatRequest(BaseModel):
    message: str
    user_id: str

class searchRequest(BaseModel):
    user_id: str

# 聊天接口
@router.post("/send")
async def send_message(req: ChatRequest):
        res = await send(req.user_id,req.message)
        return res['messages'][len(res['messages'])-1].content

# 拿历史记录
@router.get("/getHistory")
async def get_history(user_id:str):
        res = await get_his(user_id)
        his = res[0]['messages']
        return [
        {
        "role": item.type,
        "content": item.content
        }
        for item in his
        ]

# 清空历史记录
@router.get("/clearAll")
async def clear_all(user_id:str):
    return await clear_his(user_id)