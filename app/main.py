from fastapi import FastAPI
from fastapi.routing import asynccontextmanager
from app.api.chat import router as chat_router
from app.agent.graph import init_graph

# 导入抽离的中间件
from app.api.index import (global_response_wrapper)

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_graph()
    yield

app = FastAPI(lifespan=lifespan)

# 挂载全局响应中间件
app.middleware("http")(global_response_wrapper)

app.include_router(chat_router)