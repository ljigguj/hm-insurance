from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.agents.orchestrator import init_insurance_orchestrator
from app.core.exceptions import ApplicationError
from app.core.logging import configure_logging, get_logger
from app.core.config import settings
import uvicorn
from contextlib import asynccontextmanager
import sys
from app.infra.checkpointer import (
    close_checkpointer,
    init_checkpointer,
)
from app.agents.insurance_advisor import init_insurance_agent
from app.modules.auth.router import router as auth_router
from app.modules.chat.router import router as chat_router
from app.modules.insurance_plan.router import router as insurance_plan_router
from app.modules.memory.router import router as memory_router
from app.modules.memory.models import UserProfile
#日志配置
configure_logging(settings.logging.level)
#获取日志记录器
logger = get_logger(__name__) #日志名称就为app.main

#初始化生命周期钩子

# 生命周期管理（预留）
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"【{settings.app.name}】应用启动中...")
    from app.infra.database import check_database, close_database, engine
    from app.rag import close_rag  # 导入模块就会初始化
    try:
        # 1.检查业务数据库连接
        await check_database()
        # 现有部署不会重新执行 Docker init 脚本，只补建缺失的画像表。
        async with engine.begin() as conn:
            await conn.run_sync(UserProfile.__table__.create, checkfirst=True)
        # 2.初始化Checkpointer
        checkpointer = await init_checkpointer()
        # 3.初始化保险顾问Agent
        app.state.agent = init_insurance_orchestrator(checkpointer)

        yield
    finally:
        logger.info("应用关闭中... ")
        # 4.关闭RAG资源
        close_rag()
        # 5.关闭Checkpointer连接池
        await close_checkpointer()
        # 6.关闭SQLAlchemy连接池
        await close_database()

#初始化FastAPI
app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan,
)
#注册全局异常处理器：
@app.exception_handler(ApplicationError)
async def handle_application_error(
    request: Request,
    exc: ApplicationError, # 捕获到的异常（这里用自定义异常基类捕获，所有业务异常都会匹配到）
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code, # 异常中自带status
        content={
            "code": exc.code,        # 异常中自带code
            "message": exc.message,  # 异常中自带message
        },
    )


#注册产品路由
from app.modules.product.router import router as product_router
app.include_router((product_router))

#注册会话路由
from app.modules.chat_threads.router import router as chat_thread_router

app.include_router(chat_thread_router)
#注册对话路由
app.include_router(chat_router)
app.include_router(auth_router)
app.include_router(insurance_plan_router)
app.include_router(memory_router)
#测试接口，健康检查
@app.get("/healthy", summary="健康检查接口") #当异步函数通过 await 等待网络请求、数据库等操作时，程序可以利用等待的时间处理其他请求。
async def healthy() -> dict[str,str]:
    logger.info("健康检测接口正常调用")
    return {"status":"ok"}


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=False,
        loop= "asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )
