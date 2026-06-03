"""
app02 — RAG 问答查询接口
提供 POST /retrieve 接口，接收用户问题和 session_id，返回 RAG 回答
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agent_practice.rag.rag import RagService
from agent_practice.utils.logger_handler import logger


# ── 请求体校验模型 ──────────────────────────────────────────
# Pydantic 自动校验 JSON body 的字段类型和必填，比手写 if/else 更规范
class QueryRequest(BaseModel):
    session_id: str   # 用户会话标识（必填）
    query: str        # 用户问题（必填）


# ── 回答响应模型 ────────────────────────────────────────────
# 接口返回值固定结构，前端可以信赖这个格式
class QueryResponse(BaseModel):
    answer: str       # RAG 生成的回答文本
    metadata: str
    session_id: str   # 原会话 ID，便于前端追踪


# ── 路由注册 ────────────────────────────────────────────────
rag = RagService()
app02 = APIRouter(prefix="/api", tags=["RAG问答"])


@app02.post("/retrieve", response_model=QueryResponse)
def retrieve(request: QueryRequest):
    """
    接收用户问题，通过 RAG 链检索知识库并返回回答

    请求示例：
        POST /api/retrieve
        {
            "session_id": "user_001",
            "query": "机器人无法开机怎么办"
        }

    返回示例：
        {
            "answer": "请检查……",
            "session_id": "user_001"
        }
    """

    # ── 参数校验（兜底） ──────────────────────────────────
    # Pydantic 已经保证了字段存在，但空字符串需要额外检查
    if not request.session_id.strip():
        logger.warning("【RAG查询】session_id 为空")
        raise HTTPException(status_code=400, detail="session_id 不能为空")

    if not request.query.strip():
        logger.warning("【RAG查询】query 为空")
        raise HTTPException(status_code=400, detail="查询内容不能为空")

    # ── 调用 RAG ─────────────────────────────────────────
    session_config = {"configurable": {"session_id": request.session_id}}

    try:
        logger.info(
            "【RAG查询】开始  session=%s  query=%s",
            request.session_id, request.query
        )

        # invoke 返回的是 LLM 回答字符串
        answer = rag.chain.invoke({"input": request.query}, session_config)

        # 从 rag 模块读取最近一次检索的元数据
        from agent_practice.rag import rag as rag_module
        metadata_str = "\n".join(
            f"[来源:{m.get('source','未知')}]  操作人:{m.get('operator','-')}  时间:{m.get('create_time','-')}"
            for m in rag_module.last_retrieved_metadata
        ) if rag_module.last_retrieved_metadata else ""

        logger.info(
            "【RAG查询】完成  session=%s  answer_len=%d",
            request.session_id, len(answer)
        )

        return QueryResponse(answer=answer, metadata=metadata_str, session_id=request.session_id)

    except Exception as e:
        logger.error(
            "【RAG查询】失败  session=%s  error=%s",
            request.session_id, str(e), exc_info=True
        )
        # exc_info=True 会把完整堆栈打到日志文件，方便排查
        raise HTTPException(status_code=500, detail=f"查询失败，请稍后重试")
