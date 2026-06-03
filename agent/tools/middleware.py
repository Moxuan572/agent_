"""
Agent 监控中间件 — 基于 LangChain 的 BaseCallbackHandler

替代原有不存在 API 的 middleware 方案，通过标准回调机制实现:
  - 工具调用前/后的日志监控
  - model 调用前的日志
  - （动态提示词切换逻辑移到了 react_agent.py 中）
"""

from langchain_core.callbacks import BaseCallbackHandler
from agent_practice.utils.logger_handler import logger


class AgentMonitorCallback(BaseCallbackHandler):
    """
    自定义回调处理器，挂在 agent.stream() 的 config["callbacks"] 上。
    LangChain 会在工具 / LLM 调用前后自动触发这些钩子。
    """

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs) -> None:
        """工具被调用前触发"""
        tool_name = serialized.get("name", "未知工具")
        # DEBUG 写文件，INFO 打印到控制台
        logger.debug("【Agent】调用工具: %s  参数: %s", tool_name, input_str)
        logger.info("🛠 → %s(%s)", tool_name, input_str)

    def on_tool_end(self, output: str, **kwargs) -> None:
        """工具返回结果后触发"""
        logger.debug("【Agent】工具调用成功")

    def on_tool_error(self, error: Exception, **kwargs) -> None:
        """工具抛出异常时触发"""
        logger.error("【Agent】工具调用失败: %s", str(error))

    def on_llm_start(self, serialized: dict, prompts: list[str], **kwargs) -> None:
        """LLM 被调用前触发（即 Agent 开始思考时）"""
        logger.debug("【Agent】模型开始推理")

    def on_chain_start(self, serialized: dict, inputs: dict, **kwargs) -> None:
        """整个 Agent 链开始执行时触发"""
        logger.debug("【Agent】========== Agent 开始执行 ==========")

    def on_chain_end(self, outputs: dict, **kwargs) -> None:
        """Agent 链执行完毕时触发"""
        logger.debug("【Agent】========== Agent 执行完毕 ==========")
