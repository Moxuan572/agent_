"""
ReAct Agent — 自定义实现，完全控制消息构造和工具调用流程

与 langgraph 的 create_react_agent 区别：
  手动构建 messages 列表，每次调用模型时精确控制发送什么内容。
  避免了 create_react_agent + ChatTongyi 的兼容性问题。

流程：
  用户提问 → 模型思考（可能调工具）→ 执行工具 → 结果喂回 → 模型再思考 → ...
  最多 max_turns 轮后强制输出结果。
"""

from agent_practice.model.factory import chat_model
from agent_practice.utils.prompt_loader import load_system_prompts, load_report_prompts
from agent_practice.agent.tools.agent_tools import all_tools, is_report_mode, reset_report_mode
from agent_practice.utils.logger_handler import logger

# 构建工具名 → 工具函数的映射，方便按名称调用
_tool_map = {tool.name: tool for tool in all_tools}


class ReactAgent:
    """
    自定义 ReAct Agent

    核心逻辑：
      1. 将系统提示词 + 用户问题 + 历史 → 发送给模型
      2. 模型返回 → 如果有 tool_calls → 依次执行 → 结果追加到消息列表 → 回到 1
      3. 模型返回 → 如果没有 tool_calls → 这就是最终回答 → 输出
      4. 达到 max_turns 还没有最终回答 → 强制输出已有内容

    所有消息都手动构建为 LangChain 的 BaseMessage 格式，
    确保模型能正确理解上下文。
    """

    def __init__(self, max_turns: int = 6):
        """
        Args:
            max_turns: 最大 LLM 调用轮数（一次工具调用算一轮）。
                       每轮可能调多个工具，但限制了总体迭代次数。
        """
        self.max_turns = max_turns
        # 绑定了工具的模型，调用时会自动生成 tool_calls
        self.model = chat_model.bind_tools(all_tools)

    def execute_stream(self, query: str):
        """
        执行 Agent，流式输出。

        Args:
            query: 用户输入的问题
        Yields:
            最终回答的文本片段
        """
        logger.info("【Agent】用户提问: %s", query)

        # 当前系统提示词
        system_prompt = load_system_prompts()

        # ── 初始化消息列表 ────────────────────────────────
        # 格式: [SystemMessage, HumanMessage, ...后续追加]
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ]

        tool_call_history = []

        try:
            for turn in range(1, self.max_turns + 1):
                logger.debug("【Agent】第 %d 轮推理", turn)

                # ── 调用模型 ──────────────────────────────
                response = self.model.invoke(messages)
                messages.append(response)

                # ── 检查是否需要执行工具 ──────────────────
                if hasattr(response, "tool_calls") and response.tool_calls:
                    for tc in response.tool_calls:
                        tool_name = tc["name"]
                        tool_args = tc.get("args", {})

                        tool_call_history.append(f"  {tool_name}({tool_args})")
                        logger.info("🛠 → %s(%s)", tool_name, tool_args)

                        # 查找工具并执行
                        tool_fn = _tool_map.get(tool_name)
                        if tool_fn is None:
                            result = f"错误：未知工具 {tool_name}"
                        else:
                            try:
                                result = tool_fn.invoke(tool_args)
                            except Exception as e:
                                result = f"工具执行失败: {str(e)}"

                        # 把工具结果作为 ToolMessage 追加到消息列表
                        messages.append(ToolMessage(content=str(result), tool_call_id=tc.get("id", "")))

                    # 执行完工具后进入下一轮
                    continue

                # ── 没有工具调用 → 这就是最终回答 ────────
                if response.content:
                    # 报告模式已激活 → 先切提示词，再让模型重新回答一次
                    if is_report_mode():
                        messages[0] = SystemMessage(content=load_report_prompts())
                        logger.info("【提示词切换】切换到报告提示词（下一轮输出）")
                        # 标记为已切换，下一轮不再重复切
                        reset_report_mode()
                        continue

                    logger.info("【Agent】完成，共 %d 轮", turn)
                    yield response.content.strip() + "\n"
                    return

                # 模型返回了空内容，跳出
                break

            # ── 达到最大轮数仍未输出 → 强制使用最后一轮内容 ──
            if not any(isinstance(m, AIMessage) and m.content for m in messages):
                logger.warning("【Agent】达到最大轮数，无有效输出")
                yield "抱歉，无法处理您的请求，请换一种方式提问。\n"
            else:
                # 从消息列表中提取最后的 AI 回复
                for msg in reversed(messages):
                    if isinstance(msg, AIMessage) and msg.content:
                        logger.info("【Agent】达到最大轮数，输出最后内容")
                        yield msg.content.strip() + "\n"
                        break

        except Exception as e:
            logger.error("【Agent】执行出错: %s", str(e), exc_info=True)
            if tool_call_history:
                print("\n🔍 工具调用轨迹:")
                for c in tool_call_history:
                    print(c)
            yield f"抱歉，处理您的请求时出现了错误: {str(e)}\n"


if __name__ == "__main__":
    agent = ReactAgent()
    for chunk in agent.execute_stream("扫地机器人在河北的气温下如何保养"):
        print(chunk, end="", flush=True)
