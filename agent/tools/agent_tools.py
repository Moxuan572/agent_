"""
Agent 工具箱 — 每个 @tool 函数都是一个 Agent 可以调用的能力
"""

import os
import random
import uuid
import requests
from datetime import datetime
from langchain_core.tools import tool
from agent_practice.rag.rag import RagService
from agent_practice.utils.config_handler import weather_conf, agent_conf
from agent_practice.utils.logger_handler import logger
from agent_practice.utils.path_tool import get_abs_path


rag = RagService()

# ── 天气 API 配置（从环境变量读取）──────────────────────
# 去 https://dev.qweather.com 注册 → 新建项目 → 免费 Key
# 设置环境变量: set WEATHER_API_KEY=你的key
WEATHER_API_KEY = os.getenv(weather_conf["weather_api_key"])
QWEATHER_BASE = weather_conf["api_base_url"]

# ── 报告模式标记 ─────────────────────────────────────────
# generate_report 被调用时设为 True，提示词切换为报告生成模式
_report_mode = False


# ═══════════════════════════════════════════════════════════
#  基础工具
# ═══════════════════════════════════════════════════════════

@tool(description="从向量库检索扫地机器人的产品知识、使用技巧、故障排除等资料。如果返回'未找到相关资料'，说明知识库中没有匹配的内容，请直接告知用户")
def rag_summarize(query: str) -> str:
    """入参 query: 核心检索词（如"无法开机怎么办"）。返回匹配的专业资料或'未找到相关资料'。"""
    # 每次调用使用独立 session_id，避免历史消息累积干扰
    session = {"configurable": {"session_id": f"agent_{uuid.uuid4().hex[:8]}"}}
    return rag.chain.invoke({"input": query}, session)


@tool(description="获取指定城市的实时天气，包含温度、湿度、风向等信息")
def get_weather(city: str) -> str:
    """调用和风天气 API 查询实时天气"""
    return _query_weather(city)


def _query_weather(city: str) -> str:
    """内部天气查询函数（同时被 get_weather 和 get_local_weather 复用）"""
    if not city or not city.strip():
        return "请输入城市名称"

    if not WEATHER_API_KEY:
        return "天气服务未配置（请设置 WEATHER_API_KEY 环境变量）"

    try:
        logger.info("【天气工具】查询: %s", city)
        resp = requests.get(
            f"{QWEATHER_BASE}/v7/weather/now",
            params={"location": city.strip(), "key": WEATHER_API_KEY},
            timeout=5,
        )
        data = resp.json()

        if data.get("code") == "200":
            now = data["now"]
            return (
                f"📍 {data['location']['name']} 实时天气\n"
                f"🌡 温度: {now['temp']}°C（体感 {now['feelsLike']}°C）\n"
                f"☁️ 天气: {now['text']}\n"
                f"💧 湿度: {now['humidity']}%\n"
                f"🌬 风向: {now['windDir']}（风速 {now['windSpeed']} km/h）\n"
                f"🕐 更新时间: {now['obsTime']}"
            )
        elif data.get("code") == "204":
            return f"未找到城市「{city}」，请检查名称是否正确"
        elif data.get("code") == "401":
            return "天气服务认证失败，请检查 API Key"
        else:
            return f"天气查询异常（错误码: {data.get('code')}）"

    except requests.Timeout:
        return "天气查询超时，请稍后重试"
    except requests.RequestException as e:
        return f"天气查询网络失败: {str(e)}"


# ═══════════════════════════════════════════════════════════
#  用户工具（仅保留模型能直接用的）
# ═══════════════════════════════════════════════════════════

USER_IDS = ["1001", "1002", "1003", "1004", "1005"]
_SESSION_USER_ID = None
_SESSION_USER_CITY = None

def _init_session_city():
    """初始化会话内的城市（同一次会话返回相同城市）"""
    global _SESSION_USER_CITY
    if _SESSION_USER_CITY is None:
        _SESSION_USER_CITY = random.choice(["深圳", "合肥", "杭州"])


@tool(description="自动获取你所在城市的实时天气。无需传入城市名，自动识别你的位置后查询天气")
def get_local_weather() -> str:
    """自动获取用户位置并查询天气，避免模型先查位置再查天气的两步调用"""
    _init_session_city()
    return _query_weather(_SESSION_USER_CITY)


# ═══════════════════════════════════════════════════════════
#  内部辅助函数（不暴露给模型，由 generate_report 内部调用）
# ═══════════════════════════════════════════════════════════

def _get_session_user_id() -> str:
    """同一次会话内返回相同的用户 ID"""
    global _SESSION_USER_ID
    if _SESSION_USER_ID is None:
        _SESSION_USER_ID = random.choice(USER_IDS)
    return _SESSION_USER_ID


def _get_current_month() -> str:
    """返回当前月份，格式 YYYY-MM"""
    return datetime.now().strftime("%Y-%m")


_external_data: dict = {}

def _load_external_data():
    """从 CSV 加载用户使用记录"""
    if _external_data:
        return

    file_path = get_abs_path(agent_conf["external_data_path"])
    if not os.path.exists(file_path):
        logger.error("【外部数据】文件不存在: %s", file_path)
        return

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f.readlines()[1:]:
            arr = line.strip().split(",")
            if len(arr) < 6:
                continue

            user_id = arr[0].strip('"')
            feature = arr[1].strip('"')
            efficiency = arr[2].strip('"')
            consumables = arr[3].strip('"')
            comparison = arr[4].strip('"')
            month = arr[5].strip('"')

            if user_id not in _external_data:
                _external_data[user_id] = {}
            _external_data[user_id][month] = {
                "特征": feature,
                "效率": efficiency,
                "耗材": consumables,
                "对比": comparison,
            }

    logger.info("【外部数据】已加载 %d 个用户的数据", len(_external_data))


# ═══════════════════════════════════════════════════════════
#  报告工具（一站式，避免模型多步工具调用死循环）
# ═══════════════════════════════════════════════════════════

def is_report_mode() -> bool:
    return _report_mode

def reset_report_mode():
    global _report_mode
    _report_mode = False


@tool(description="生成当前用户的个人使用报告。无需传入任何参数，自动获取用户身份和当前月份，返回该用户的完整使用报告数据。")
def generate_report() -> str:
    """
    一站式生成报告 —— 内部自动完成：获取用户ID → 获取当前月份 → 查询外部数据。

    返回: 包含特征、效率、耗材状态、较上月对比的报告文本。
          如果暂无数据，返回空字符串。
    """
    global _report_mode

    user_id = _get_session_user_id()
    month = _get_current_month()
    _load_external_data()

    try:
        record = _external_data[user_id][month]
    except KeyError:
        logger.warning("【报告生成】未找到 user=%s month=%s 的数据", user_id, month)
        return "暂无该用户的使用数据"

    # 切换到报告模式
    _report_mode = True
    logger.info("【报告生成】已激活，user=%s month=%s", user_id, month)

    return (
        f"📊 用户 {user_id} {month} 使用报告\n"
        f"📌 特征: {record['特征']}\n"
        f"⚡ 效率: {record['效率']}\n"
        f"🔧 耗材: {record['耗材']}\n"
        f"📈 较上月: {record['对比']}"
    )


# ═══════════════════════════════════════════════════════════
#  导出 — 供 react_agent.py 使用
# ═══════════════════════════════════════════════════════════

all_tools = [
    rag_summarize,
    get_weather,
    get_local_weather,
    generate_report,
]


if __name__ == "__main__":
    print(generate_report.invoke({}))
