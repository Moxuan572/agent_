"""
提示词加载
"""
from agent_practice.utils.path_tool import get_abs_path
from agent_practice.utils.config_handler import prompts_conf
from agent_practice.utils.logger_handler import logger


def load_system_prompts():
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except KeyError as e:
        logger.error(f"【提示词加载】在yaml配置中没有main_prompt_path字段")
        raise e

    try:
        return open(system_prompt_path,"r",encoding="utf-8").read()
    except Exception as e:
        logger.error(f"【提示词加载】读取系统提示词文件失败：{str(e)}")
        raise e

def load_rag_prompts():
    try:
        rag_prompt_path = get_abs_path(prompts_conf["rag_summarize_prompt_path"])
    except KeyError as e:
        logger.error(f"【提示词加载】在yaml配置中没有rag_summarize_prompt_path字段")
        raise e

    try:
        return open(rag_prompt_path,"r",encoding="utf-8").read()
    except Exception as e:
        logger.error(f"【提示词加载】读取rag提示词文件失败：{str(e)}")
        raise e

def load_report_prompts():
    try:
        report_prompt_path = get_abs_path(prompts_conf["report_prompt_path"])
    except KeyError as e:
        logger.error(f"【报告加载】在yaml配置中没有report_prompt_path字段")
        raise e

    try:
        return open(report_prompt_path,"r",encoding="utf-8").read()
    except Exception as e:
        logger.error(f"【报告加载】读取报告提示词文件失败：{str(e)}")
        raise e

if __name__ == "__main__":
    print(prompts_conf)
    print(load_rag_prompts())