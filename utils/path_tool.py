"""
为整个工程提供统一的绝对路径
"""
#  给文件提供一个绝对的绝对路径，不会让路径改变
import os
from pathlib import Path

def get_project_root() -> str:
    """
    获取工程所在的根目录
    :return:返回字符串的根目录
    """

    # 当前文件的根目录
    project_root = Path(__file__).resolve().parent.parent

    return project_root

def get_abs_path(relative_path:str) -> str:
    """
    传递相对路径,获取绝对路径
    :param relative_path: 相对路径
    :return: 绝对路径
    """
    project_root = get_project_root()
    # abs_path = os.path.join(project_root,relative_path)
    abs_path = Path(project_root) / relative_path
    return abs_path

if __name__ == "__main__":
    print(get_abs_path("as/config/config.txt"))
