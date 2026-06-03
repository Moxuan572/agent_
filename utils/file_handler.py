"""
文件处理
"""
from pathlib import Path
import hashlib
from agent_practice.utils.logger_handler import logger
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from agent_practice.utils.path_tool import get_abs_path
from agent_practice.utils.config_handler import chroma_conf


class Md5:
    def __init__(self):
        pass
    #  检查是否为md5格式
    def check_md5_hex(self,md5_for_check:str):
        if not Path(get_abs_path(chroma_conf["md5_hex_store"])).exists():
            Path(get_abs_path(chroma_conf["md5_hex_store"])).touch()
            return False
        else:
            for line in open(get_abs_path(chroma_conf["md5_hex_store"]),"r",encoding="utf-8").readlines():
                line = line.strip()
                if line == md5_for_check:
                    return True
            return False

    #  保存md5格式
    def save_md5(self,md5_for_save:str):
        with open(get_abs_path(chroma_conf["md5_hex_store"]), "a",encoding="utf-8") as f:
            f.write(md5_for_save+"\n")

    #  把字符串转为md5格式
    def str_to_md5(self,md5_str):
        new_md5 = hashlib.md5()
        res = md5_str.encode("utf-8")
        new_md5.update(res)
        return new_md5.hexdigest()


    #  获取文件的md5的16进制字符串
    def get_file_md5_hex(self,file_path):
        if not Path(file_path).exists():
            logger.error(f"【md5计算】文件不存在：{file_path}")
            return None
        if not Path(file_path).is_file():
            logger.error(f"【md5计算】文件不是普通文件：{file_path}")
            return None
        md5_obj = hashlib.md5()

        chunk_size = 4096   # 4kb分片，避免文件过大
        try:
            with open(file_path,'rb') as f:    # 必须二进制读取
                #  以下代码为  chunk = f.read(chunk_size)
                #               while chunk：
                #                   md5_obj.update(chunk)
                #                   chunk = f.read(chunk_size)
                while chunk := f.read(chunk_size):
                    md5_obj.update(chunk)
                md5_hex = md5_obj.hexdigest()
                return md5_hex
        except Exception as e:
            logger.error(f"【md5计算】文件{file_path}的md5计算失败：{str(e)}")
            return None


def listdir_with_allowed_type(path:str,allowed_types:tuple[str]):    #   返回文件夹内的文件列表（允许文件后缀）
    files = []

    if not Path(path).is_dir():
        logger.error(f"【文件夹遍历】路径不是目录：{path}")
        return []


    # for f in os.listdir(path):
    #     if f.endswith(allowed_types):
    #         files.append(os.path.join(path,f))
    #
    # return tuple(files)


    for f in Path(path).iterdir():          #  遍历path路径下的所有子文件,
        if f.suffix[1:] in allowed_types:   #  他会返回带.的扩展名字 所以加个[1:]
            files.append(f)
    return tuple(files)   #  元组里面是path对象


#  元数据处理
def address_metadata(doc, operator=None, create_time=None):
    template = ["source", "create_time", "operator"]
    metadatas = {k: v for k, v in doc.metadata.items() if k in template}
    # 从外部传入的 operator 和 create_time，补充到元数据中
    if operator:
        metadatas["operator"] = operator
    if create_time:
        metadatas["create_time"] = create_time
    doc.metadata = metadatas
    return doc


def pdf_loader(file_path:str) -> list[Document]:
    loader = PyMuPDF4LLMLoader(file_path)
    return loader.load()


def text_loader(file_path:str) -> list[Document]:
    loader = TextLoader(file_path,encoding="utf-8")
    return loader.load()
