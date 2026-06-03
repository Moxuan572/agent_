from langchain_chroma import Chroma
from pathlib import Path
from agent_practice.utils.config_handler import chroma_conf
from agent_practice.model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from agent_practice.rag.retriever import VectorRetrieverService
from agent_practice.utils.path_tool import get_abs_path
from datetime import datetime
from agent_practice.utils.file_handler import pdf_loader,text_loader,listdir_with_allowed_type,Md5,address_metadata
from agent_practice.utils.logger_handler import logger

vector_retriever = VectorRetrieverService()

chroma = Chroma(
    collection_name = chroma_conf["collection_name"],
    embedding_function = embed_model,
    persist_directory = chroma_conf["persist_directory"],
)

load_md5= Md5()

class VectorStoreService:
    def __init__(self):
        self.vector_store = chroma
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size = chroma_conf["chunk_size"],
            chunk_overlap = chroma_conf["chunk_overlap"],
            length_function = len,
            separators = chroma_conf["separators"],
        )

    def get_retriever(self):
        return vector_retriever.get_retriever()

    #   存储所有文档内容为向量
    def load_document(self, operator=None, file_path=None):
        """
        从数据文件夹里读取数据文件，转为向量存入向量库
        要计算文件的MD5去重
        :param operator: 操作人，从上传接口传入
        :param file_path: 指定单个文件路径，为None时扫描整个data目录
        :return:
        """
        # 生成当前时间作为 create_time
        create_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        #  从文件路径获取文档
        def get_file_documents(read_path:str):
            read_path = str(read_path)   #  从Path对象转化为str
            if read_path.endswith("txt"):
                return text_loader(read_path)
            if read_path.endswith("pdf"):
                return pdf_loader(read_path)

            return []

        #  指定了单个文件则只处理该文件，否则扫描整个data目录
        if file_path:
            allowed_files_path = [Path(file_path)]
        else:
            allowed_files_path = listdir_with_allowed_type(
                get_abs_path(chroma_conf["data_path"]),
                tuple(chroma_conf["allow_knowledge_file_type"])
            )


        for path in allowed_files_path:
            #  获取文件的md5
            md5 = load_md5.get_file_md5_hex(path)

            if load_md5.check_md5_hex(md5):
                logger.info(f"[加载知识库]{path}已存在知识库内，跳过")
                continue

            try:
                documents = get_file_documents(path)
                if not documents:
                    logger.warning(f"[加载知识库]{path}为空，跳过")
                    continue

                split_document = self.splitter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分割后为空，跳过")
                    continue

                split_document = [address_metadata(doc, operator=operator, create_time=create_time) for doc in split_document]


                #  将内容存入向量库
                self.vector_store.add_documents(split_document)

                load_md5.save_md5(md5)

                logger.info(f"[加载知识库]{path}内容加载成功")
            except Exception as e:
                #  exc_info=True 会打印出详细完整的异常信息，包括栈跟踪
                logger.error(f"[加载知识库]{path}内容加载失败，错误信息：{str(e)}",exc_info=True)
                continue


if __name__ == "__main__":
    vs = VectorStoreService()

    vs.load_document()

    retriever = vs.get_retriever()

    res = retriever.invoke("第一次用该怎么办")
    for r in res:
        print(r.page_content)
        print(r.metadata)


