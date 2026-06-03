"""
RAG 对话链 — 检索 → 拼上下文 → LLM 回答
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableWithMessageHistory
from agent_practice.model.factory import chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from agent_practice.rag.history_store import get_history
from agent_practice.rag.vector_store import VectorStoreService
from agent_practice.utils.prompt_loader import load_rag_prompts


vector_retriever = VectorStoreService()

# 保存最近一次检索的元数据（供外部工具访问）
last_retrieved_metadata = []


class RagService:
    def __init__(self):
        self.prompt_text = load_rag_prompts()
        self.client = chat_model
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.prompt_text),
                ("system", "以下为历史记录:"),
                MessagesPlaceholder("history"),
                ("human", "用户提问：{input}")
            ]
        )
        vector_retriever.load_document()
        self.chain = self.run()

    def template_for_retriever(self, value):
        return value.get("input")

    def template_for_prompt(self, value):
        new_value = {}
        new_value["input"] = value["input"]["input"]
        new_value["context"] = value["context"]
        new_value["history"] = value["input"]["history"]
        return new_value

    def run(self):
        res_retriever = vector_retriever.get_retriever()

        # get_retrieve 的闭包里保存元数据到模块级变量
        def get_retrieve(docs):
            global last_retrieved_metadata
            if not docs:
                last_retrieved_metadata = []
                return "未找到相关资料"
            res = ""
            last_retrieved_metadata = []
            for doc in docs:
                res += f"文本内容为{doc.page_content}\n元数据为{doc.metadata}\n"
                last_retrieved_metadata.append(doc.metadata)
            return res

        chain = {
            "input": RunnablePassthrough(),
            "context": self.template_for_retriever | res_retriever | get_retrieve
        } | RunnableLambda(self.template_for_prompt) | self.prompt | self.client | StrOutputParser()

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            history_messages_key="history",
            input_messages_key="input",
        )

        return conversation_chain


if __name__ == "__main__":
    session_config = {
        "configurable": {"session_id": "user_002"}
    }

    rag_service = RagService()
    res = rag_service.chain.invoke({"input": "机器爆炸了怎么办"}, session_config)
    print(res)
