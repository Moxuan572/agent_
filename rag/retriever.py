from langchain_classic.retrievers import EnsembleRetriever
from agent_practice.utils.config_handler import chroma_conf
from langchain_chroma import Chroma
from agent_practice.model.factory import embed_model


chroma = Chroma(
    collection_name = chroma_conf["collection_name"],
    embedding_function = embed_model,
    persist_directory = chroma_conf["persist_directory"],
)
class VectorRetrieverService():
    def __init__(self):
        self.chroma = chroma

    def get_retriever(self):
        similar_retriever = self.chroma.as_retriever(
            search_type = "similarity",
            search_kwargs = {
                "k": chroma_conf["k"]
            }
        )

        mmr_retriever = self.chroma.as_retriever(
            search_type = "mmr",
            search_kwargs = {
                "k": chroma_conf["k"],
                "fetch_k": chroma_conf["fetch_k"],
                "lambda_mult": chroma_conf["lambda_mult"],
            }
        )

        ensemble_retriever = EnsembleRetriever(
            retrievers = [similar_retriever,mmr_retriever],
            weights = chroma_conf["weight"],
            c = chroma_conf["c"],
        )

        return ensemble_retriever
