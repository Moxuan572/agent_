from langchain_core.chat_history import BaseChatMessageHistory
import json
from langchain_core.messages import messages_from_dict,messages_to_dict
from pathlib import Path
from agent_practice.utils.config_handler import rag_conf
from agent_practice.utils.path_tool import get_abs_path


class HistoryStoreService(BaseChatMessageHistory):
    def __init__(self,session_id,path:str=get_abs_path(rag_conf['history_store'])):
        self.history_store_path = path
        self.session_id = session_id
        Path(self.history_store_path).mkdir(parents=True, exist_ok=True)
        self.storage_path = Path(self.history_store_path) / f"{self.session_id}.json"



    def add_messages(self,messages):
        new_messages = list(self.messages)
        new_messages.extend(messages)

        all_messages = messages_to_dict(new_messages)
        with open(self.storage_path,'w') as f:
            json.dump(all_messages,f)


    @property
    def messages(self):
        try:
            with open(self.storage_path, 'r') as f:
                loader = json.load(f)
                res = messages_from_dict(loader)
                return res
        except FileNotFoundError:
            return []

    def clear(self):
        with open(self.storage_path,'w') as f:
            json.dump([],f)


def get_history(session_id):
    return HistoryStoreService(session_id)
