from fastapi import APIRouter,HTTPException,File,UploadFile,Form
from pathlib import Path
from agent_practice.utils.config_handler import chroma_conf
from agent_practice.rag.vector_store import VectorStoreService
from agent_practice.utils.file_handler import Md5,address_metadata
import os
from agent_practice.utils.path_tool import get_abs_path
from agent_practice.utils.logger_handler import logger

check_md5 = Md5()

store = VectorStoreService()
Path(get_abs_path(chroma_conf["data_path"])).mkdir(parents=True,exist_ok=True)

app01 = APIRouter()

@app01.post("/upload")
def upload_file(operator:str = Form(...),file: UploadFile = File(...)):
    try:
        files = file.file.read()
        filename = file.filename
        filename = os.path.basename(filename)
        path = Path(get_abs_path(chroma_conf["data_path"]) / filename)
        content = files.decode("utf-8")
        res = check_md5.str_to_md5(content)
        if check_md5.check_md5_hex(res):
            logger.info(f"{filename}已存在，跳过")
            return {"messages":"已存在，跳过"}
        else:
            with open(path,"wb") as f:
                f.write(files)
        store.load_document(operator=operator, file_path=str(path))
        logger.info(f"{filename}已上传成功")
        return {"messages":f"{filename}上传成功"}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"错误信息为{str(e)}")




