from fastapi import FastAPI
from agent_practice.apps.app02 import app02
from agent_practice.apps.app01 import app01
import uvicorn


app = FastAPI()


app.include_router(app01)

app.include_router(app02)

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000)