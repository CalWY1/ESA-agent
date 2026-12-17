"""HTTP API and a one-page UI.

    uvicorn esa_agent.api:app --reload
    curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question": "When does overtime start?"}'
"""
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import Agent
from .ingest import CHUNKS_PATH
from .llm import AnthropicClient
from .retrieval import Retriever

load_dotenv()
app = FastAPI(title="ESA Policy Agent")
STATIC = os.path.join(os.path.dirname(__file__), "static")
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        if not os.path.exists(CHUNKS_PATH):
            raise HTTPException(503, "Run `python -m esa_agent.ingest` first.")
        _agent = Agent(Retriever.from_file(CHUNKS_PATH), AnthropicClient())
    return _agent


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health():
    return {"ok": True, "chunks_ready": os.path.exists(CHUNKS_PATH)}


@app.post("/ask")
def ask(q: Question):
    return get_agent().ask(q.question)


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))
