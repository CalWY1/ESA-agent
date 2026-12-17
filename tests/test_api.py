import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from esa_agent import api  # noqa: E402
from esa_agent.agent import Agent  # noqa: E402
from esa_agent.llm import FakeClient  # noqa: E402


def test_ask_endpoint(retriever, monkeypatch):
    fake = Agent(retriever, FakeClient([{"stop_reason": "end_turn", "usage": {},
                                         "content": [{"type": "text", "text": "I couldn't find this in the ESA guide."}]}]))
    monkeypatch.setattr(api, "_agent", fake)
    client = TestClient(api.app)
    assert client.get("/health").json()["ok"]
    r = client.post("/ask", json={"question": "Can I bring my dog to work?"})
    assert r.status_code == 200 and r.json()["refused"] == "not_found"
    assert client.post("/ask", json={"question": ""}).status_code == 422
