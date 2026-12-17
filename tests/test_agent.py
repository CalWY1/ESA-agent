import json

from esa_agent.agent import Agent
from esa_agent.llm import FakeClient


def tool_use(id_, name, args):
    return {"stop_reason": "tool_use", "usage": {"input_tokens": 100, "output_tokens": 20},
            "content": [{"type": "tool_use", "id": id_, "name": name, "input": args}]}


def text(t):
    return {"stop_reason": "end_turn", "usage": {"input_tokens": 300, "output_tokens": 40},
            "content": [{"type": "text", "text": t}]}


def overtime_chunk_id(retriever):
    return retriever.search("overtime 44 hours", k=1)[0]["id"]


def test_search_then_calculate_then_answer(retriever):
    cid = overtime_chunk_id(retriever)
    client = FakeClient([
        tool_use("t1", "search_guide", {"query": "overtime threshold"}),
        tool_use("t2", "overtime_pay", {"hourly_rate": 20, "hours_worked": 50}),
        text("Overtime starts after 44 hours [%s]. For 50 hours at $20 you get $180 of overtime, $1,060 total." % cid),
    ])
    out = Agent(retriever, client).ask("I make $20/h and worked 50 hours, what do I get?")
    assert [t["name"] for t in out["tool_calls"]] == ["search_guide", "overtime_pay"]
    assert out["citations_ok"] and out["sources"][0]["chapter"] == "Overtime pay"
    assert out["usage"] == {"input_tokens": 500, "output_tokens": 80}
    # the calculator result, not the model, produced the number
    calc_result = client.calls[2]["messages"][-1]["content"][0]["content"]
    assert json.loads(calc_result)["overtime_pay"] == 180.0


def test_made_up_citation_is_flagged(retriever):
    client = FakeClient([tool_use("t1", "search_guide", {"query": "vacation"}), text("Two weeks [c9999].")])
    out = Agent(retriever, client).ask("How much vacation?")
    assert not out["citations_ok"] and out["invalid_citations"] == ["c9999"]


def test_out_of_scope_never_calls_the_model(retriever):
    client = FakeClient([])
    out = Agent(retriever, client).ask("What are the overtime rules in Alberta?")
    assert out["refused"] == "jurisdiction" and client.calls == []


def test_pii_is_redacted_before_the_api(retriever):
    client = FakeClient([text("I couldn't find this in the ESA guide.")])
    Agent(retriever, client).ask("My email is jo@example.com, can my boss email me at night?")
    assert "jo@example.com" not in client.calls[0]["messages"][0]["content"]


def test_not_found_answer_counts_as_handled(retriever):
    client = FakeClient([tool_use("t1", "search_guide", {"query": "pizza"}), text("I couldn't find this in the ESA guide.")])
    out = Agent(retriever, client).ask("Best pizza?")
    assert out["refused"] == "not_found" and out["citations_ok"]


def test_bad_tool_arguments_do_not_crash(retriever):
    client = FakeClient([tool_use("t1", "overtime_pay", {"hourly_rate": "x"}), text("I couldn't find this in the ESA guide.")])
    out = Agent(retriever, client).ask("overtime?")
    assert "Tool error" in client.calls[1]["messages"][-1]["content"][0]["content"]
    assert out["answer"]
