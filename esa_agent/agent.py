"""Tool-using agent: the model decides when to search the guide or run a calculator.

Flow: guardrails (scope + PII) -> model with tools -> tool results -> model -> citation check.
"""
import json
import time

from . import calculators
from .guardrails import REFUSALS, check_scope, redact_pii, verify_citations

SYSTEM = """You answer questions about Ontario's Employment Standards Act (ESA) for employees and employers.

Rules:
- Always call search_guide before answering, and answer only from the passages it returns.
- Cite every fact with the passage id in square brackets, e.g. [c0123]. Never cite an id you did not receive.
- For any number that needs arithmetic or a threshold (overtime, vacation pay, notice, public holiday pay),
  call the matching calculator instead of computing it yourself.
- If the passages don't answer the question, say: "I couldn't find this in the ESA guide." and suggest the
  Employment Standards Information Centre.
- Only Ontario's ESA. No legal advice about someone's specific dispute. Mention that exemptions can apply.
- Be brief: 2-5 sentences."""

TOOL_SPECS = [
    {"name": "search_guide",
     "description": "Search Ontario's official ESA guide. Returns passages with ids, chapter, section and URL.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "overtime_pay",
     "description": "Weekly pay with ESA overtime (over 44 hours at 1.5x).",
     "input_schema": {"type": "object", "properties": {"hourly_rate": {"type": "number"}, "hours_worked": {"type": "number"}},
                      "required": ["hourly_rate", "hours_worked"]}},
    {"name": "vacation_entitlement",
     "description": "Vacation weeks and vacation pay % (and amount if gross wages given) by years employed.",
     "input_schema": {"type": "object", "properties": {"years_employed": {"type": "number"}, "gross_wages": {"type": "number"}},
                      "required": ["years_employed"]}},
    {"name": "termination_notice",
     "description": "Weeks of statutory notice for an individual termination, by years employed.",
     "input_schema": {"type": "object", "properties": {"years_employed": {"type": "number"}}, "required": ["years_employed"]}},
    {"name": "public_holiday_pay",
     "description": "Public holiday pay from the 4 work weeks before the holiday's week.",
     "input_schema": {"type": "object", "properties": {"regular_wages_4_weeks": {"type": "number"}, "vacation_pay_4_weeks": {"type": "number"}},
                      "required": ["regular_wages_4_weeks"]}},
]


class Agent:
    def __init__(self, retriever, client, k=5, max_turns=5):
        self.retriever, self.client, self.k, self.max_turns = retriever, client, k, max_turns

    def _search(self, query, seen):
        hits = self.retriever.search(query, k=self.k)
        for h in hits:
            seen[h["id"]] = h
        return "\n\n".join("[%s] %s > %s (%s)\n%s" % (h["id"], h["chapter"], h["section"], h["url"], h["text"]) for h in hits) \
            or "No passages found."

    def _run_tool(self, name, args, seen):
        if name == "search_guide":
            return self._search(args.get("query", ""), seen)
        fn = calculators.TOOLS.get(name)
        if fn is None:
            return "Unknown tool: %s" % name
        try:
            return json.dumps(fn(**args))
        except (TypeError, ValueError) as e:
            return "Tool error: %s" % e

    def ask(self, question):
        start = time.time()
        refusal = check_scope(question)
        if refusal:
            return {"answer": REFUSALS[refusal], "refused": refusal, "sources": [], "tool_calls": [],
                    "citations_ok": True, "latency_s": round(time.time() - start, 3), "usage": {}}

        messages = [{"role": "user", "content": redact_pii(question)}]
        seen, tool_calls, usage = {}, [], {"input_tokens": 0, "output_tokens": 0}
        answer = ""
        for _ in range(self.max_turns):
            resp = self.client.create(SYSTEM, messages, TOOL_SPECS)
            for key in usage:
                usage[key] += resp.get("usage", {}).get(key, 0)
            content = resp.get("content", [])
            messages.append({"role": "assistant", "content": content})
            if resp.get("stop_reason") != "tool_use":
                answer = "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
                break
            results = []
            for block in content:
                if block.get("type") == "tool_use":
                    tool_calls.append({"name": block["name"], "input": block.get("input", {})})
                    results.append({"type": "tool_result", "tool_use_id": block["id"],
                                    "content": self._run_tool(block["name"], block.get("input", {}), seen)})
            messages.append({"role": "user", "content": results})
        else:
            answer = "I couldn't complete this request. Please try rephrasing."

        check = verify_citations(answer, set(seen))
        not_found = "couldn't find this" in answer.lower()
        sources = [{"id": c, "chapter": seen[c]["chapter"], "section": seen[c]["section"], "url": seen[c]["url"]}
                   for c in check["cited"] if c in seen]
        return {"answer": answer, "refused": "not_found" if not_found else None, "sources": sources,
                "tool_calls": tool_calls, "citations_ok": check["ok"] or not_found, "invalid_citations": check["invalid"],
                "latency_s": round(time.time() - start, 3), "usage": usage}
