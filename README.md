# esa-policy-agent

![ci](https://github.com/CalWY1/ESA-agent/actions/workflows/ci.yml/badge.svg)

A tool-using LLM agent that answers questions about **Ontario's Employment Standards Act** from the official
government guide, cites the passage it used, and hands every calculation to code.

Ask *"I make $22/hour and worked 50 hours this week, what should I be paid?"* and the agent searches the guide,
calls a deterministic overtime calculator, and answers with the number and a link to the chapter it came from.

> Not legal advice. Built on Ontario's public *Your guide to the Employment Standards Act*.

## Results

From `python eval/run_eval.py` on 2026-12-16 (full output in `eval/results.md`), model `claude-haiku-5-5`.

| Metric | Value |
|---|---|
| Answer accuracy (20 questions with expected facts) | 100% |
| Citation accuracy (every cited passage was actually retrieved) | 100% |
| Refusal accuracy (3 out-of-scope questions) | 100% |
| Median latency | 2.7 s |
| Average tokens per question | ~3,900 |

Retrieval, correct chapter in the top 1 / top 5:

| Mode | hit@1 | hit@5 |
|---|---|---|
| BM25 | 90% | 100% |
| TF-IDF | 85% | 95% |
| Hybrid (RRF) | 85% | 100% |

**What this shows, and what it doesn't.** Hybrid retrieval did not beat BM25 at the top position: the guide's exact
legal terms favour keyword matching. Both reach 100% in the top 5, which is what the agent reads. The eval set is
small (23 questions over five chapters), so the next step is a larger, harder set: multi-chapter questions,
exemptions, and questions phrased the way workers actually ask them.

## How it works

```mermaid
flowchart LR
    Q[Question] --> G{Guardrails<br/>scope + PII}
    G -->|out of scope| R[Refusal]
    G --> M[LLM with tools]
    M -->|search_guide| S[(Hybrid retrieval<br/>BM25 + TF-IDF, RRF)]
    M -->|overtime / vacation /<br/>notice / holiday pay| C[Deterministic calculators]
    S --> M
    C --> M
    M --> V{Citation check}
    V --> A[Answer + sources]
```

1. **Ingest.** `esa_agent/ingest.py` reads the guide's table of contents, downloads each chapter page and splits
   it by section (tables kept as rows, long sections split at ~350 words). Each chunk keeps its chapter's real URL.
2. **Guardrails before the model.** Questions about other provinces, federal workplaces or "should I sue" are
   refused without an API call. Emails, phone numbers and SIN-like numbers are redacted before anything is sent.
3. **Agent loop.** The model must call `search_guide` before answering and must cite passage ids like `[c0123]`.
   Anything involving a threshold or arithmetic goes to a calculator tool, so the same question always gets the
   same number.
4. **Citation check after the model.** Every cited id must be a passage the agent actually retrieved; anything
   else is flagged in the response and counted against citation accuracy in the eval.

## Design decisions

- **Code for numbers, the model for language.** Models are fluent but not reliable at thresholds and arithmetic.
  Overtime (over 44 hours at 1.5×), vacation (2 weeks / 4% under 5 years, 3 weeks / 6% after), notice of
  termination and public holiday pay are small, tested functions.
- **Hybrid lexical retrieval first.** Legal guides use exact terms ("averaging agreement", "last and first rule"),
  which BM25 handles well; TF-IDF over word pairs catches looser phrasing. Reciprocal rank fusion combines them
  without tuning weights. The eval compares all three modes, so a change to retrieval is measured, not assumed.
- **Eval before features.** 23 questions with expected facts, including 3 that must be refused. CI runs the unit
  tests and the retrieval eval on every push, and the full answer eval when an API key secret is set.
- **No SDK.** The Anthropic Messages API is called with plain HTTP (with retries), which keeps the tool-use loop
  visible and easy to test with a scripted fake client.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add your ANTHROPIC_API_KEY

python -m esa_agent.ingest        # crawl + chunk the guide -> data/chunks.jsonl
python eval/run_eval.py           # retrieval + answer eval -> eval/results.md
uvicorn esa_agent.api:app --reload   # open http://localhost:8000
pytest -q                         # offline tests with a fixture
```

Docker: `docker build -t esa-agent . && docker run -p 8000:8000 --env-file .env esa-agent`

## Project layout

```
esa_agent/
  ingest.py       crawl + chunk the guide (or --dir for pages saved from a browser)
  retrieval.py    BM25 (from scratch) + TF-IDF, fused with RRF
  calculators.py  overtime, vacation, termination notice, public holiday pay
  guardrails.py   scope check, PII redaction, citation verification
  llm.py          Anthropic Messages API client + scripted fake for tests
  agent.py        tool-use loop
  api.py          FastAPI: POST /ask, GET /health, one-page UI
eval/             questions.jsonl, run_eval.py
tests/            unit tests (fixture HTML, no network or API key needed)
```

## Limits

Covers the general rules in the guide. Exemptions and special rules for some industries and jobs are not
modelled in the calculators, and every calculator result says so. The guide changes; re-run ingest to refresh.
