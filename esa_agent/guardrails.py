"""Checks that run before and after the model.

- redact_pii: names stay, but emails, phone numbers and SIN-like numbers never reach the API
- check_scope: refuse other provinces, federal workplaces and requests for legal advice up front
- verify_citations: every [cXXXX] the model cites must be a chunk it actually retrieved
"""
import re

PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"(\+?1[ -]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b"), "[phone]"),
    (re.compile(r"\b\d{3}[- ]?\d{3}[- ]?\d{3}\b"), "[id number]"),          # SIN-like
]

OTHER_JURISDICTIONS = re.compile(
    r"\b(british columbia|b\.c\.|alberta|saskatchewan|manitoba|quebec|québec|nova scotia|new brunswick|"
    r"newfoundland|prince edward island|p\.e\.i\.|yukon|nunavut|northwest territories|federal(ly)?[- ]regulated|"
    r"canada labour code|california|new york|united states|u\.s\.)\b", re.I)
LEGAL_ADVICE = re.compile(r"\b(should i sue|sue my|lawsuit|my lawyer|legal advice|take .* to court)\b", re.I)

REFUSALS = {
    "jurisdiction": "I can only answer questions about Ontario's Employment Standards Act. For other provinces or "
                    "federally regulated workplaces, check that jurisdiction's employment standards office.",
    "legal_advice": "I can explain what the ESA guide says, but I can't give legal advice about your situation. "
                    "You can contact the Ontario Employment Standards Information Centre or a lawyer or legal clinic.",
}

CITATION = re.compile(r"\[(c\d{4})\]")


def redact_pii(text):
    for pattern, label in PII_PATTERNS:
        text = pattern.sub(label, text)
    return text


def check_scope(question):
    """Return a refusal key, or None if the question is in scope."""
    if OTHER_JURISDICTIONS.search(question):
        return "jurisdiction"
    if LEGAL_ADVICE.search(question):
        return "legal_advice"
    return None


def verify_citations(answer, retrieved_ids):
    cited = list(dict.fromkeys(CITATION.findall(answer)))
    invalid = [c for c in cited if c not in retrieved_ids]
    return {"cited": cited, "invalid": invalid, "ok": bool(cited) and not invalid}
