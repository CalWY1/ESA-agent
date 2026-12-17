import pytest

from esa_agent import calculators as calc
from esa_agent.guardrails import check_scope, redact_pii, verify_citations


def test_overtime_after_44_hours():
    r = calc.overtime_pay(20, 50)
    assert (r["overtime_hours"], r["overtime_rate"], r["overtime_pay"], r["total_pay"]) == (6, 30.0, 180.0, 1060.0)
    assert calc.overtime_pay(20, 40)["overtime_pay"] == 0


@pytest.mark.parametrize("years,weeks,pct", [(0.5, 2, 4.0), (4.99, 2, 4.0), (5, 3, 6.0), (12, 3, 6.0)])
def test_vacation_by_years(years, weeks, pct):
    r = calc.vacation_entitlement(years)
    assert (r["vacation_weeks_per_year"], r["vacation_pay_percent"]) == (weeks, pct)


def test_vacation_pay_amount():
    assert calc.vacation_entitlement(2, gross_wages=40000)["vacation_pay"] == 1600.0


@pytest.mark.parametrize("years,weeks", [(0.1, 0), (0.5, 1), (2, 2), (3, 3), (6, 6), (7.9, 7), (8, 8), (25, 8)])
def test_termination_notice_table(years, weeks):
    assert calc.termination_notice(years)["notice_weeks"] == weeks


def test_public_holiday_pay():
    assert calc.public_holiday_pay(3000, 120)["public_holiday_pay"] == 156.0


def test_negative_inputs_rejected():
    with pytest.raises(ValueError):
        calc.overtime_pay(-1, 10)


def test_pii_redaction():
    text = redact_pii("I'm Jo, jo.lee@example.com, 519-555-1234, SIN 123 456 789")
    assert "example.com" not in text and "555" not in text and "456" not in text
    assert "Jo" in text


@pytest.mark.parametrize("q,expected", [
    ("What is overtime in British Columbia?", "jurisdiction"),
    ("Does the Canada Labour Code apply?", "jurisdiction"),
    ("Should I sue my boss?", "legal_advice"),
    ("When does overtime start?", None),
])
def test_scope(q, expected):
    assert check_scope(q) == expected


def test_citation_check():
    assert verify_citations("44 hours [c0003].", {"c0003"})["ok"]
    bad = verify_citations("44 hours [c0099].", {"c0003"})
    assert not bad["ok"] and bad["invalid"] == ["c0099"]
    assert not verify_citations("44 hours.", {"c0003"})["ok"]
