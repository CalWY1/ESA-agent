"""Deterministic ESA calculators the agent calls as tools.

The LLM explains; arithmetic and thresholds come from code, so the same question always gets the
same number. Rules are the general rules in Ontario's ESA guide; exemptions and special rules
for some industries and jobs are not modelled, and every result says so.
"""
CAVEAT = "General ESA rule; exemptions and special rules apply to some jobs and industries."

OVERTIME_THRESHOLD = 44      # hours per work week
OVERTIME_MULTIPLIER = 1.5    # time and a half


def overtime_pay(hourly_rate, hours_worked, threshold=OVERTIME_THRESHOLD):
    if hourly_rate < 0 or hours_worked < 0:
        raise ValueError("rate and hours must be non-negative")
    regular_hours = min(hours_worked, threshold)
    overtime_hours = max(0.0, hours_worked - threshold)
    overtime_rate = round(hourly_rate * OVERTIME_MULTIPLIER, 2)
    regular = round(regular_hours * hourly_rate, 2)
    overtime = round(overtime_hours * overtime_rate, 2)
    return {
        "regular_hours": regular_hours, "overtime_hours": overtime_hours,
        "overtime_rate": overtime_rate, "regular_pay": regular, "overtime_pay": overtime,
        "total_pay": round(regular + overtime, 2), "note": CAVEAT,
    }


def vacation_entitlement(years_employed, gross_wages=None):
    if years_employed < 0:
        raise ValueError("years_employed must be non-negative")
    weeks, pct = (3, 6.0) if years_employed >= 5 else (2, 4.0)
    out = {"vacation_weeks_per_year": weeks, "vacation_pay_percent": pct, "note": CAVEAT}
    if gross_wages is not None:
        out["vacation_pay"] = round(gross_wages * pct / 100, 2)
    return out


def termination_notice(years_employed):
    """Statutory notice for an individual termination (not mass termination)."""
    if years_employed < 0:
        raise ValueError("years_employed must be non-negative")
    if years_employed < 0.25:
        weeks = 0
    elif years_employed < 1:
        weeks = 1
    elif years_employed < 3:
        weeks = 2
    else:
        weeks = min(int(years_employed), 8)
    return {"notice_weeks": weeks, "note": CAVEAT + " Less than 3 months of employment: no notice required."}


def public_holiday_pay(regular_wages_4_weeks, vacation_pay_4_weeks=0.0):
    return {
        "public_holiday_pay": round((regular_wages_4_weeks + vacation_pay_4_weeks) / 20, 2),
        "formula": "(regular wages + vacation pay payable in the 4 work weeks before the holiday's work week) / 20",
        "note": CAVEAT,
    }


TOOLS = {
    "overtime_pay": overtime_pay,
    "vacation_entitlement": vacation_entitlement,
    "termination_notice": termination_notice,
    "public_holiday_pay": public_holiday_pay,
}
