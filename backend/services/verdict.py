"""One verdict and one status line per claim.

Used by the verdict card, the Model score card, the assessment title and the
past-assessments list, so they never disagree.

Verdict: any High check → refer to investigation, whatever the score.
Otherwise the model score decides.

Status line, checked in this order:
  1. No policy schedule      → not scored
  2. A High check failed     → "{score}% · {label}, but overruled: {reason}."
  3. Fault not confirmed     → "{score}% · {label}. Scored as if the insured was at fault…"
  4. Everything confirmed    → "{score}% · {label}. Main factor: {top risk-raising factor}."
The line never relies on what the claimant asserted (e.g. who was at fault) or on
values the model had to assume, and never shows impact numbers or column names.
"""
import re
from typing import Optional

OUTCOMES = {
    "refer": "Refer to investigation",
    "review": "Review before paying",
    "normal": "No red flags found",
    "pending": "Not scored yet",
}
RISK_WORD = {"HIGH": "High", "MEDIUM": "Medium", "LOW-MEDIUM": "Low–medium", "LOW": "Low"}
NOT_SCORED_LINE = "Not scored yet. Upload the policy schedule to get a fraud score."

# High checks in plain words, for "…but overruled: …"
_OVERRULE_WORDS = {
    "Photo doesn't show the claimed vehicle": "the photos show a different vehicle",
    "Plate in photo doesn't match the claim": "the plate in the photos doesn't match the claim",
    "Possible undisclosed commercial use": "the car was being used commercially on a private policy",
    "Loss soon after policy start": "the loss came soon after the policy started",
    "Loss before policy start": "the loss happened before the policy started",
    "Loss after policy expiry": "the loss happened after the policy expired",
    "Chassis number doesn't match the policy": "the chassis number doesn't match the policy",
    "Registration number doesn't match the policy": "the registration number doesn't match the policy",
    "Engine number doesn't match the policy": "the engine number doesn't match the policy",
    "Vehicle make doesn't match the policy": "the vehicle make doesn't match the policy",
    "Injuries but no police report": "injuries were reported but there is no police report",
    "Date of loss is after the report date": "the date of loss is after the report date",
}

# Model inputs in plain words (value-aware where it helps)
_DISPLAY = {"Liability": "Third Party", "All Perils": "Comprehensive", "Sedan": "Saloon", "Utility": "Sports Utility / utility"}


def factor_phrase(feature: str, value) -> Optional[str]:
    v = str(value).strip()
    vl = v.lower()
    shown = _DISPLAY.get(v, v)
    phrases = {
        "Days_Policy_Accident": "the loss came on the day the policy started" if vl == "none"
            else f"the loss came {v} days after the policy started",
        "Days_Policy_Claim": "the claim came on the day the policy started" if vl == "none"
            else f"the claim came {v} days after the policy started",
        "PastNumberOfClaims": "no past claims" if vl == "none" else f"{v} past claim{'s' if v != '1' else ''}",
        "AgeOfVehicle": "a new vehicle" if vl == "new" else f"vehicle age: {v}",
        "AgeOfPolicyHolder": f"policyholder aged {v}",
        "Age": f"claimant aged {v}",
        "PoliceReportFiled": "no police report filed" if vl == "no" else "a police report was filed",
        "WitnessPresent": "no independent witness" if vl == "no" else "an independent witness was present",
        "BasePolicy": f"{shown} cover",
        "VehicleCategory": f"{shown} vehicle category",
        "VehiclePrice": "the vehicle's value band",
        "Make": f"vehicle make ({shown})",
        "AddressChange_Claim": "no recent change of address" if vl == "no change" else f"address changed {v} before the claim",
        "AccidentArea": f"{v.lower()} accident location",
        "AgentType": f"policy sold through an {v.lower()} agent",
        "Month": f"accident in {v}",
        "MonthClaimed": f"claim made in {v}",
        "DayOfWeek": f"accident on a {v}",
        "DayOfWeekClaimed": f"claim made on a {v}",
        "WeekOfMonth": f"accident in week {v} of the month",
        "WeekOfMonthClaimed": f"claim made in week {v} of the month",
        "NumberOfCars": f"{v} insured",
        "MaritalStatus": f"marital status: {v.lower()}",
        "Year": f"claim year {v}",
        "Fault": "the policyholder was at fault" if vl == "policy holder" else "a third party was at fault",
        "Sex": "the policyholder's sex",
    }
    return phrases.get(feature)


# Never the "main factor": not applicable in Nigeria, or not meaningful to staff
_NEVER_MAIN = {"DriverRating", "Deductible", "NumberOfSuppliments", "Sex", "RepNumber", "PolicyNumber"}


def main_factor(result: dict) -> Optional[str]:
    assumed = {a.get("field") for a in result.get("auto_filled") or []}
    for f in result.get("factors") or []:
        feat = f.get("feature")
        if f.get("direction") != "increases risk" or feat in _NEVER_MAIN or feat in assumed:
            continue
        if feat == "Fault" and not result.get("fault_confirmed"):
            continue  # never lean on the claimant's own account
        phrase = factor_phrase(feat, f.get("value"))
        if phrase:
            return phrase
    return None


def _sentence(flag: dict) -> str:
    detail = (flag.get("detail") or "").strip()
    # The headline doesn't need the file name ("photo_2.jpg: …"); the checks list keeps it
    detail = re.sub(r"^[\w.\- ]+\.(?:jpe?g|png|webp|gif|heic|pdf):\s*", "", detail, flags=re.I)
    title = re.sub(r"\s*\(\d+ photos\)$", "", flag["title"])
    if detail:
        return detail[0].upper() + detail[1:]
    return f"{title}."


def _plain_high(flag: dict) -> str:
    title = re.sub(r"\s*\(\d+ photos\)$", "", flag["title"])
    return _OVERRULE_WORDS.get(title, title[0].lower() + title[1:])


def status_line(result: Optional[dict], flags: list) -> Optional[str]:
    """The one-line summary of the model score, or None if nothing was run yet."""
    if result is None:
        return None
    if not result.get("scored", True):
        return NOT_SCORED_LINE
    pct, risk = result.get("probability_pct"), (result.get("risk_level") or "").upper()
    head = f"{pct}% · {RISK_WORD.get(risk, risk.title())}"
    high = [f for f in flags or [] if f.get("level") == "high"]
    if high:
        return f"{head}, but overruled: {_plain_high(high[0])}."
    if not result.get("fault_confirmed"):
        if result.get("fault_used") == "Policy Holder":
            return f"{head}. Scored as if the insured was at fault, until a police report or adjuster confirms otherwise."
        return f"{head}. Fault isn't confirmed yet, so the less favourable fault was used until a police report or adjuster confirms it."
    mf = main_factor(result)
    return f"{head}. Main factor: {mf}." if mf else f"{head}. No single factor stands out."


def compute_verdict(result: Optional[dict], flags: list) -> dict:
    """result: the saved assessment result (or None if not run yet)."""
    flags = flags or []
    high = [f for f in flags if f.get("level") == "high"]
    medium = [f for f in flags if f.get("level") == "medium"]
    scored = bool(result) and result.get("scored", True)
    risk = (result or {}).get("risk_level", "").upper() if scored else ""
    pct = (result or {}).get("probability_pct")

    if high:
        outcome, reason = "refer", _sentence(high[0])
        supporting = [f["title"] for f in (high[1:] + medium) if f["title"] != high[0]["title"]][:2]
    elif risk == "HIGH":
        outcome, reason = "refer", f"The fraud model scored this claim high risk ({pct}%)."
        supporting = [f["title"] for f in medium[:2]]
    elif risk == "MEDIUM":
        outcome, reason = "review", f"The fraud model scored this claim medium risk ({pct}%)."
        supporting = [f["title"] for f in medium[:2]]
    elif risk in ("LOW", "LOW-MEDIUM"):
        outcome = "normal"
        reason = "No high-risk check failed and the model scored this claim low." + (
            " Proceed with normal checks." if not medium else " Look at the points below before paying.")
        supporting = [f["title"] for f in medium[:2]]
    else:
        outcome = "pending"
        reason = ("Upload the policy schedule to get a fraud score." if result is not None
                  else "Upload the claim documents or fill in the form, then run the assessment.")
        supporting = [f["title"] for f in medium[:2]]

    return {"outcome": outcome, "label": OUTCOMES[outcome], "reason": reason, "supporting": supporting,
            "high_count": len(high), "status_line": status_line(result, flags)}


def assessment_title(make: Optional[str], verdict: dict) -> str:
    return f"{(make or 'Vehicle').strip() or 'Vehicle'} — {verdict['label']}"
