"""Claim intake API: the case file for one assessment.

A case file holds what InsurAI knows about a claim, from three sources:
  • documents  – the claim form and policy schedule, read by Claude
  • photos     – damage photos, compared with the claimed vehicle and damage
  • notes      – facts the operator types in the Fraud tool's assistant
From these it derives the assessment fields and the red flags. The assistant is
given the same case file with every message, so the two never drift apart.
"""
import asyncio
import json
from datetime import datetime, timezone
from typing import Optional

import anthropic
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.core.security import get_current_user
from backend.db.database import conn as _sdb
from backend.services.audit import record as audit
from backend.services.errors import friendly_error
from backend.services.verdict import assessment_title, compute_verdict
from backend.services.claim_intake import (
    FIELD_LABELS, POLICY_FIELDS, ClaimFormData, IntakeError, PolicyScheduleData,
    _date, check_photos, check_red_flags, derive_fields, extract_document,
    extract_operator_facts, missing_documents, today_lagos,
)

router = APIRouter()

MAX_FILES = 12  # e.g. a 6-page claim form + a policy schedule
MAX_B64_CHARS = 30_000_000  # ~22 MB per file, under the API's 32 MB request limit
PHOTO_GROUP = "photos"

# Which derived assessment fields come from which claim-form fields, so a value the
# operator supplied in a note is tagged "From your note" rather than "From claim form".
_FORM_TO_FIELDS = {
    "vehicle_make": ["Make"], "driver_age": ["Age"], "blame_party": ["Fault"],
    "police_station": ["PoliceReportFiled"], "independent_witnesses": ["WitnessPresent"],
    "date_of_loss": ["Month", "DayOfWeek", "Year", "WeekOfMonth", "AgeOfVehicle", "Days_Policy_Accident"],
    "vehicle_year_of_manufacture": ["AgeOfVehicle"], "accident_location": ["AccidentArea"],
}
_POLICY_TO_FIELDS = {
    "cover_type": ["BasePolicy"], "sum_insured_ngn": ["VehicleValueNGN"], "insured_gender": ["Sex"],
    "insured_date_of_birth": ["AgeOfPolicyHolder"], "period_start": ["Days_Policy_Accident", "Days_Policy_Claim"],
}


class IntakeFile(BaseModel):
    file_data: str = Field(..., max_length=MAX_B64_CHARS)
    file_type: str = ""
    file_name: str = ""
    # Files with the same group are pages of one document and are read together
    # ("claim_form", "policy"). Group "photos" are damage photos, compared with the
    # claim instead of transcribed. Ungrouped files are read on their own.
    group: str = ""


class IntakeRequest(BaseModel):
    files: list[IntakeFile] = Field(..., min_length=1, max_length=MAX_FILES)
    reported_date: Optional[str] = None  # YYYY-MM-DD; defaults to today (Lagos)


def _load(thread_id: str, username: str) -> Optional[dict]:
    row = _sdb.execute("SELECT data FROM case_files WHERE thread_id = ? AND username = ?",
                       (thread_id, username)).fetchone()
    return json.loads(row[0]) if row else None


def _save(thread_id: str, username: str, case: dict) -> None:
    now = datetime.now(timezone.utc).isoformat()
    _sdb.execute("DELETE FROM case_files WHERE thread_id = ? AND username = ?", (thread_id, username))
    _sdb.execute("INSERT INTO case_files (thread_id, username, updated_at, data) VALUES (?, ?, ?, ?)",
                 (thread_id, username, now, json.dumps(case)))
    _sdb.commit()
    _refresh_title(thread_id, username, case)


def _saved_result(thread_id: str, username: str) -> Optional[dict]:
    """The saved model result for an assessment, or None if it hasn't been scored."""
    row = _sdb.execute("SELECT result, risk_level, probability FROM fraud_assessments WHERE thread_id = ? AND username = ?",
                       (thread_id, username)).fetchone()
    if not row:
        return None
    try:
        result = json.loads(row[0]) if row[0] else {}
    except (TypeError, ValueError):
        result = {}
    result.setdefault("risk_level", row[1])
    result.setdefault("probability_pct", round((row[2] or 0) * 100, 1))
    return result


def verdict_for(thread_id: str, username: str) -> Optional[dict]:
    """The claim's single verdict and status line (model result + current checks)."""
    result = _saved_result(thread_id, username)
    case = _load(thread_id, username)
    built = _rebuild(case) if case else None
    if result is None and not case:
        return None
    if result is None and built and built.get("needs_policy"):
        result = {"scored": False}
    return compute_verdict(result, built["red_flags"] if built else [])


def _with_verdict(thread_id: str, username: str, case: Optional[dict]) -> Optional[dict]:
    """Attach the claim's single verdict (model score + checks) for the page."""
    if not case:
        return case
    result = _saved_result(thread_id, username)
    if result is None and case.get("needs_policy"):
        result = {"scored": False}
    return {**case, "verdict": compute_verdict(result, case.get("red_flags", []))}


def policy_known(thread_id: str, username: str, claim: dict) -> bool:
    """Is there a policy start date and confirmed cover to score against? Either a
    policy schedule (or noted policy facts) on the case file, or policy dates the
    operator entered on the form."""
    case = _load(thread_id, username) or {}
    noted = case.get("policy_updates", {})
    if case.get("policy") or any(k in noted for k in ("period_start", "cover_type", "sum_insured_ngn")):
        return True
    return claim.get("Days_Policy_Accident") not in (None, "")


def case_flags(thread_id: str, username: str) -> list:
    case = _load(thread_id, username)
    return _rebuild(case)["red_flags"] if case else []


def _refresh_title(thread_id: str, username: str, case: dict) -> None:
    """Keep an assessed claim's title in line with its verdict when new checks arrive
    (a photo of a different car, a note, a policy schedule…)."""
    try:
        row = _sdb.execute("SELECT risk_level, probability, form_data FROM fraud_assessments WHERE thread_id = ? AND username = ?",
                           (thread_id, username)).fetchone()
        if not row:
            return
        result = _saved_result(thread_id, username)
        make = None
        try:
            fd = json.loads(row[2]) if row[2] else {}
            make = (fd.get("processed") or fd).get("Make")
        except (TypeError, ValueError, AttributeError):
            pass
        make = make or (case.get("fields", {}).get("Make", {}) or {}).get("value")
        verdict = compute_verdict(result, case.get("red_flags", []))
        _sdb.execute("UPDATE sessions SET title = ? WHERE thread_id = ? AND username = ?",
                     (assessment_title(make, verdict), thread_id, username))
        _sdb.commit()
    except Exception as e:
        print(f"⚠️  Could not refresh assessment title: {e}")


def _effective(base: Optional[dict], updates: dict, model_cls):
    """Document values with the operator's noted values on top."""
    if not base and not updates:
        return None
    return model_cls(**{**(base or {}), **{k: v["value"] for k, v in updates.items()}})


def _build(state: dict, reported) -> dict:
    """Derive fields, red flags and checklists from the raw case state."""
    form_updates = state.get("form_updates", {})
    policy_updates = state.get("policy_updates", {})
    f = _effective(state.get("claim_form"), form_updates, ClaimFormData)
    p = _effective(state.get("policy"), policy_updates, PolicyScheduleData)
    fields = derive_fields(f, p, reported)
    # Tag fields that came from the operator's notes
    for src, mapping in ((form_updates, _FORM_TO_FIELDS), (policy_updates, _POLICY_TO_FIELDS)):
        for raw_key in src:
            for fk in mapping.get(raw_key, []):
                if fk in fields:
                    fields[fk] = {**fields[fk], "source": "operator", "note": f"From your note: {raw_key.replace('_', ' ')}"}
    missing_from_policy = [FIELD_LABELS.get(k, k) for k in POLICY_FIELDS if k not in fields]
    photo_evidence = state.get("photo_evidence", [])
    return {
        "claim_form": state.get("claim_form"),
        "policy": state.get("policy"),
        "documents": state.get("documents", []),
        "photo_findings": state.get("photo_findings", []),
        "photo_evidence": photo_evidence,
        "form_updates": form_updates,
        "policy_updates": policy_updates,
        "notes": state.get("notes", []),
        "unreadable": sorted(set(state.get("unreadable", []))),
        "uncertain": sorted(set(state.get("uncertain", []))),
        "reported_date": reported.isoformat(),
        "fields": fields,
        "red_flags": check_red_flags(f, p, reported, state.get("photo_findings", []), photo_evidence),
        "missing_documents": missing_documents(f, p is not None, bool(photo_evidence)),
        "needs_policy": p is None,
        # What the policy schedule would add, and what only the operator can enter
        "policy_would_fill": missing_from_policy,
        "still_needed": missing_from_policy
                        + (["Policyholder age"] if "AgeOfPolicyHolder" not in fields else [])
                        + ["Past claims"],
    }


def _rebuild(case: dict, reported=None) -> dict:
    """Re-run the field and red-flag rules on a saved case (no new reading)."""
    reported = reported or _date(case.get("reported_date", "")) or today_lagos()
    return _build(case, reported)


def _has_content(case: dict) -> bool:
    return bool(case.get("claim_form") or case.get("policy") or case.get("photo_evidence")
                or case.get("form_updates") or case.get("policy_updates"))


def _own_fraud_session(thread_id: str, username: str):
    row = _sdb.execute("SELECT 1 FROM sessions WHERE thread_id = ? AND username = ? AND session_type = 'fraud'",
                       (thread_id, username)).fetchone()
    if not row:
        raise HTTPException(404, "Assessment not found.")


@router.post("/fraud/sessions/{thread_id}/intake")
async def intake(thread_id: str, body: IntakeRequest, current_user: str = Depends(get_current_user)):
    _own_fraud_session(thread_id, current_user)
    state = _load(thread_id, current_user) or {}
    reported = _date(body.reported_date or "") or _date(state.get("reported_date", "")) or today_lagos()

    photos = [f for f in body.files if f.group == PHOTO_GROUP]
    # Pages of the same document are read together, in upload order
    groups: dict[str, list[IntakeFile]] = {}
    for i, f in enumerate(body.files):
        if f.group != PHOTO_GROUP:
            groups.setdefault(f.group or f"__single_{i}", []).append(f)

    async def read(pages: list[IntakeFile]):
        label = pages[0].file_name or "document"
        if len(pages) > 1:
            label = f"{label} + {len(pages) - 1} more page{'s' if len(pages) > 2 else ''}"
        if sum(len(p.file_data) for p in pages) > MAX_B64_CHARS:
            return label, None, "These pages are too large to read together (over ~22 MB). Use smaller photos."
        try:
            return label, await extract_document(pages), None
        except IntakeError as e:
            return label, None, str(e)
        except anthropic.APIError as e:
            return label, None, friendly_error(e, current_user, f"reading {label}")

    results = await asyncio.gather(*(read(pages) for pages in groups.values()))

    errors = []
    documents = list(state.get("documents", []))
    unreadable = list(state.get("unreadable", []))
    uncertain = list(state.get("uncertain", []))
    for name, reading, err in results:
        if err:
            errors.append({"file_name": name, "error": err})
            audit(current_user, "document", "read_failed", f"Could not read {name}", thread_id, {"error": err})
            continue
        kinds = []
        if reading.contains_claim_form:
            state["claim_form"] = reading.claim_form.model_dump()
            kinds.append("claim form")
        if reading.contains_policy_schedule:
            state["policy"] = reading.policy.model_dump()
            kinds.append("policy schedule")
        kind = " + ".join(kinds) or (reading.other_document_description or "other document")
        documents.append({"file_name": name, "kind": kind, "handwritten": reading.handwritten})
        unreadable += reading.unreadable_fields
        uncertain += reading.uncertain_fields
        audit(current_user, "document", "read",
              f"Read {name} ({kind}{', handwritten' if reading.handwritten else ''})", thread_id,
              {"kind": kind, "handwritten": reading.handwritten,
               "unreadable": reading.unreadable_fields, "uncertain": reading.uncertain_fields})
    state.update(documents=documents, unreadable=unreadable, uncertain=uncertain)

    # Damage photos: compare with what the (now updated) claim says
    if photos:
        current = _build(state, reported)
        f = ClaimFormData(**current["claim_form"]) if current.get("claim_form") else None
        p = PolicyScheduleData(**current["policy"]) if current.get("policy") else None
        try:
            observations = await check_photos(photos, f, p)
            kept = [o for o in state.get("photo_evidence", []) if o["file_name"] not in {x["file_name"] for x in observations}]
            state["photo_evidence"] = kept + observations
            for o in observations:
                verdict = {"yes": "matches the claimed vehicle", "no": "does NOT match the claimed vehicle",
                           "unclear": "vehicle can't be confirmed"}[o["matches_claimed_vehicle"]]
                audit(current_user, "document", "photo_compared", f"Compared {o['file_name']} with the claim: {verdict}",
                      thread_id, {k: o.get(k) for k in ("vehicles_seen", "plate_seen", "damage_seen",
                                                        "vehicle_reason", "damage_matches_claim", "damage_reason")})
        except IntakeError as e:
            print(f"⚠️  Photo comparison failed: {e}")
            errors.append({"file_name": ", ".join(x.file_name for x in photos), "error": "The photos couldn't be compared with the claim. Try again."})
        except anthropic.APIError as e:
            errors.append({"file_name": ", ".join(x.file_name for x in photos), "error": friendly_error(e, current_user, "photo comparison")})

    case = _build(state, reported)
    if _has_content(case):
        _save(thread_id, current_user, case)
        flags = case["red_flags"]
        high = sum(1 for x in flags if x["level"] == "high")
        audit(current_user, "assessment", "intake_checked",
              f"Checked the claim file: {len(case['fields'])} fields filled, {len(flags)} red flags ({high} high)",
              thread_id, {"red_flags": [x["title"] for x in flags], "fields_filled": sorted(case["fields"])})
    return {**_with_verdict(thread_id, current_user, case), "errors": errors}


@router.get("/fraud/sessions/{thread_id}/case")
def get_case(thread_id: str, current_user: str = Depends(get_current_user)):
    case = _load(thread_id, current_user)
    # Re-run the rules so improvements apply to case files saved earlier
    return {"case": _with_verdict(thread_id, current_user, _rebuild(case)) if case else None}


class ReportedDate(BaseModel):
    reported_date: str


@router.patch("/fraud/sessions/{thread_id}/case")
def set_reported_date(thread_id: str, body: ReportedDate, current_user: str = Depends(get_current_user)):
    case = _load(thread_id, current_user)
    if not case:
        raise HTTPException(404, "Upload the claim documents first.")
    d = _date(body.reported_date)
    if not d:
        raise HTTPException(422, "Use the format YYYY-MM-DD.")
    if d > today_lagos():
        raise HTTPException(422, "The report date can't be in the future.")
    new = _rebuild(case, d)
    _save(thread_id, current_user, new)
    audit(current_user, "assessment", "reported_date_set", f"Set the date reported to {d:%d %b %Y}", thread_id)
    return {"case": _with_verdict(thread_id, current_user, new)}


class OperatorNote(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


@router.post("/fraud/sessions/{thread_id}/notes")
async def add_note(thread_id: str, body: OperatorNote, current_user: str = Depends(get_current_user)):
    """Pick claim facts out of what the operator typed in the assistant and add them
    to the case file, so the checks and the form reflect them."""
    _own_fraud_session(thread_id, current_user)
    try:
        facts = await extract_operator_facts(body.text)
    except IntakeError as e:
        print(f"⚠️  Note reading failed: {e}")
        return {"case": None, "added": {}}
    except anthropic.APIError as e:
        friendly_error(e, current_user, "reading a note")  # logged; the chat already showed the error
        return {"case": None, "added": {}}
    added = {**facts.claim_form_updates, **facts.policy_updates}
    if not added:
        return {"case": None, "added": {}}
    state = _load(thread_id, current_user) or {}
    now = datetime.now(timezone.utc).isoformat()
    for key, value in facts.claim_form_updates.items():
        state.setdefault("form_updates", {})[key] = {"value": value, "at": now, "by": current_user}
    for key, value in facts.policy_updates.items():
        state.setdefault("policy_updates", {})[key] = {"value": value, "at": now, "by": current_user}
    state.setdefault("notes", []).append({"text": body.text[:1000], "summary": facts.summary, "at": now, "by": current_user})
    case = _rebuild(state)
    _save(thread_id, current_user, case)
    audit(current_user, "assessment", "note_added",
          f"Added from your note: {facts.summary or ', '.join(k.replace('_', ' ') for k in added)}", thread_id,
          {"updates": added})
    return {"case": _with_verdict(thread_id, current_user, case), "added": added}


def add_photo_finding(thread_id: str, username: str, file_name: str, result: dict) -> None:
    """Called by the photo-metadata endpoint so EXIF results join the claim's red flags."""
    try:
        state = _load(thread_id, username) or {}
        findings = [p for p in state.get("photo_findings", []) if p.get("file_name") != file_name]
        findings.append({"file_name": file_name, "integrity": result.get("integrity"), "message": result.get("message")})
        state["photo_findings"] = findings
        _save(thread_id, username, _rebuild(state))
    except Exception as e:
        print(f"⚠️  Could not add photo finding to case file: {e}")


def case_context_for_agent(thread_id: str, username: str) -> str:
    """A short summary of the case file, given to the Fraud tool's assistant with each
    message so it knows what is already on record."""
    case = _load(thread_id, username)
    if not case or not _has_content(case):
        return ""
    case = _rebuild(case)
    lines = ["CASE FILE ON RECORD (already uploaded and checked; never ask for these again):"]
    if case["documents"]:
        lines.append("Documents read: " + "; ".join(f"{d['file_name']} ({d['kind']})" for d in case["documents"]))
    f = _effective(case.get("claim_form"), case.get("form_updates", {}), ClaimFormData)
    if f:
        lines.append(f"Claimed vehicle: {f.vehicle_make} {f.vehicle_model} {f.vehicle_year_of_manufacture}, reg {f.vehicle_reg_no or 'not given'}.")
        lines.append(f"Loss: {f.date_of_loss or '?'} {f.time_of_loss} at {f.accident_location or '?'}. Damage: {f.damage_extent or 'not given'}.")
        if f.narrative:
            lines.append(f"Account: {f.narrative[:500]}")
    p = _effective(case.get("policy"), case.get("policy_updates", {}), PolicyScheduleData)
    if p:
        lines.append(f"Policy: {p.cover_type or '?'} {p.use_class}, sum insured ₦{p.sum_insured_ngn or '?'}, "
                     f"{p.period_start or '?'} to {p.period_end or '?'}, vehicle reg {p.vehicle_reg_no or '?'}.")
    else:
        lines.append("Policy schedule: NOT uploaded yet.")
    for o in case.get("photo_evidence", []):
        lines.append(f"Photo {o['file_name']}: shows {o.get('vehicles_seen') or 'no clear vehicle'}; "
                     f"matches claimed vehicle: {o['matches_claimed_vehicle']} ({o.get('vehicle_reason', '')}); "
                     f"damage fits claim: {o['damage_matches_claim']}.")
    if case.get("notes"):
        lines.append("Operator notes: " + " | ".join(n.get("summary") or n["text"][:120] for n in case["notes"][-5:]))
    flags = case["red_flags"]
    if flags:
        lines.append("Red flags: " + "; ".join(f"[{x['level']}] {x['title']}" for x in flags))
    if case["still_needed"]:
        lines.append("Still needed for scoring: " + ", ".join(case["still_needed"]))
    return "\n".join(lines)
