"""Claim intake: read a motor claim form (and optionally the policy schedule),
fill the fraud-assessment fields from it, and check it for red flags.

Three steps, kept separate so each can be tested on its own:
1. extract_document()  – Claude reads one uploaded file (typed or handwritten,
                          PDF or photo) into a fixed structure.
2. derive_fields()     – plain Python turns what was read into the fields the
                          Fraud tool's form uses, recording where each came from.
3. check_red_flags()   – plain-Python rules from backend/knowledge/fraud_red_flags.md
                          and naicom_claims_sla.md. Signals for review, never verdicts.
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

import anthropic
from pydantic import BaseModel, Field, ValidationError, field_validator

# Reading handwriting reliably is the hard part of this step, so it uses the most
# capable default model. Override with INTAKE_MODEL (e.g. claude-sonnet-5-5) to save cost.
INTAKE_MODEL = os.getenv("INTAKE_MODEL", "claude-opus-5-5")
LAGOS = ZoneInfo("Africa/Lagos")

_client: anthropic.AsyncAnthropic | None = None


def _anthropic() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic()
    return _client


# ── 1. What Claude reads from a document ────────────────────────────────────
# Words people write in a box that mean "nothing here"
_PLACEHOLDERS = {"none", "nil", "n/a", "na", "-", "--", "—", "not known", "unknown", "not applicable",
                 "nothing", "no one", "nobody", "not given", "not available", "null", "xx", "x"}


def _is_placeholder(v: str) -> bool:
    return (v or "").strip().strip("()[].").strip().lower() in _PLACEHOLDERS


class _Doc(BaseModel):
    """Treats placeholder answers ("none", "nil", "N/A", "(not known)") as blank."""
    @field_validator("*", mode="before")
    @classmethod
    def _blank_placeholders(cls, v):
        if isinstance(v, str):
            return "" if _is_placeholder(v) else v.strip()
        if isinstance(v, list):
            return [x for x in v if not (isinstance(x, str) and (_is_placeholder(x) or not x.strip()))]
        return v


YesNo = str  # "yes" / "no" / "" — normalised by _yn()


class ClaimFormData(_Doc):
    claim_no: str = Field(default="", description="Claim number, as written")
    insured_name: str = ""
    policy_no: str = ""
    insured_address: str = ""
    insured_occupation: str = ""
    insured_phone: str = ""
    driver_name: str = ""
    driver_age: str = Field(default="", description="Driver's age in years, digits only")
    driver_licence_no: str = ""
    driver_licence_issue_date: str = Field(default="", description="Date beside the licence number, YYYY-MM-DD")
    driver_first_licence_date: str = Field(default="", description="Date first licence obtained, YYYY-MM-DD")
    driver_permanent_employee: YesNo = ""
    driver_refused_insurance: YesNo = ""
    driver_convicted: YesNo = ""
    driver_conviction_details: str = ""
    driver_owns_vehicle: YesNo = ""
    vehicle_make: str = ""
    vehicle_model: str = Field(default="", description="Model name if written (e.g. Camry), else empty")
    vehicle_year_of_manufacture: str = Field(default="", description="Four-digit year")
    vehicle_reg_no: str = ""
    engine_no: str = ""
    chassis_no: str = ""
    vehicle_purpose: str = Field(default="", description="What the vehicle was being used for at the time, as written")
    passengers_carried: str = ""
    unladen_weight: str = ""
    carrying_capacity: str = ""
    accident_location: str = ""
    date_of_loss: str = Field(default="", description="YYYY-MM-DD")
    time_of_loss: str = Field(default="", description="24-hour HH:MM")
    speed: str = ""
    lights_on: YesNo = ""
    horn_sounded: YesNo = ""
    distance_from_kerb: str = ""
    blame_as_written: str = Field(default="", description="Answer to 'Whom do you think was to blame', as written")
    blame_party: str = Field(default="", description="insured_driver | other_party | shared | unclear | empty")
    narrative: str = Field(default="", description="How the accident happened, transcribed in full")
    inspection_location: str = ""
    damage_extent: str = ""
    estimate_attached: YesNo = ""
    other_vehicle_involved: YesNo = ""
    other_vehicle_reg_no: str = ""
    other_vehicle_owner: str = ""
    other_vehicle_driver: str = ""
    other_vehicle_damage: str = ""
    injured_persons: list[str] = Field(default_factory=list)
    claim_made_against_insured: YesNo = ""
    claim_made_by: str = ""
    police_witnessed: YesNo = ""
    police_took_particulars: YesNo = ""
    police_station: str = ""
    passenger_witnesses: list[str] = Field(default_factory=list)
    independent_witnesses: list[str] = Field(default_factory=list)
    sketch_present: YesNo = ""
    vehicle_category_guess: str = Field(default="",
        description="Saloon | Sports Utility | Jeep | Truck | Pickup | unknown — best fit from make, model, body type, weight and capacity")
    accident_area_guess: str = Field(default="", description="Urban | Rural | unknown")


class PolicyScheduleData(_Doc):
    policy_no: str = ""
    insured_name: str = ""
    insured_date_of_birth: str = Field(default="", description="YYYY-MM-DD, only if written")
    insured_gender: str = Field(default="", description="Male | Female | empty — only if the document states it explicitly")
    cover_type: str = Field(default="", description="Third Party | Third Party Fire and Theft | Comprehensive | other | empty")
    use_class: str = Field(default="", description="private | commercial | empty")
    sum_insured_ngn: str = Field(default="", description="Digits only, no commas or ₦")
    premium_ngn: str = Field(default="", description="Digits only")
    period_start: str = Field(default="", description="YYYY-MM-DD")
    period_end: str = Field(default="", description="YYYY-MM-DD")
    vehicle_make: str = ""
    vehicle_model: str = ""
    vehicle_reg_no: str = ""
    engine_no: str = ""
    chassis_no: str = ""
    vehicle_year_of_manufacture: str = ""
    vehicle_body_type: str = ""
    intermediary: str = Field(default="", description="Broker or agent named on the schedule; 'direct' if it says sold direct; empty if not stated")
    vehicles_on_policy: str = Field(default="", description="How many vehicles the policy covers, digits only; empty if not stated")


class DocumentReading(BaseModel):
    contains_claim_form: bool = False
    contains_policy_schedule: bool = False
    other_document_description: str = Field(default="", description="If it is neither, what it is (e.g. police report, repair estimate)")
    handwritten: bool = False
    claim_form: ClaimFormData = Field(default_factory=ClaimFormData)
    policy: PolicyScheduleData = Field(default_factory=PolicyScheduleData)
    unreadable_fields: list[str] = Field(default_factory=list, description="Field names whose handwriting could not be read")
    uncertain_fields: list[str] = Field(default_factory=list, description="Field names read with low confidence")


_SYSTEM = """You read Nigerian motor insurance documents for a claims team and transcribe them into a fixed structure.

Rules:
- Copy what is written. Never invent, guess or "correct" a value. If a box is blank or says none/nil/N/A/not known, return "" (or []).
- The document may be typed or handwritten. If handwriting can't be read, leave the value "" and list the field name in unreadable_fields. If you read it but aren't sure, keep your best reading and list it in uncertain_fields.
- Dates in Nigeria are written day first (12/03/2026 = 12 March 2026). Return dates as YYYY-MM-DD.
- Times: 24-hour HH:MM ("9.30pm" → "21:30").
- Money: digits only ("₦6,800,000" → "6800000").
- Fill only the section(s) the document actually contains (claim_form and/or policy); leave the other section's values empty.
- blame_party: insured_driver if the form blames the insured's own driver/vehicle, other_party if it blames the other vehicle/driver/person, shared if both, unclear otherwise.
- vehicle_category_guess and accident_area_guess are your best judgement; use "unknown" when there is too little to go on.
- insured_gender only if the document explicitly states sex/gender. Do not infer it from a name or title.
- intermediary: the broker or agent named on a policy schedule; "direct" only if it says the policy was sold direct.
- vehicles_on_policy: the number of vehicles the policy covers (count the vehicle list on a fleet schedule)."""


def _content_block(file_data: str, file_type: str, file_name: str) -> dict:
    name = (file_name or "").lower()
    if file_type == "application/pdf" or name.endswith(".pdf"):
        return {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": file_data}}
    media = file_type if file_type.startswith("image/") else (
        "image/png" if name.endswith(".png") else "image/webp" if name.endswith(".webp") else "image/jpeg")
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": file_data}}


class IntakeError(Exception):
    pass


def _parse_json(text: str, model_cls):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return model_cls.model_validate_json(text[start:end + 1])


async def _ask_json(content: list, model_cls, system: str, effort: str = "medium"):
    """One Claude call that must answer with JSON matching model_cls. The schema goes
    in the prompt (some are too large for strict structured outputs) and is
    validated here, with one retry on a malformed reply."""
    schema = json.dumps(model_cls.model_json_schema(), separators=(",", ":"))
    messages = [{"role": "user", "content": content + [{"type": "text", "text": (
        "Reply with ONLY one JSON object (no prose, no code fence) that matches this JSON Schema. "
        "Include every field; use \"\" or [] when there is nothing to report.\n" + schema)}]}]
    client = _anthropic()

    async def call(msgs):
        common = dict(model=INTAKE_MODEL, max_tokens=16000, system=system,
                      thinking={"type": "adaptive"}, output_config={"effort": effort}, messages=msgs)
        try:
            # Server-side fallback: if Claude declines on a policy classifier, the API
            # retries on a fallback model in the same call. SDK 0.97 has no named
            # parameter for it yet, so it goes in extra_body.
            return await client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"}, **common)
        except anthropic.BadRequestError as e:
            if "fallback" not in str(e).lower():
                raise
            return await client.beta.messages.create(**common)

    resp = await call(messages)
    for attempt in range(2):
        if resp.stop_reason == "refusal":
            raise IntakeError("The request was declined.")
        if resp.stop_reason == "max_tokens":
            raise IntakeError("The reply was cut off. Try fewer or clearer files.")
        text = "".join(b.text for b in resp.content if b.type == "text")
        try:
            return _parse_json(text, model_cls)
        except (ValueError, ValidationError) as e:
            if attempt == 1:
                raise IntakeError("The result couldn't be understood. Try again.") from e
            messages = messages + [
                {"role": "assistant", "content": [b for b in resp.content if b.type == "text"] or text},
                {"role": "user", "content": f"That reply was not valid against the schema: {str(e)[:500]}. "
                                            "Reply again with ONLY the corrected JSON object."},
            ]
            resp = await call(messages)
    raise IntakeError("No usable reply.")


def _parse_reading(text: str) -> DocumentReading:
    return _parse_json(text, DocumentReading)


async def extract_document(pages: list) -> DocumentReading:
    """One Claude call per document. `pages` are the uploaded files that make up one
    document (e.g. three photos of a handwritten claim form), each with file_data,
    file_type and file_name."""
    names = [p.file_name or f"page {i + 1}" for i, p in enumerate(pages)]
    intro = (f"File name: {names[0]}. Transcribe this document." if len(pages) == 1 else
             f"These {len(pages)} files are the pages of ONE document, in order: {', '.join(names)}. "
             "Transcribe the document as a whole.")
    content = [*[_content_block(p.file_data, p.file_type or "", p.file_name or "") for p in pages],
               {"type": "text", "text": intro}]
    try:
        return _normalise(await _ask_json(content, DocumentReading, _SYSTEM, "medium"))
    except IntakeError as e:
        raise IntakeError(f"The document could not be read. {e}") from e


# ── Photo evidence: do the photos show the claimed vehicle and damage? ──────
class PhotoObservation(BaseModel):
    file_name: str = ""
    shows_vehicle: bool = False
    vehicles_seen: str = Field(default="", description="Each vehicle visible: make/model if identifiable, body type, colour")
    plate_seen: str = Field(default="", description="Registration plate text if readable, else empty")
    damage_seen: str = Field(default="", description="Where and what damage is visible")
    matches_claimed_vehicle: str = Field(default="unclear", description="yes | no | unclear")
    vehicle_reason: str = Field(default="", description="One sentence: why it does or doesn't match the claimed vehicle")
    damage_matches_claim: str = Field(default="unclear", description="yes | no | unclear")
    damage_reason: str = Field(default="", description="One sentence: does the damage fit what the claim describes")


class PhotoCheckResult(BaseModel):
    photos: list[PhotoObservation] = Field(default_factory=list)


_PHOTO_SYSTEM = """You compare accident photos with a motor insurance claim for a Nigerian claims team.
Describe only what is visible. Never guess a plate or a model you can't actually see.
matches_claimed_vehicle: "no" only when the photo clearly shows a different vehicle (different make, model,
body type, or a readable plate that differs). "unclear" when the vehicle can't be identified well enough.
damage_matches_claim: compare the visible damage (location and type) with the claimed damage and account.
"unclear" when the claim gives no damage description or the damage isn't visible.
These are observations for a human reviewer, never accusations."""


def _claimed_vehicle_text(form: Optional["ClaimFormData"], policy: Optional["PolicyScheduleData"]) -> str:
    parts = []
    if form:
        parts.append(f"Claim form vehicle: {form.vehicle_make} {form.vehicle_model} {form.vehicle_year_of_manufacture}, "
                     f"reg {form.vehicle_reg_no or 'not given'}.")
        parts.append(f"Claimed damage: {form.damage_extent or 'not given'}.")
        if form.narrative:
            parts.append(f"How it happened (claim form): {form.narrative[:600]}")
        if form.other_vehicle_involved == "yes":
            parts.append(f"Other vehicle: reg {form.other_vehicle_reg_no or 'not given'}.")
    if policy:
        parts.append(f"Policy vehicle: {policy.vehicle_make} {policy.vehicle_model} {policy.vehicle_year_of_manufacture}, "
                     f"{policy.vehicle_body_type}, reg {policy.vehicle_reg_no or 'not given'}.")
    return "\n".join(parts) or "No claim details on record yet."


async def check_photos(photos: list, form: Optional["ClaimFormData"], policy: Optional["PolicyScheduleData"]) -> list[dict]:
    names = [p.file_name or f"photo {i + 1}" for i, p in enumerate(photos)]
    content = [*[_content_block(p.file_data, p.file_type or "", p.file_name or "") for p in photos],
               {"type": "text", "text": (
                   f"Photos, in order: {', '.join(names)}.\n\nWhat the claim says:\n"
                   f"{_claimed_vehicle_text(form, policy)}\n\n"
                   "For each photo, fill one entry in `photos` (same order, with its file_name).")}]
    result = await _ask_json(content, PhotoCheckResult, _PHOTO_SYSTEM, "medium")
    out = []
    for i, ob in enumerate(result.photos):
        d = ob.model_dump()
        d["file_name"] = names[i] if i < len(names) else (ob.file_name or "photo")
        d["matches_claimed_vehicle"] = _pick(ob.matches_claimed_vehicle, ("yes", "no"), "unclear")
        d["damage_matches_claim"] = _pick(ob.damage_matches_claim, ("yes", "no"), "unclear")
        out.append(d)
    return out


# ── Facts the operator types in the chat ────────────────────────────────────
class OperatorFacts(BaseModel):
    claim_form_updates: dict[str, str | list[str]] = Field(default_factory=dict, description="claim form field name → value")
    policy_updates: dict[str, str] = Field(default_factory=dict, description="policy field name → value")
    summary: str = Field(default="", description="One line: what the note added, or empty if it added no claim facts")


def _fact_system() -> str:
    return ("You pick out claim FACTS that a Nigerian claims handler states in a chat message, so they can be added "
            "to the claim file. Only facts stated plainly in the message; never infer, never copy from the existing "
            "record, never include questions or instructions. Use these exact field names. "
            f"Claim form fields: {', '.join(ClaimFormData.model_fields)}. "
            f"Policy fields: {', '.join(PolicyScheduleData.model_fields)}. "
            "Dates YYYY-MM-DD (Nigerian dates are day first), times HH:MM 24h, money digits only, yes/no fields 'yes' or 'no'. "
            "If the message states no claim facts, return empty objects.")


async def extract_operator_facts(text: str) -> OperatorFacts:
    content = [{"type": "text", "text": f"Claims handler's message:\n\"\"\"{text[:4000]}\"\"\""}]
    facts = await _ask_json(content, OperatorFacts, _fact_system(), "low")
    facts.claim_form_updates = {k: v for k, v in facts.claim_form_updates.items() if k in ClaimFormData.model_fields}
    facts.policy_updates = {k: v for k, v in facts.policy_updates.items() if k in PolicyScheduleData.model_fields}
    return facts


def _yn(v: str) -> str:
    v = (v or "").strip().lower()
    return "yes" if v in ("yes", "y", "true") else "no" if v in ("no", "n", "false") else ""


def _pick(v: str, options: tuple[str, ...], default: str = "") -> str:
    v = (v or "").strip().lower()
    return next((o for o in options if o.lower() == v), default)


def _normalise(r: "DocumentReading") -> "DocumentReading":
    f, p = r.claim_form, r.policy
    for name, info in ClaimFormData.model_fields.items():
        if info.annotation is str and name.startswith(("driver_permanent", "driver_refused", "driver_convicted",
                "driver_owns", "lights_on", "horn_sounded", "estimate_attached", "other_vehicle_involved",
                "claim_made_against", "police_witnessed", "police_took", "sketch_present")):
            setattr(f, name, _yn(getattr(f, name)))
    f.blame_party = _pick(f.blame_party, ("insured_driver", "other_party", "shared", "unclear"))
    f.vehicle_category_guess = _pick(f.vehicle_category_guess, ("Saloon", "Sports Utility", "Jeep", "Truck", "Pickup"), "unknown")
    f.accident_area_guess = _pick(f.accident_area_guess, ("Urban", "Rural"), "unknown")
    p.insured_gender = _pick(p.insured_gender, ("Male", "Female"))
    p.cover_type = _pick(p.cover_type, ("Third Party", "Third Party Fire and Theft", "Comprehensive", "other"))
    p.use_class = _pick(p.use_class, ("private", "commercial"))
    return r


# ── 2. Fill the Fraud tool's fields ─────────────────────────────────────────
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MAKE_ALIASES = {"mercedes-benz": "Mercedes", "mercedes benz": "Mercedes", "benz": "Mercedes",
                "volkswagen": "VW", "vw": "VW", "toyota": "Toyota", "honda": "Honda", "lexus": "Lexus",
                "nissan": "Nissan", "hyundai": "Hyundai", "kia": "Kia", "ford": "Ford", "peugeot": "Peugeot",
                "mazda": "Mazda", "bmw": "BMW", "chevrolet": "Chevrolet", "dodge": "Dodge", "pontiac": "Pontiac"}

# Labels for "upload the policy schedule to fill …"
FIELD_LABELS = {
    "BasePolicy": "Cover type", "VehicleValueNGN": "Vehicle value", "Sex": "Gender",
    "AgeOfPolicyHolder": "Policyholder age", "Days_Policy_Accident": "Days policy → accident",
    "Days_Policy_Claim": "Days policy → claim", "PastNumberOfClaims": "Past claims",
}
# What the policy schedule is expected to fill (policyholder age usually isn't on it)
POLICY_FIELDS = ["BasePolicy", "VehicleValueNGN", "Sex", "Days_Policy_Accident", "Days_Policy_Claim"]


def _date(s: str) -> Optional[date]:
    s = (s or "").strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def _int(s: str) -> Optional[int]:
    m = re.search(r"\d+", s or "")
    return int(m.group()) if m else None


def _days_band(n: int) -> str:
    # Bands the fraud model was trained on
    if n <= 0:
        return "none"
    if n <= 7:
        return "1 to 7"
    if n <= 15:
        return "8 to 15"
    if n <= 30:
        return "15 to 30"
    return "more than 30"


def _years_between(a: date, b: date) -> int:
    return b.year - a.year - ((b.month, b.day) < (a.month, a.day))


def derive_fields(form: Optional[ClaimFormData], policy: Optional[PolicyScheduleData],
                  reported: date) -> dict:
    """Return {field: {value, source, note}} using the Fraud tool's field names and
    display values. source is one of: form, policy, calculated, suggested."""
    out: dict = {}

    def put(key, value, source, note=""):
        if value not in (None, ""):
            out[key] = {"value": str(value), "source": source, "note": note}

    loss = _date(form.date_of_loss) if form else None

    if form:
        make = MAKE_ALIASES.get(form.vehicle_make.strip().lower(), form.vehicle_make.strip().title())
        put("Make", make, "form", "2(a) Make of vehicle")
        if form.vehicle_category_guess not in ("unknown", ""):
            put("VehicleCategory", form.vehicle_category_guess, "suggested", "From make, model and capacity — please confirm")
        put("Age", _int(form.driver_age), "form", "1(a) Driver's age")
        if form.blame_party == "insured_driver":
            put("Fault", "Policy Holder", "form", f"3(h) “{form.blame_as_written}”")
        elif form.blame_party == "other_party":
            put("Fault", "Third Party", "form", f"3(h) “{form.blame_as_written}”")
        put("PoliceReportFiled", "Yes" if form.police_station.strip() else "No", "form",
            f"10. Police station: {form.police_station or 'not given'}")
        if loss:
            put("Month", MONTHS[loss.month - 1], "calculated", f"From date of loss {loss:%d %b %Y}")
            put("DayOfWeek", DAYS[loss.weekday()], "calculated", f"From date of loss {loss:%d %b %Y}")
            put("Year", loss.year, "calculated", "From date of loss")
            put("WeekOfMonth", math.ceil(loss.day / 7), "calculated", "From date of loss")
            yom = _int(form.vehicle_year_of_manufacture)
            if yom and 1950 < yom <= loss.year:
                put("AgeOfVehicle", loss.year - yom, "calculated", f"{loss.year} − year of manufacture {yom}")
        put("WitnessPresent", "Yes" if form.independent_witnesses else "No", "form",
            "Independent witnesses listed" if form.independent_witnesses else "No independent witness (passengers don't count)")
        if form.accident_area_guess in ("Urban", "Rural"):
            put("AccidentArea", form.accident_area_guess, "suggested", f"From location “{form.accident_location}” — please confirm")

    put("MonthClaimed", MONTHS[reported.month - 1], "calculated", f"Date reported: {reported:%d %b %Y} (upload date — change if different)")
    put("DayOfWeekClaimed", DAYS[reported.weekday()], "calculated", f"Date reported: {reported:%d %b %Y}")
    put("WeekOfMonthClaimed", math.ceil(reported.day / 7), "calculated", f"Date reported: {reported:%d %b %Y}")

    if policy:
        if policy.cover_type in ("Third Party", "Third Party Fire and Theft"):
            put("BasePolicy", "Third Party", "policy", f"Policy schedule: {policy.cover_type}")
        elif policy.cover_type == "Comprehensive":
            put("BasePolicy", "Comprehensive", "policy", "Policy schedule")
        put("VehicleValueNGN", _int(policy.sum_insured_ngn), "policy", "Sum insured on the policy schedule")
        put("Sex", policy.insured_gender, "policy", "Stated on the policy schedule")
        dob = _date(policy.insured_date_of_birth)
        if dob:
            put("AgeOfPolicyHolder", _years_between(dob, loss or reported), "calculated", "From the insured's date of birth")
        start = _date(policy.period_start)
        if start:
            if loss:
                put("Days_Policy_Accident", _days_band((loss - start).days), "calculated",
                    f"{(loss - start).days} days from policy start ({start:%d %b %Y}) to loss")
            put("Days_Policy_Claim", _days_band((reported - start).days), "calculated",
                f"{(reported - start).days} days from policy start to report")
        who = policy.intermediary.strip()
        if who:
            if who.lower() in ("direct", "sold direct", "none"):
                put("AgentType", "Internal", "policy", "Policy schedule: sold direct")
            else:
                put("AgentType", "External", "policy", f"Policy schedule: sold through {who}")
        cars = _int(policy.vehicles_on_policy)
        if cars:
            band = ("1 vehicle" if cars == 1 else "2 vehicles" if cars == 2 else "3 to 4" if cars <= 4
                    else "5 to 8" if cars <= 8 else "more than 8")
            put("NumberOfCars", band, "policy", f"Policy schedule: {cars} vehicle{'s' if cars > 1 else ''} covered")
        if "Make" not in out and policy.vehicle_make:
            put("Make", MAKE_ALIASES.get(policy.vehicle_make.strip().lower(), policy.vehicle_make.strip().title()), "policy", "Policy schedule")
    return out


# ── 3. Red flags (rules, not the model) ─────────────────────────────────────
def _norm_id(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def _flag(level, title, detail, ref):
    return {"level": level, "title": title, "detail": detail, "ref": ref}


COMMERCIAL_WORDS = ("hire", "taxi", "uber", "bolt", "ride", "commercial", "passenger", "haulage",
                    "delivery", "logistics", "transport", "fare", "okada", "keke", "danfo", "bus service")


def check_red_flags(form: Optional[ClaimFormData], policy: Optional[PolicyScheduleData],
                    reported: date, photo_findings: Optional[list] = None,
                    photo_evidence: Optional[list] = None) -> list[dict]:
    flags: list[dict] = []
    loss = _date(form.date_of_loss) if form else None

    if form:
        # Driver
        age = _int(form.driver_age)
        first = _date(form.driver_first_licence_date)
        if loss and first and (loss - first).days < 365:
            flags.append(_flag("medium", "Newly licensed driver",
                               f"First licence obtained {first:%d %b %Y}, less than a year before the loss.", "1(d)"))
        if not form.driver_licence_no.strip():
            flags.append(_flag("medium", "No driving licence number given", "Ask for a copy of the driver's licence.", "1(c)"))
        if form.driver_refused_insurance == "yes":
            flags.append(_flag("medium", "Driver previously refused motor insurance", form.driver_conviction_details or "", "1(f)(i)"))
        if form.driver_convicted == "yes":
            flags.append(_flag("medium", "Driver has a motoring conviction", form.driver_conviction_details or "Details not given.", "1(f)(ii)"))
        if age is not None and age < 21:
            flags.append(_flag("info", "Young driver", f"Driver is {age}.", "1(a)"))

        # Use and load
        purpose = form.vehicle_purpose.lower()
        private_policy = policy and policy.use_class == "private"
        if any(w in purpose for w in COMMERCIAL_WORDS) and (private_policy or not policy):
            flags.append(_flag("high", "Possible undisclosed commercial use",
                               f"Vehicle was being used for “{form.vehicle_purpose}”"
                               + (" on a private policy." if private_policy else ". Check the policy's use class."), "2(c)"))
        pax = _int(form.passengers_carried)
        if pax is not None and pax >= 8 and (private_policy or not policy):
            flags.append(_flag("medium", "Many passengers carried", f"{pax} passengers — check for fare-paying use.", "2(d)"))

        # Circumstances
        hour = _int(form.time_of_loss.split(":")[0]) if form.time_of_loss else None
        if hour is not None and (hour >= 23 or hour < 5):
            flags.append(_flag("info", "Late-night accident", f"Time of loss {form.time_of_loss}.", "3(c)"))
            if form.lights_on == "no":
                flags.append(_flag("medium", "Lights off at night", "The form says the lights were not on.", "3(e)"))
        speed = _int(form.speed)
        if speed is not None and speed >= 100:
            flags.append(_flag("info", "High speed", f"Speed given as {form.speed}.", "3(d)"))
        if not form.narrative.strip():
            flags.append(_flag("medium", "No account of how the accident happened", "Section 4 is blank.", "4"))

        # Other party, injuries, police (NIIRA 2025 s.106)
        if form.other_vehicle_involved == "yes" and not form.other_vehicle_reg_no.strip():
            flags.append(_flag("medium", "Other vehicle not identified",
                               "Another vehicle was involved but no registration number is given.", "6(b)"))
        if form.injured_persons:
            flags.append(_flag("info", "Injuries reported",
                               f"{len(form.injured_persons)} injured — possible third-party bodily injury liability.", "7"))
            if not form.police_station.strip():
                flags.append(_flag("high", "Injuries but no police report",
                                   "A police report is required when there is death or serious bodily injury (NIIRA 2025 s.106).", "7, 10"))
        if form.claim_made_against_insured == "yes":
            flags.append(_flag("info", "Third party has made a claim", form.claim_made_by or "", "8"))
        if not form.police_station.strip() and form.police_witnessed != "yes":
            flags.append(_flag("info", "No police report",
                               "Acceptable for own damage if there is a driver statement plus an eyewitness statement.", "9, 10"))
        if not form.independent_witnesses:
            flags.append(_flag("info", "No independent witnesses",
                               "Only passengers or no one listed." if form.passenger_witnesses else "No witnesses listed.", "Witnesses"))

        # Evidence
        if form.estimate_attached != "yes":
            flags.append(_flag("info", "No repair estimate attached", "Request an itemised repair estimate.", "5(b)"))
        if loss:
            delay = (reported - loss).days
            if delay < 0:
                flags.append(_flag("high", "Date of loss is after the report date", f"Date of loss {loss:%d %b %Y}.", "3(b)"))
            elif delay > 30:
                flags.append(_flag("medium", "Late notification", f"Reported {delay} days after the loss.", "3(b)"))
        else:
            flags.append(_flag("medium", "Date of loss missing or unreadable", "", "3(b)"))

    # Policy timing and mismatches
    if policy:
        start, end = _date(policy.period_start), _date(policy.period_end)
        if loss and start:
            gap = (loss - start).days
            if 0 <= gap <= 30:
                flags.append(_flag("high", "Loss soon after policy start",
                                   f"Loss {gap} days after the policy began ({start:%d %b %Y}).", "Policy schedule"))
            if gap < 0:
                flags.append(_flag("high", "Loss before policy start",
                                   f"Policy started {start:%d %b %Y}, loss on {loss:%d %b %Y}.", "Policy schedule"))
        if loss and end and loss > end:
            flags.append(_flag("high", "Loss after policy expiry", f"Policy ended {end:%d %b %Y}.", "Policy schedule"))
        if form:
            for label, a, b in (("Registration number", form.vehicle_reg_no, policy.vehicle_reg_no),
                                ("Chassis number", form.chassis_no, policy.chassis_no),
                                ("Engine number", form.engine_no, policy.engine_no)):
                if a.strip() and b.strip() and _norm_id(a) != _norm_id(b):
                    flags.append(_flag("high", f"{label} doesn't match the policy",
                                       f"Claim form: {a} · Policy: {b}", "2(b) vs policy"))
            if form.vehicle_make.strip() and policy.vehicle_make.strip() and \
                    form.vehicle_make.strip().lower()[:4] != policy.vehicle_make.strip().lower()[:4]:
                flags.append(_flag("high", "Vehicle make doesn't match the policy",
                                   f"Claim form: {form.vehicle_make} · Policy: {policy.vehicle_make}", "2(a) vs policy"))
            if policy.cover_type in ("Third Party",) and not form.other_vehicle_involved == "yes" and not form.injured_persons:
                flags.append(_flag("medium", "Own-damage claim on a third-party policy",
                                   "Third-party cover doesn't pay for damage to the insured's own vehicle.", "Policy schedule"))

    # Photo metadata: one line per distinct finding, not one per photo
    by_msg: dict = {}
    for p in photo_findings or []:
        if p.get("integrity") == "verified":
            continue
        by_msg.setdefault((p.get("integrity"), p.get("message", "")), []).append(p.get("file_name", "photo"))
    for (integrity, msg), names in by_msg.items():
        n = len(names)
        if integrity == "suspicious":
            title = f"{n} photo{'s' if n > 1 else ''} show{'' if n > 1 else 's'} signs of editing or missing data"
        else:
            title = f"{n} photo{'s have' if n > 1 else ' has'} no metadata"
        flags.append(_flag("medium" if integrity == "suspicious" else "info", title,
                           f"{msg} ({', '.join(names)})", "Photo metadata"))

    # Do the photos show the claimed vehicle and damage?
    claimed_regs = {_norm_id(x) for x in ((form.vehicle_reg_no if form else ""), (policy.vehicle_reg_no if policy else "")) if x.strip()}
    for ob in photo_evidence or []:
        name = ob.get("file_name", "photo")
        plate = _norm_id(ob.get("plate_seen", ""))
        if ob.get("matches_claimed_vehicle") == "no":
            flags.append(_flag("high", "Photo doesn't show the claimed vehicle",
                               f"{name}: {ob.get('vehicle_reason') or ob.get('vehicles_seen', '')}", "Photos vs claim"))
        elif plate and claimed_regs and plate not in claimed_regs:
            flags.append(_flag("high", "Plate in photo doesn't match the claim",
                               f"{name}: plate reads {ob.get('plate_seen')}; claim/policy reg is "
                               f"{(form.vehicle_reg_no if form else '') or (policy.vehicle_reg_no if policy else '')}.", "Photos vs claim"))
        if ob.get("damage_matches_claim") == "no":
            flags.append(_flag("medium", "Damage in photo doesn't fit the claim",
                               f"{name}: {ob.get('damage_reason', '')}", "Photos vs 5(b)"))

    # One line per photo finding, however many photos show it
    merged, seen = [], {}
    for f in flags:
        if f["ref"].startswith("Photos vs"):
            if f["title"] in seen:
                prev = seen[f["title"]]
                prev["_n"] += 1
                continue
            f = {**f, "_n": 1}
            seen[f["title"]] = f
        merged.append(f)
    for f in merged:
        n = f.pop("_n", 1)
        if n > 1:
            f["title"] = f"{f['title']} ({n} photos)"
    order = {"high": 0, "medium": 1, "info": 2}
    return sorted(merged, key=lambda f: order[f["level"]])


def missing_documents(form: Optional[ClaimFormData], have_policy: bool, have_photos: bool = False) -> list[str]:
    """Standard own-damage checklist (naicom_claims_sla.md) minus what's evidently there."""
    need = []
    if not have_policy:
        need.append("Policy schedule / certificate of insurance (NIID-verifiable)")
    need += ["Copy of driver's licence", "Vehicle licence"]
    if not form or form.estimate_attached != "yes":
        need.append("Itemised repair estimate")
    if not have_photos:
        need.append("Photos of the damage")
    if form and form.injured_persons and not form.police_station.strip():
        need.append("Police report (required: injuries reported)")
    return need


def today_lagos() -> date:
    return datetime.now(LAGOS).date()
