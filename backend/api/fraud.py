from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
import json
import time
import random
from datetime import datetime, timezone
import pandas as pd
from catboost import Pool

from backend.db.database import conn as _sdb
from backend.core.security import get_current_user
from backend.services.fraud_model import get_fraud_model, model_version, DEFAULTS, CAT_FEATURES, explain_prediction
from backend.services.tools import analyze_photo_exif
from backend.services.audit import record as audit
from backend.services.verdict import assessment_title, compute_verdict

fraud_model = get_fraud_model()

router = APIRouter()

FRAUD_THRESHOLD = 0.20

TRAINING_ORDER = [
    'Month', 'WeekOfMonth', 'DayOfWeek', 'Make', 'AccidentArea',
    'DayOfWeekClaimed', 'MonthClaimed', 'WeekOfMonthClaimed',
    'Sex', 'MaritalStatus', 'Age', 'Fault', 'VehicleCategory',
    'VehiclePrice', 'Deductible', 'DriverRating',
    'Days_Policy_Accident', 'Days_Policy_Claim',
    'PastNumberOfClaims', 'AgeOfVehicle', 'AgeOfPolicyHolder',
    'PoliceReportFiled', 'WitnessPresent', 'AgentType',
    'NumberOfSuppliments', 'AddressChange_Claim',
    'NumberOfCars', 'Year', 'BasePolicy'
]

class FraudAssessRequest(BaseModel):
    Fault: str
    # True only when fault is confirmed by a police report or loss adjuster.
    # The claimant's own statement doesn't count.
    fault_confirmed: bool = False
    BasePolicy: str
    VehicleCategory: str
    Month: str
    Age: int
    DayOfWeek: str
    Year: int
    DayOfWeekClaimed: str
    Make: str
    AgeOfPolicyHolder: str
    NumberOfSuppliments: str
    MonthClaimed: str
    AgeOfVehicle: str
    PastNumberOfClaims: str
    VehiclePrice: str
    Sex: str
    PoliceReportFiled: str

    WeekOfMonth: Optional[int] = None
    WeekOfMonthClaimed: Optional[int] = None
    MaritalStatus: Optional[str] = None
    AccidentArea: Optional[str] = None
    Deductible: Optional[int] = None
    DriverRating: Optional[int] = None
    Days_Policy_Accident: Optional[str] = None
    Days_Policy_Claim: Optional[str] = None
    WitnessPresent: Optional[str] = None
    AgentType: Optional[str] = None
    AddressChange_Claim: Optional[str] = None
    NumberOfCars: Optional[str] = None
    vehicle_ngn: Optional[float] = None
    thread_id: Optional[str] = None

class PhotoMetadataRequest(BaseModel):
    image_data: str
    file_name: str = ""
    thread_id: Optional[str] = None

@router.post("/fraud/check-photo-metadata")
async def check_photo_metadata(
    body: PhotoMetadataRequest,
    current_user: str = Depends(get_current_user)
):
    result = analyze_photo_exif(body.image_data, body.file_name)
    name = body.file_name or "photo"
    verdict = {"verified": "metadata intact", "partial": "some metadata missing",
               "suspicious": "warning signs", "error": "could not be read"}.get(result.get("integrity"), result.get("integrity"))
    audit(current_user, "document", "photo_checked", f"Checked photo {name}: {verdict}", body.thread_id,
          {"file_name": name, "integrity": result.get("integrity"), "findings": result.get("message")})
    if body.thread_id:
        from backend.api.intake import add_photo_finding
        add_photo_finding(body.thread_id, current_user, name, result)
    return result

@router.post("/fraud/sessions")
async def create_fraud_session_endpoint(current_user: str = Depends(get_current_user)):
    tid = f"fraud_{int(time.time())}_{random.randint(1000,9999)}"
    now = datetime.now(timezone.utc).isoformat()
    _sdb.execute(
        "INSERT INTO sessions (thread_id, username, title, session_type, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (tid, current_user, 'New Assessment', 'fraud', now, now)
    )
    _sdb.commit()
    audit(current_user, "assessment", "started", "Started a new assessment", tid)
    return {"thread_id": tid}

@router.post("/fraud/assess")
async def assess_claim(claim: FraudAssessRequest, current_user: str = Depends(get_current_user)):
    claim_dict = claim.model_dump(exclude={'vehicle_ngn', 'thread_id', 'fault_confirmed'})
    from backend.api.intake import case_flags, policy_known

    # Without the policy schedule there is no policy start date or confirmed cover, and
    # those drive the score. Don't show a number; the document checks still apply.
    thread_id = claim.thread_id or f"fraud_{int(time.time())}_{random.randint(1000,9999)}"
    if not policy_known(thread_id, current_user, claim_dict):
        flags = case_flags(thread_id, current_user)
        result_dict = {"thread_id": thread_id, "scored": False}
        verdict = compute_verdict(result_dict, flags)
        result_dict["verdict"] = verdict
        now = datetime.now(timezone.utc).isoformat()
        title = assessment_title(claim_dict.get("Make"), verdict)
        if _sdb.execute("SELECT 1 FROM sessions WHERE thread_id = ?", (thread_id,)).fetchone():
            _sdb.execute("UPDATE sessions SET title=?, updated_at=? WHERE thread_id=?", (title, now, thread_id))
        else:
            _sdb.execute("INSERT INTO sessions (thread_id, username, title, session_type, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                         (thread_id, current_user, title, 'fraud', now, now))
        _sdb.commit()
        # A score from an earlier run can't be reproduced without the policy: clear it
        # so the claim doesn't keep showing a number nobody can stand behind.
        old_row = _sdb.execute("SELECT probability FROM fraud_assessments WHERE thread_id = ? AND username = ?",
                               (thread_id, current_user)).fetchone()
        if old_row:
            _sdb.execute("DELETE FROM fraud_assessments WHERE thread_id = ? AND username = ?", (thread_id, current_user))
            _sdb.commit()
        audit(current_user, "assessment", "not_scored",
              "Not scored: the policy schedule is missing"
              + (f" (previous score of {round((old_row[0] or 0) * 100, 1)}% cleared)" if old_row else ""),
              thread_id, {"verdict": verdict["label"], "status_line": verdict["status_line"]})
        return result_dict

    auto_filled = []
    for field, default in DEFAULTS.items():
        if claim_dict.get(field) is None:
            claim_dict[field] = default
            auto_filled.append({"field": field, "value": default})

    def score(d):
        df = pd.DataFrame([d])[TRAINING_ORDER]
        pool = Pool(df, cat_features=CAT_FEATURES)
        return float(fraud_model.predict_proba(pool)[:, 1][0]), df, pool

    # Fault usually comes from the claimant's own account ("the other driver"), and
    # it is the model's strongest factor. Unless a police report or adjuster has
    # confirmed it, treat it as unknown: score both ways and keep the less favourable.
    fault_note = None
    fault_used = claim_dict["Fault"]
    if claim.fault_confirmed:
        probability, df, pool = score(claim_dict)
    else:
        runs = []
        for fault in ("Policy Holder", "Third Party"):
            p, d, pl = score({**claim_dict, "Fault": fault})
            runs.append((p, d, pl, fault))
        probability, df, pool, used = max(runs, key=lambda r: r[0])
        fault_used = used
        if used != claim_dict["Fault"]:
            fault_note = (f"Fault isn't confirmed by a police report or adjuster, so it was scored as unknown "
                          f"(using \"{used}\", the less favourable value), not the claimant's \"{claim_dict['Fault']}\".")
        else:
            fault_note = "Fault isn't confirmed by a police report or adjuster; the stated value was also the less favourable one."
        claim_dict["Fault"] = used
    factors = explain_prediction(df, pool, top_n=5)
    is_fraud = probability >= FRAUD_THRESHOLD

    if probability >= 0.70:
        risk_level = "HIGH"
        recommendation = "Immediate investigation required before processing."
    elif probability >= FRAUD_THRESHOLD:
        risk_level = "MEDIUM"
        recommendation = "Flag for review by claims investigator."
    elif probability >= 0.30:
        risk_level = "LOW-MEDIUM"
        recommendation = "Process normally but monitor closely."
    else:
        risk_level = "LOW"
        recommendation = "Process normally."

    result_dict = {
        "scored": True,
        "thread_id": thread_id,
        "probability_pct": round(probability * 100, 1),
        "is_fraud": is_fraud,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "auto_filled": auto_filled,
        "factors": factors,
        "fault_confirmed": claim.fault_confirmed,
        "fault_used": fault_used,
        "fault_note": fault_note,
        "inputs_used": claim_dict,
        "model_version": model_version(),
    }

    now = datetime.now(timezone.utc).isoformat()
    vehicle_make = claim_dict.get("Make", "Vehicle")
    # One verdict from the score AND the document checks: never "low risk" while a
    # high-risk check has failed.
    verdict = compute_verdict(result_dict, case_flags(thread_id, current_user))
    result_dict["verdict"] = verdict
    title = assessment_title(vehicle_make, verdict)

    try:
        existing_session = _sdb.execute("SELECT 1 FROM sessions WHERE thread_id = ?", (thread_id,)).fetchone()
        if existing_session:
            _sdb.execute("UPDATE sessions SET title=?, updated_at=? WHERE thread_id=?", (title, now, thread_id))
        else:
            _sdb.execute(
                "INSERT INTO sessions (thread_id, username, title, session_type, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (thread_id, current_user, title, 'fraud', now, now)
            )

        _sdb.execute("DELETE FROM fraud_assessments WHERE thread_id = ?", (thread_id,))
        _sdb.execute(
            """INSERT INTO fraud_assessments
               (thread_id, username, created_at, form_data, result, risk_level, probability, vehicle_ngn)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (thread_id, current_user, now, json.dumps(claim_dict), json.dumps(result_dict), risk_level, probability, claim.vehicle_ngn or 0.0)
        )
        _sdb.commit()
    except Exception as e:
        print(f"Error saving assessment: {e}")
        _sdb.rollback()

    make, policy = claim_dict.get("Make"), claim_dict.get("BasePolicy")
    audit(
        current_user, "assessment", "scored",
        f"Fraud model scored {make or 'claim'}: {risk_level} risk ({result_dict['probability_pct']}%)",
        thread_id,
        {"risk_level": risk_level, "probability_pct": result_dict["probability_pct"],
         "recommendation": recommendation, "make": make, "cover": policy,
         "status_line": verdict["status_line"], "verdict": verdict["label"],
         "fault_confirmed": claim.fault_confirmed, "fault_used": fault_used,
         # full breakdown, kept for review even though the screen shows one line
         "factors": factors, "inputs_used": claim_dict, "model_version": model_version(),
         "assumed": [a["field"] for a in auto_filled]},
    )
    return result_dict

@router.get("/fraud/sessions/{thread_id}")
async def get_fraud_session(thread_id: str, current_user: str = Depends(get_current_user)):
    row = _sdb.execute("""
        SELECT form_data, result, vehicle_ngn, created_at
        FROM fraud_assessments
        WHERE thread_id = ? AND username = ?
    """, (thread_id, current_user)).fetchone()

    if not row:
        return {"form_data": None, "result": None}

    return {
        "form_data":   json.loads(row[0]) if row[0] else None,
        "result":      json.loads(row[1]) if row[1] else None,
        "vehicle_ngn": row[2],
        "created_at":  row[3],
    }

@router.post("/fraud/sessions/{thread_id}/result")
async def save_fraud_result(thread_id: str, payload: dict, current_user: str = Depends(get_current_user)):
    now = datetime.now(timezone.utc).isoformat()
    form_data = payload.get("form_data")
    result    = payload.get("result")
    vehicle_ngn = payload.get("vehicle_ngn", 0.0)

    existing = _sdb.execute(
        "SELECT form_data FROM fraud_assessments WHERE thread_id = ? AND username = ?",
        (thread_id, current_user)
    ).fetchone()

    if existing:
        _sdb.execute(
            "UPDATE fraud_assessments SET form_data=?, result=?, vehicle_ngn=? WHERE thread_id=? AND username=?",
            (json.dumps(form_data), json.dumps(result), vehicle_ngn, thread_id, current_user)
        )
    else:
        risk_level  = result.get("risk_level", "LOW") if result else "LOW"
        probability = result.get("probability_pct", 0) / 100 if result else 0.0
        _sdb.execute(
            """INSERT INTO fraud_assessments
               (thread_id, username, created_at, form_data, result, risk_level, probability, vehicle_ngn)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (thread_id, current_user, now, json.dumps(form_data), json.dumps(result), risk_level, probability, vehicle_ngn)
        )

    _sdb.execute("UPDATE sessions SET updated_at=? WHERE thread_id=? AND username=?", (now, thread_id, current_user))
    _sdb.commit()
    return {"ok": True}