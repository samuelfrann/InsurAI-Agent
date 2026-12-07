"""Audit trail API: read the log, and record the operator's decision on a claim.

There is deliberately no endpoint to edit or delete audit events.
"""
import json
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.core.security import get_current_user
from backend.db.database import conn as _sdb
from backend.services.audit import CATEGORIES, record

router = APIRouter()

ADMIN_USER = "admin"


def _row(r):
    return {
        "id": r[0], "created_at": r[1], "username": r[2], "category": r[3],
        "action": r[4], "thread_id": r[5], "summary": r[6],
        "details": json.loads(r[7]) if r[7] else None,
    }


@router.get("/audit")
def list_audit(
    current_user: str = Depends(get_current_user),
    thread_id: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = Query(200, ge=1, le=1000),
    before_id: Optional[int] = None,
):
    """Newest first. Staff see their own events; the admin account sees everyone's."""
    sql = "SELECT id, created_at, username, category, action, thread_id, summary, details FROM audit_events WHERE 1=1"
    params: list = []
    if current_user != ADMIN_USER:
        sql += " AND username = ?"
        params.append(current_user)
    if thread_id:
        sql += " AND thread_id = ?"
        params.append(thread_id)
    if category:
        if category not in CATEGORIES:
            raise HTTPException(400, f"Unknown category. Use one of: {', '.join(CATEGORIES)}")
        sql += " AND category = ?"
        params.append(category)
    if before_id:
        sql += " AND id < ?"
        params.append(before_id)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    return [_row(r) for r in _sdb.execute(sql, tuple(params)).fetchall()]


# ── Operator decision on a fraud assessment ─────────────────────────────────
DECISION_TEXT = {
    "refer": "Referred to investigation",
    "request_documents": "Requested more documents",
    "proceed": "Approved to proceed",
}
_FLAGGED = {"HIGH", "MEDIUM"}


class DecisionRequest(BaseModel):
    decision: Literal["refer", "request_documents", "proceed"]
    note: str = Field("", max_length=1000)


def _latest_decision(thread_id: str, username: str):
    sql = ("SELECT id, created_at, username, category, action, thread_id, summary, details FROM audit_events "
           "WHERE thread_id = ? AND category = 'decision'")
    params: list = [thread_id]
    if username != ADMIN_USER:
        sql += " AND username = ?"
        params.append(username)
    r = _sdb.execute(sql + " ORDER BY id DESC LIMIT 1", tuple(params)).fetchone()
    return _row(r) if r else None


@router.get("/fraud/sessions/{thread_id}/decision")
def get_decision(thread_id: str, current_user: str = Depends(get_current_user)):
    return {"decision": _latest_decision(thread_id, current_user)}


@router.post("/fraud/sessions/{thread_id}/decision")
def record_decision(thread_id: str, body: DecisionRequest, current_user: str = Depends(get_current_user)):
    row = _sdb.execute(
        "SELECT risk_level, probability FROM fraud_assessments WHERE thread_id = ? AND username = ?",
        (thread_id, current_user),
    ).fetchone()
    if row:
        risk, prob = (row[0] or "").upper(), row[1]
    else:
        from backend.api.intake import verdict_for
        v = verdict_for(thread_id, current_user)
        if not v:
            raise HTTPException(404, "Upload the claim documents or run the assessment before recording a decision.")
        # Not scored (no policy schedule): High checks still count as a flag to override
        risk, prob = ("HIGH" if v["outcome"] == "refer" else ""), 0
    note = body.note.strip()

    # Proceeding on a flagged claim overrides the model: a reason is required.
    if body.decision == "proceed" and risk in _FLAGGED and not note:
        raise HTTPException(422, "Give a reason for proceeding with a claim the model flagged.")

    override = body.decision == "proceed" and risk in _FLAGGED
    summary = DECISION_TEXT[body.decision] + (" (overrode the model's flag)" if override else "")
    record(
        current_user, "decision", body.decision, summary, thread_id,
        {"note": note or None, "risk_level": risk, "probability_pct": round((prob or 0) * 100, 1), "override": override},
    )
    return {"decision": _latest_decision(thread_id, current_user)}
