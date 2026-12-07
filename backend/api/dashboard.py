from fastapi import APIRouter, Depends
from datetime import date, timedelta, datetime, timezone
import re
import httpx
import os

from backend.db.database import conn as _sdb
from backend.core.security import get_current_user

router = APIRouter()

# ── FX rate cache ──
_fx_cache = {"rate": None, "fetched_at": None}
FX_CACHE_TTL = timedelta(hours=6)

async def _fetch_live_ngn_rate() -> float | None:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get("https://api.exchangerate-api.com/v4/latest/USD")
            r.raise_for_status()
            return float(r.json()["rates"]["NGN"])
    except Exception as e:
        print(f"⚠️ FX live fetch failed: {e}")
        return None

@router.get('/config/fx-rate')
async def get_fx_rate(current_user: str = Depends(get_current_user)):
    now = datetime.now(timezone.utc)
    if (_fx_cache["rate"] and _fx_cache["fetched_at"] and (now - _fx_cache["fetched_at"]) < FX_CACHE_TTL):
        return {"ngn_per_usd": _fx_cache["rate"], "source": "cache"}

    live = await _fetch_live_ngn_rate()
    if live:
        _fx_cache["rate"] = live
        _fx_cache["fetched_at"] = now
        return {"ngn_per_usd": live, "source": "live"}

    return {"ngn_per_usd": float(os.getenv("NGN_USD_RATE", "1600")), "source": "fallback"}

@router.get('/dashboard/stats')
async def dashboard_stats(current_user: str = Depends(get_current_user)):
    total_sessions = _sdb.execute("SELECT COUNT(*) FROM sessions WHERE username = ?", (current_user,)).fetchone()[0]

    fraud_msgs = _sdb.execute("""
        SELECT m.content FROM messages m
        INNER JOIN sessions s ON m.thread_id = s.thread_id
        WHERE s.username = ? AND m.role = 'ai'
          AND m.content LIKE '%Fraud Probability%' AND m.content LIKE '%Risk Level%'
    """, (current_user,)).fetchall()

    risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW-MEDIUM": 0, "LOW": 0}
    for (content,) in fraud_msgs:
        m = re.search(r'Risk Level[^:]*:\s*([\w\s-]+)', content, re.IGNORECASE)
        if m:
            r = m.group(1).strip().split('\n')[0].replace('*', '').replace('_', '').strip().upper()
            if 'HIGH' in r and 'LOW' not in r: risk_counts['HIGH'] += 1
            elif 'LOW' in r and 'MEDIUM' in r: risk_counts['LOW-MEDIUM'] += 1
            elif 'MEDIUM' in r: risk_counts['MEDIUM'] += 1
            else: risk_counts['LOW'] += 1

    recent = _sdb.execute(
        "SELECT thread_id, title, updated_at FROM sessions WHERE username = ? AND (session_type = 'chat' OR session_type IS NULL) ORDER BY updated_at DESC LIMIT 8",
        (current_user,)
    ).fetchall()

    return {
        "total_sessions": total_sessions,
        "total_fraud_runs": len(fraud_msgs),
        "flagged": risk_counts['HIGH'] + risk_counts['MEDIUM'],
        "clear": risk_counts['LOW-MEDIUM'] + risk_counts['LOW'],
        "risk_breakdown": risk_counts,
        "recent_sessions": [{"thread_id": r[0], "title": r[1], "updated_at": r[2]} for r in recent]
    }

@router.get('/analytics/data')
async def analytics_data(current_user: str = Depends(get_current_user)):
    since = (date.today() - timedelta(days=13)).isoformat()

    rows = _sdb.execute("""
        SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS cnt
        FROM sessions WHERE username = ? AND substr(created_at, 1, 10) >= ?
        GROUP BY day ORDER BY day
    """, (current_user, since)).fetchall()
    sessions_map = {r[0]: r[1] for r in rows}

    rows2 = _sdb.execute("""
        SELECT substr(m.timestamp, 1, 10) AS day, COUNT(*) AS cnt
        FROM messages m
        INNER JOIN sessions s ON m.thread_id = s.thread_id
        WHERE s.username = ? AND m.role = 'ai' AND m.content LIKE '%Fraud Probability%' AND substr(m.timestamp, 1, 10) >= ?
        GROUP BY day ORDER BY day
    """, (current_user, since)).fetchall()
    fraud_map = {r[0]: r[1] for r in rows2}

    today = date.today()
    labels, sessions_data, fraud_data = [], [], []
    for i in range(13, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        labels.append(d[5:])
        sessions_data.append(sessions_map.get(d, 0))
        fraud_data.append(fraud_map.get(d, 0))

    fraud_msgs = _sdb.execute("""
        SELECT m.content FROM messages m
        INNER JOIN sessions s ON m.thread_id = s.thread_id
        WHERE s.username = ? AND m.role = 'ai' AND m.content LIKE '%Fraud Probability%' AND m.content LIKE '%Risk Level%'
    """, (current_user,)).fetchall()

    risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW-MEDIUM": 0, "LOW": 0}
    for (content,) in fraud_msgs:
        m = re.search(r'Risk Level[^:]*:\s*([\w\s-]+)', content, re.IGNORECASE)
        if m:
            r = m.group(1).strip().split('\n')[0].replace('*', '').replace('_', '').strip().upper()
            if 'HIGH' in r and 'LOW' not in r: risk_counts['HIGH'] += 1
            elif 'LOW' in r and 'MEDIUM' in r: risk_counts['LOW-MEDIUM'] += 1
            elif 'MEDIUM' in r: risk_counts['MEDIUM'] += 1
            else: risk_counts['LOW'] += 1

    return {
        "labels": labels, "sessions_by_day": sessions_data, "fraud_by_day": fraud_data, "risk_distribution": risk_counts
    }

# ── Real assessment summary for the Dashboard ────────────────────────────────
# Read from fraud_assessments (one row per assessment). Cover type and police
# report come from the saved form data, because the base_policy column is not
# filled by /fraud/assess.
_FLAGGED = {"HIGH", "MEDIUM"}


def _form_value(form_data: dict, key: str):
    if not isinstance(form_data, dict):
        return None
    for src in (form_data.get("processed"), form_data, (form_data.get("raw") or {}).get("form")):
        if isinstance(src, dict) and src.get(key) not in (None, ""):
            return src.get(key)
    return None


@router.get('/dashboard/assessments')
async def dashboard_assessments(current_user: str = Depends(get_current_user)):
    import json
    rows = _sdb.execute(
        "SELECT risk_level, probability, form_data FROM fraud_assessments WHERE username = ?",
        (current_user,),
    ).fetchall()

    by_risk = {"HIGH": 0, "MEDIUM": 0, "LOW-MEDIUM": 0, "LOW": 0}
    by_policy: dict = {}
    by_police: dict = {}
    probs = []
    for risk, prob, fd_raw in rows:
        risk = (risk or "LOW").upper()
        by_risk[risk] = by_risk.get(risk, 0) + 1
        flagged = risk in _FLAGGED
        if prob is not None:
            probs.append(float(prob))
        try:
            fd = json.loads(fd_raw) if fd_raw else {}
        except (TypeError, ValueError):
            fd = {}
        for bucket, key in ((by_policy, "BasePolicy"), (by_police, "PoliceReportFiled")):
            val = _form_value(fd, key) or "Not recorded"
            b = bucket.setdefault(str(val), {"total": 0, "flagged": 0})
            b["total"] += 1
            b["flagged"] += int(flagged)

    total = len(rows)
    flagged = by_risk["HIGH"] + by_risk["MEDIUM"]
    return {
        "total": total,
        "flagged": flagged,
        "cleared": total - flagged,
        "flag_rate_pct": round(flagged / total * 100) if total else 0,
        "avg_probability_pct": round(sum(probs) / len(probs) * 100, 1) if probs else None,
        "by_risk": by_risk,
        "by_policy": by_policy,
        "by_police_report": by_police,
    }
