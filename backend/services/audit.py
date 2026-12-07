"""Append-only audit trail.

Every important action is written here as one row: who, when, what, and which
claim or conversation it belongs to. Rows are never updated or deleted, not
even when the session they refer to is deleted.

`record()` never raises: a failure to log must not break the action itself.
"""
import json
from datetime import datetime, timezone

from backend.db.database import conn as _sdb

# Categories shown as filters in the Audit trail page
CATEGORIES = ("auth", "agent", "document", "assessment", "decision", "session")


def record(username: str, category: str, action: str, summary: str,
           thread_id: str | None = None, details: dict | None = None) -> None:
    try:
        _sdb.execute(
            "INSERT INTO audit_events (created_at, username, category, action, thread_id, summary, details) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                username or "unknown",
                category,
                action,
                thread_id,
                summary[:500],
                json.dumps(details, default=str)[:8000] if details else None,
            ),
        )
        _sdb.commit()
    except Exception as e:  # never let logging break the request
        print(f"⚠️  Audit log write failed ({action}): {e}")
        try:
            _sdb.rollback()
        except Exception:
            pass
