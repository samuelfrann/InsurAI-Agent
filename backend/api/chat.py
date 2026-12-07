import json
import base64
import uuid as _uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from backend.core.security import get_current_user
from backend.services.audit import record as audit
from backend.services.errors import friendly_error
from backend.db.database import conn as _sdb
from backend.services.agent import llm          # ← fixed
from backend.services.tools import file_store   # ← fixed

router = APIRouter()

# ── Schemas ───────────────────────────────────────────────────────────────────
def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") if isinstance(b, dict) else str(b)
            for b in content
            if not isinstance(b, dict) or b.get("type") == "text"
        )
    return str(content)


class RenameRequest(BaseModel):
    title: str

class ChatFile(BaseModel):
    file_data: str
    file_type: str = ""
    file_name: str = ""


MAX_CHAT_FILES = 8


class ChatRequest(BaseModel):
    query:      str
    thread_id:  str        = "insurai_staff_default"
    # Several attachments per message (photos, PDFs, text)…
    files:      list[ChatFile] = Field(default_factory=list, max_length=MAX_CHAT_FILES)
    # …and the original single-file fields, still accepted
    file_data:  str | None = None
    file_type:  str | None = None
    file_name:  str | None = None


def _attachments(request: "ChatRequest") -> list[ChatFile]:
    out = list(request.files)
    if request.file_data and request.file_type:
        out.insert(0, ChatFile(file_data=request.file_data, file_type=request.file_type,
                               file_name=request.file_name or ""))
    return out

# ── File handling helper (was copy-pasted twice) ──────────────────────────────
def _build_message_content(request: ChatRequest, default_prompt: str = "Please analyse this.") -> str | list:
    files = _attachments(request)
    if not files:
        return request.query

    images, notes = [], []
    for f in files:
        fname = (f.file_name or "").lower()
        ftype = f.file_type or ""
        is_image = ftype.startswith("image/") or fname.endswith((".jpg", ".jpeg", ".png", ".gif", ".webp"))
        is_pdf = ftype == "application/pdf" or fname.endswith(".pdf")
        if is_image:
            if "/" in ftype and not ftype.endswith("octet-stream"):
                media_type = ftype
            elif fname.endswith((".jpg", ".jpeg")):
                media_type = "image/jpeg"
            elif fname.endswith(".png"):
                media_type = "image/png"
            else:
                media_type = "image/webp"
            images.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": f.file_data}})
        elif is_pdf:
            file_key = str(_uuid.uuid4())
            file_store[file_key] = {"bytes": base64.b64decode(f.file_data), "filename": f.file_name or "document.pdf"}
            notes.append(f"[PDF uploaded: '{f.file_name}'. Call pdf_reader_tool with file_key='{file_key}' to read it.]")
        else:  # plain text / CSV / other
            raw = base64.b64decode(f.file_data).decode("utf-8", errors="ignore")[:4000]
            notes.append(f"File '{f.file_name}':\n\n{raw}")

    names = ", ".join(f.file_name or "file" for f in files)
    text = request.query or (default_prompt if images else "Please read and summarise these documents.")
    if len(files) > 1:
        text += f"\n\n({len(files)} attachments: {names}. Consider them together.)"
    if notes:
        text += "\n\n" + "\n\n".join(notes)
    return images + [{"type": "text", "text": text}] if images else text


# ── Session Management ────────────────────────────────────────────────────────
@router.get("/sessions")
async def list_sessions(current_user: str = Depends(get_current_user)):
    rows = _sdb.execute(
        "SELECT thread_id, title, updated_at, COALESCE(session_type, 'chat'), created_at "
        "FROM sessions WHERE username = ? ORDER BY updated_at DESC",
        (current_user,),
    ).fetchall()
    return [{"thread_id": r[0], "title": r[1], "updated_at": r[2], "session_type": r[3], "created_at": r[4]} for r in rows]

@router.patch("/sessions/{thread_id}")
async def rename_session(thread_id: str, body: RenameRequest, current_user: str = Depends(get_current_user)):
    old = _sdb.execute("SELECT title FROM sessions WHERE thread_id = ? AND username = ?", (thread_id, current_user)).fetchone()
    new_title = body.title.strip()[:60]
    _sdb.execute(
        "UPDATE sessions SET title = ? WHERE thread_id = ? AND username = ?",
        (new_title, thread_id, current_user),
    )
    _sdb.commit()
    if old and old[0] != new_title:
        audit(current_user, "session", "renamed", f"Renamed “{old[0]}” to “{new_title}”", thread_id)
    return {"ok": True}

@router.delete("/sessions/{thread_id}")
async def delete_session(thread_id: str, current_user: str = Depends(get_current_user)):
    gone = _sdb.execute(
        "SELECT title, COALESCE(session_type, 'chat') FROM sessions WHERE thread_id = ? AND username = ?",
        (thread_id, current_user),
    ).fetchone()
    if gone:
        kind = "assessment" if gone[1] == "fraud" else "conversation"
        # Logged before deleting; audit events themselves are never deleted.
        audit(current_user, "session", "deleted", f"Deleted {kind} “{gone[0] or 'Untitled'}”", thread_id)
    _sdb.execute("DELETE FROM sessions WHERE thread_id = ? AND username = ?", (thread_id, current_user))
    _sdb.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
    _sdb.execute("DELETE FROM fraud_assessments WHERE thread_id = ? AND username = ?", (thread_id, current_user))
    _sdb.commit()
    return {"ok": True}

@router.get("/sessions/{thread_id}/history")
async def get_session_history(thread_id: str, current_user: str = Depends(get_current_user)):
    rows = _sdb.execute(
        "SELECT role, content, timestamp FROM messages WHERE thread_id = ? ORDER BY id ASC",
        (thread_id,),
    ).fetchall()
    return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows]


# ── Shared streaming logic ────────────────────────────────────────────────────
# Friendly progress text shown to staff. Only these tools produce a status;
# anything else (e.g. the DuckDuckGo call nested inside "search") stays hidden.
_STATUS_LABELS = {
    "search":                  "Checking recent updates",
    "wikipedia":               "Looking up background",
    "insurance_policy_lookup": "Looking up NAICOM and CIIN guidance",
    "fraud_detection_tool":    "Scoring fraud risk",
    "pdf_reader_tool":         "Reading your document",
}

async def _stream(bot, request: ChatRequest, current_user: str, session_type: str = "chat", default_prompt: str = "Please analyse this."):
    now = datetime.now(timezone.utc).isoformat()
    _sdb.execute(
        "INSERT INTO messages (thread_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (request.thread_id, "user", request.query, now),
    )
    _sdb.commit()
    attached = _attachments(request)
    for f in attached:
        audit(current_user, "document", "uploaded", f"Uploaded {f.file_name or 'a file'}", request.thread_id,
              {"file_name": f.file_name, "file_type": f.file_type, "where": session_type})
    attached_names = ", ".join(f.file_name or "file" for f in attached)

    async def generate():
        full_response = ""
        checks: list[str] = []
        failed = False
        error_msg = ""
        try:
            msg_content = _build_message_content(request, default_prompt)
            if session_type == "fraud":
                # Give the Fraud tool's assistant the claim's case file, so it knows what is
                # already uploaded and checked (documents, photos, notes, red flags).
                from backend.api.intake import case_context_for_agent
                ctx = case_context_for_agent(request.thread_id, current_user)
                if ctx:
                    if isinstance(msg_content, list):
                        msg_content = [{"type": "text", "text": ctx}] + msg_content
                    else:
                        msg_content = f"{ctx}\n\n---\n\n{msg_content}"
            messages    = [HumanMessage(content=msg_content)]
            config      = {"configurable": {"thread_id": request.thread_id}}

            async for event in bot.graph.astream_events({"messages": messages}, config):
                kind = event["event"]
                node = event.get("metadata", {}).get("langgraph_node", "")
                if kind == "on_tool_start":
                    label = _STATUS_LABELS.get(event.get("name", ""))
                    if label:
                        checks.append(label)
                        yield f"data: {json.dumps({'status': label})}\n\n"
                elif kind == "on_chat_model_stream" and node == "claude_summarizer":
                    content = _text(event["data"]["chunk"].content)
                    if content:
                        full_response += _text(content)
                        yield f"data: {json.dumps({'token': content})}\n\n"
        except Exception as e:
            failed = True
            # Staff see a plain message; the real cause goes to the server log
            # (and, for credit/API-key problems, to the audit trail).
            error_msg = friendly_error(e, current_user, "chat")
            yield f"data: {json.dumps({'error': error_msg})}\n\n"
        finally:
            ai_now = datetime.now(timezone.utc).isoformat()
            _sdb.execute(
                "INSERT INTO messages (thread_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (request.thread_id, "ai", full_response or error_msg, ai_now),
            )
            exists = _sdb.execute("SELECT 1 FROM sessions WHERE thread_id = ?", (request.thread_id,)).fetchone()
            if exists:
                _sdb.execute("UPDATE sessions SET updated_at = ? WHERE thread_id = ?", (ai_now, request.thread_id))
            else:
                # Auto-generate title for brand-new sessions
                if session_type == "chat":
                    try:
                        title_msg = await llm.ainvoke([HumanMessage(content=(
                            f"Write a short 3-6 word title for a conversation that starts with this message. "
                            f"Return ONLY the title, no punctuation, no quotes:\n\n{request.query[:200]}"
                        ))])
                        title = _text(title_msg.content).strip().strip('"').strip("'")[:60]
                    except Exception:
                        title = request.query[:55] + ("…" if len(request.query) > 55 else "")
                else:
                    title = "New Assessment"
                _sdb.execute(
                    "INSERT INTO sessions (thread_id, username, title, session_type, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (request.thread_id, current_user, title, session_type, now, ai_now),
                )
            _sdb.commit()
            if session_type == "chat":
                q = request.query.strip().replace("\n", " ")
                summary = f"Agent answered “{q[:80]}{'…' if len(q) > 80 else ''}”"
                details = {"question": q[:300], "checks": checks}
            else:
                summary = "Assistant read the claim" + (f" ({attached_names})" if attached_names else "")
                details = {"checks": checks, "files": attached_names or None}
            if failed:
                summary += " — failed"
                details["error"] = True
            audit(current_user, "agent", "answered", summary, request.thread_id, details)
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────
@router.post("/chat/stream")
async def chat_stream(request: ChatRequest, fastapi_req: Request, current_user: str = Depends(get_current_user)):
    return await _stream(fastapi_req.app.state.bot, request, current_user, session_type="chat")

@router.post("/fraud/chat/stream")
async def fraud_chat_stream(request: ChatRequest, fastapi_req: Request, current_user: str = Depends(get_current_user)):
    return await _stream(
        fastapi_req.app.state.fraud_chat_bot, request, current_user,
        session_type="fraud",
        default_prompt="Please analyse this image and extract any claim fields.",
    )

@router.post("/chat")
async def chat_endpoint(request: ChatRequest, fastapi_req: Request, current_user: str = Depends(get_current_user)):
    """Non-streaming fallback. Kept for compatibility."""
    try:
        bot          = fastapi_req.app.state.bot
        messages     = [HumanMessage(content=request.query)]
        config       = {"configurable": {"thread_id": request.thread_id}}  # ← bug fixed
        full_response = ""
        async for event in bot.graph.astream_events({"messages": messages}, config):
            if (event["event"] == "on_chat_model_stream"
                    and event.get("metadata", {}).get("langgraph_node") == "claude_summarizer"):
                content = _text(event["data"]["chunk"].content)
                if content:
                    full_response += _text(content)
        return {"response": full_response or "I wasn't able to generate a response. Please try again."}
    except Exception as e:
        raise HTTPException(status_code=503, detail=friendly_error(e, current_user, "chat (non-streaming)"))