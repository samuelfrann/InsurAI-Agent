"""Turn internal errors into messages staff can act on.

Raw API errors (billing, keys, rate limits, stack traces) never reach the screen.
The real cause is printed to the server log, and service problems that only an
administrator can fix (credit, API key) are also written to the audit trail.
"""
import traceback

import anthropic

ADMIN_USER = "admin"

MSG_UNAVAILABLE = ("InsurAI's assistant is temporarily unavailable. Your message has been saved. "
                   "Please try again later, and let your administrator know if this continues.")
MSG_BUSY = "InsurAI is very busy right now. Please wait a minute and try again."
MSG_NETWORK = "InsurAI couldn't reach its service. Check your connection and try again."
MSG_GENERIC = "Something went wrong while preparing your answer. Please try again."

# Shown only to the admin account, so the person who can fix it knows why
_ADMIN_HINTS = {
    "credit": "Admin: the Anthropic API credit balance is too low. Add credits in the Anthropic Console (Plans & Billing).",
    "auth": "Admin: the Anthropic API key is missing, invalid or lacks permission. Check ANTHROPIC_API_KEY.",
}


def classify(e: BaseException) -> str:
    text = str(e).lower()
    if "credit balance" in text or "billing" in text:
        return "credit"
    if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)) or "api key" in text:
        return "auth"
    if isinstance(e, anthropic.RateLimitError) or "overloaded" in text or "529" in text:
        return "busy"
    if isinstance(e, (anthropic.APIConnectionError, anthropic.APITimeoutError)) or "timed out" in text:
        return "network"
    if isinstance(e, anthropic.InternalServerError):
        return "busy"
    return "generic"


def friendly_error(e: BaseException, username: str = "", where: str = "") -> str:
    """Log the real error and return the message to show this user."""
    kind = classify(e)
    print(f"⚠️  [{where or 'error'}] {kind}: {type(e).__name__}: {e}")
    if kind == "generic":
        traceback.print_exc()
    if kind in ("credit", "auth"):
        try:
            from backend.services.audit import record
            record(username or "system", "agent", "service_unavailable",
                   "Service unavailable: " + ("API credit too low" if kind == "credit" else "API key problem"),
                   details={"where": where})
        except Exception:
            pass
        msg = MSG_UNAVAILABLE
        if username == ADMIN_USER:
            msg += "\n\n" + _ADMIN_HINTS[kind]
        return msg
    return {"busy": MSG_BUSY, "network": MSG_NETWORK}.get(kind, MSG_GENERIC)
