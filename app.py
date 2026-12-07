import os
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pathlib import Path
import sqlite3
import bcrypt
from datetime import datetime, timezone

from backend.core.lifespan import lifespan
from backend.api import audit, auth, chat, dashboard, fraud, intake, knowledge
from backend.db.database import init_db, seed_default_admin
from backend.config import settings

init_db()
seed_default_admin(settings.default_password)

app = FastAPI(title="InsurAI Copilot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(dashboard.router)
app.include_router(fraud.router)
app.include_router(knowledge.router)
app.include_router(audit.router)
app.include_router(intake.router)

_DIST = Path(__file__).parent / "frontend" / "dist"
if (_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(_DIST / "assets")), name="vite-assets")

def _spa():
    dist_index = _DIST / "index.html"
    if dist_index.exists():
        # no-cache: always revalidate, so a new build is picked up on a normal reload
        return FileResponse(str(dist_index), headers={"Cache-Control": "no-cache"})
    return {"status": "online", "message": "InsurAI Copilot API is running. Frontend is hosted on Cloudflare."}

for _path in ["/", "/demo", "/login", "/chat", "/fraud", "/dashboard", "/analytics", "/knowledge", "/audit"]:
    app.add_api_route(_path, _spa, methods=["GET"])


@app.get("/fraud/{thread_id}", include_in_schema=False)
def _spa_fraud(thread_id: str):
    """A claim's own page, so refreshing or sharing /fraud/<id> works."""
    return _spa()


@app.get("/favicon.svg", include_in_schema=False)
def _favicon():
    """The browser-tab icon (built from frontend/public/favicon.svg)."""
    icon = _DIST / "favicon.svg"
    if icon.exists():
        return FileResponse(str(icon), media_type="image/svg+xml", headers={"Cache-Control": "no-cache"})
    return Response(status_code=404)

@app.get("/health")
async def health(): return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)