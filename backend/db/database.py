import os
import sqlite3
import threading
import bcrypt
from datetime import datetime, timezone

# 1. Paths (navigate up from backend/db/ to the root folder)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(BASE_DIR, "insurai_memory")
os.makedirs(DB_PATH, exist_ok=True)

MEMORY_DB_PATH   = os.path.join(DB_PATH, "insurai_memory.db")      # LangGraph checkpoints (still SQLite)
SESSIONS_DB_PATH = os.path.join(DB_PATH, "insurai_sessions.db")    # used only when DATABASE_URL is not set

# 2. Choose the backend: Supabase Postgres if DATABASE_URL is set, otherwise local SQLite.
DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip()
IS_PG = DATABASE_URL.startswith(("postgres://", "postgresql://"))


class PgConnection:
    """
    Small wrapper that makes a psycopg connection behave like the sqlite3 connection
    the API files already use: execute(sql, params), fetchone/fetchall on the result,
    commit(), rollback(). It also:
      - converts '?' placeholders to '%s' and escapes literal '%' (e.g. LIKE '%x%')
      - releases read-only transactions straight away (no idle-in-transaction)
      - rolls back on errors so one failed query never poisons the shared connection
      - reconnects if the server dropped the idle connection
    """

    def __init__(self, url: str):
        self._url = url
        self._lock = threading.RLock()
        self._dirty = False          # True while a write transaction is open
        self._conn = None
        self._connect()

    def _connect(self):
        import psycopg
        self._conn = psycopg.connect(
            self._url,
            connect_timeout=15,
            keepalives=1,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=3,
        )
        self._dirty = False

    @staticmethod
    def _translate(sql, params):
        if params:
            return sql.replace("%", "%%").replace("?", "%s"), tuple(params)
        return sql, None

    def execute(self, sql, params=()):
        import psycopg
        sql, params = self._translate(sql, params)
        is_read = sql.lstrip()[:6].upper() == "SELECT"

        with self._lock:
            for attempt in (1, 2):
                try:
                    if self._conn.closed:
                        if self._dirty:
                            self._dirty = False
                            raise psycopg.OperationalError("connection lost during a write transaction")
                        self._connect()
                    cur = self._conn.execute(sql, params)
                    break
                except (psycopg.OperationalError, psycopg.InterfaceError):
                    was_dirty = self._dirty
                    self._dirty = False
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    if was_dirty or attempt == 2:
                        raise
                    self._connect()          # idle connection was dropped: reconnect and retry once
                except Exception:
                    self._safe_rollback()
                    raise

            if is_read:
                if not self._dirty:
                    self._conn.commit()      # results are already fetched client-side; release the transaction
            else:
                self._dirty = True
            return cur

    def _safe_rollback(self):
        try:
            self._conn.rollback()
        except Exception:
            pass
        self._dirty = False

    def commit(self):
        with self._lock:
            try:
                self._conn.commit()
            finally:
                self._dirty = False

    def rollback(self):
        with self._lock:
            self._safe_rollback()

    def close(self):
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass


# 3. Global connection (same name the API files already import)
if IS_PG:
    conn = PgConnection(DATABASE_URL)
    print("🗄️  Using Supabase Postgres for chats, sessions and fraud assessments.")
else:
    conn = sqlite3.connect(SESSIONS_DB_PATH, check_same_thread=False)
    print("🗄️  DATABASE_URL not set - using local SQLite.")


# 4. Database initialization
_PG_DDL = [
    """
    CREATE TABLE IF NOT EXISTS users (
        username      TEXT PRIMARY KEY,
        password_hash TEXT NOT NULL,
        created_at    TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        thread_id    TEXT PRIMARY KEY,
        username     TEXT,
        title        TEXT,
        created_at   TEXT,
        updated_at   TEXT,
        session_type TEXT DEFAULT 'chat'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id          BIGSERIAL PRIMARY KEY,
        thread_id   TEXT,
        role        TEXT,
        content     TEXT,
        "timestamp" TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fraud_assessments (
        id           BIGSERIAL PRIMARY KEY,
        thread_id    TEXT NOT NULL,
        username     TEXT NOT NULL,
        created_at   TEXT NOT NULL,
        form_data    TEXT NOT NULL,
        result       TEXT NOT NULL,
        risk_level   TEXT NOT NULL,
        probability  DOUBLE PRECISION NOT NULL,
        vehicle_ngn  DOUBLE PRECISION,
        vehicle_make TEXT,
        base_policy  TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS case_files (
        thread_id  TEXT PRIMARY KEY,
        username   TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data       TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        id         BIGSERIAL PRIMARY KEY,
        created_at TEXT NOT NULL,
        username   TEXT NOT NULL,
        category   TEXT NOT NULL,
        action     TEXT NOT NULL,
        thread_id  TEXT,
        summary    TEXT NOT NULL,
        details    TEXT
    )
    """,
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS session_type TEXT DEFAULT 'chat'",
    "CREATE INDEX IF NOT EXISTS idx_sessions_username ON sessions (username)",
    "CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages (thread_id)",
    "CREATE INDEX IF NOT EXISTS idx_fraud_thread ON fraud_assessments (thread_id)",
    "CREATE INDEX IF NOT EXISTS idx_audit_user_time ON audit_events (username, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_audit_thread ON audit_events (thread_id)",
    # Block access through Supabase's public API; the postgres role used here bypasses RLS.
    "ALTER TABLE users ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE sessions ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE messages ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE fraud_assessments ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE audit_events ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE case_files ENABLE ROW LEVEL SECURITY",
]


def init_db():
    if IS_PG:
        for stmt in _PG_DDL:
            conn.execute(stmt)
        conn.commit()
        return

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            username      TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            created_at    TEXT
        );
        CREATE TABLE IF NOT EXISTS sessions (
            thread_id  TEXT PRIMARY KEY,
            username   TEXT,
            title      TEXT,
            created_at TEXT,
            updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS messages (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id  TEXT,
            role       TEXT,
            content    TEXT,
            timestamp  TEXT
        );
        CREATE TABLE IF NOT EXISTS fraud_assessments (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id    TEXT NOT NULL,
            username     TEXT NOT NULL,
            created_at   TEXT NOT NULL,
            form_data    TEXT NOT NULL,
            result       TEXT NOT NULL,
            risk_level   TEXT NOT NULL,
            probability  REAL NOT NULL,
            vehicle_ngn  REAL,
            vehicle_make TEXT,
            base_policy  TEXT
        );
        CREATE TABLE IF NOT EXISTS case_files (
            thread_id  TEXT PRIMARY KEY,
            username   TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            data       TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS audit_events (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            username   TEXT NOT NULL,
            category   TEXT NOT NULL,
            action     TEXT NOT NULL,
            thread_id  TEXT,
            summary    TEXT NOT NULL,
            details    TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_audit_user_time ON audit_events (username, created_at);
        CREATE INDEX IF NOT EXISTS idx_audit_thread ON audit_events (thread_id);
    """)

    # Apply schema migrations safely
    try:
        conn.execute("ALTER TABLE sessions ADD COLUMN username TEXT DEFAULT 'admin'")
    except sqlite3.OperationalError:
        pass

    try:
        conn.execute("ALTER TABLE sessions ADD COLUMN session_type TEXT DEFAULT 'chat'")
    except sqlite3.OperationalError:
        pass

    conn.commit()


# 5. Demo user seeding
# Reads DEMO_USER and DEMO_PASSWORD from the Space secrets. With Supabase the account
# persists across restarts; this keeps its password in sync with the secret.
def seed_demo_user():
    demo_user = (os.environ.get("DEMO_USER") or "").strip()
    demo_pw = os.environ.get("DEMO_PASSWORD") or ""

    if not demo_user or not demo_pw:
        print("ℹ️  DEMO_USER / DEMO_PASSWORD not set - skipping demo user seeding.")
        return
    if demo_user == "admin":
        print("⚠️  DEMO_USER must not be 'admin' - skipping demo user seeding.")
        return

    row = conn.execute(
        "SELECT password_hash FROM users WHERE username = ?", (demo_user,)
    ).fetchone()

    if row is None:
        hashed = bcrypt.hashpw(demo_pw.encode(), bcrypt.gensalt()).decode()
        conn.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (demo_user, hashed, datetime.now(timezone.utc).isoformat())
        )
        conn.commit()
        print(f"✅  Demo user '{demo_user}' created.")
    elif not bcrypt.checkpw(demo_pw.encode(), row[0].encode()):
        hashed = bcrypt.hashpw(demo_pw.encode(), bcrypt.gensalt()).decode()
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?", (hashed, demo_user)
        )
        conn.commit()
        print(f"✅  Demo user '{demo_user}' password refreshed.")
    else:
        print(f"✅  Demo user '{demo_user}' already present.")


# 6. Default admin seeding
# app.py calls this at startup, so it also triggers the demo user seeding.
def seed_default_admin(default_pw: str = "insurai123"):
    if not conn.execute("SELECT 1 FROM users").fetchone():
        hashed = bcrypt.hashpw(default_pw.encode(), bcrypt.gensalt()).decode()
        conn.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            ("admin", hashed, datetime.now(timezone.utc).isoformat())
        )
        conn.commit()
        # Password is never printed, so it cannot leak into the Space logs.
        print("\n✅  Default admin created — username: admin\n")

    seed_demo_user()