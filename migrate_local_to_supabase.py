#!/usr/bin/env python3
"""
One-time migration: local SQLite (sessions, messages, fraud_assessments) -> Supabase Postgres.

- Local file is opened READ-ONLY.
- Connection string comes from the DATABASE_URL environment variable (never a flag).
- Re-running is safe: sessions already in Supabase are skipped, and fraud
  assessments already copied (same thread_id + created_at) are skipped.
- The users table (password hashes) is NOT copied.
- The LangGraph checkpoint database is NOT copied.

Usage:
    python migrate_local_to_supabase.py                      # list local usernames
    python migrate_local_to_supabase.py --local-user NAME --dry-run
    python migrate_local_to_supabase.py --local-user NAME
    python migrate_local_to_supabase.py --local-user NAME --to-user admin
"""
import argparse
import os
import sqlite3
import sys

DEFAULT_DB = "./insurai_memory/insurai_sessions.db"

DDL = [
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
        id        BIGSERIAL PRIMARY KEY,
        thread_id TEXT,
        role      TEXT,
        content   TEXT,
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
    "CREATE INDEX IF NOT EXISTS idx_sessions_username ON sessions (username)",
    "CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages (thread_id)",
    "CREATE INDEX IF NOT EXISTS idx_fraud_thread ON fraud_assessments (thread_id)",
    # Extra safeguard: block access through Supabase's public API.
    # The postgres role used by this script and the backend bypasses RLS.
    "ALTER TABLE sessions ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE messages ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE fraud_assessments ENABLE ROW LEVEL SECURITY",
]


def open_local(path):
    if not os.path.exists(path):
        sys.exit(f"Local database not found: {path}")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def list_users(local):
    rows = local.execute(
        "SELECT username, COUNT(*) AS n FROM sessions GROUP BY username ORDER BY n DESC"
    ).fetchall()
    print("Usernames with local data:")
    for r in rows:
        print(f"  {r['username']!r}: {r['n']} sessions")
    print("\nNext: python migrate_local_to_supabase.py --local-user NAME --dry-run")


def table_exists(cur, name):
    cur.execute("SELECT to_regclass(%s)", (f"public.{name}",))
    return cur.fetchone()[0] is not None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-db", default=DEFAULT_DB, help=f"SQLite file (default {DEFAULT_DB})")
    ap.add_argument("--local-user", help="Username in the local database to copy")
    ap.add_argument("--to-user", default="admin", help="Username to store the data under in Supabase (default admin)")
    ap.add_argument("--dry-run", action="store_true", help="Print counts, write nothing")
    args = ap.parse_args()

    local = open_local(args.local_db)

    if not args.local_user:
        list_users(local)
        return

    sessions = local.execute(
        "SELECT * FROM sessions WHERE username = ?", (args.local_user,)
    ).fetchall()
    if not sessions:
        sys.exit(f"No sessions found for local user {args.local_user!r}. Run with no flags to list usernames.")
    thread_ids = [s["thread_id"] for s in sessions]
    marks = ",".join("?" * len(thread_ids))

    messages = local.execute(
        f"SELECT * FROM messages WHERE thread_id IN ({marks}) ORDER BY id", thread_ids
    ).fetchall()
    fraud = local.execute(
        "SELECT * FROM fraud_assessments WHERE username = ? ORDER BY id", (args.local_user,)
    ).fetchall()

    print(f"Local file: {args.local_db}")
    print(f"Local user {args.local_user!r} -> Supabase user {args.to_user!r}")
    print(f"  sessions:          {len(sessions)}")
    print(f"  messages:          {len(messages)}")
    print(f"  fraud_assessments: {len(fraud)}")

    url = os.environ.get("DATABASE_URL")
    if not url:
        if args.dry_run:
            print("\nDry run only (DATABASE_URL not set, so already-copied rows were not checked). Nothing written.")
            return
        sys.exit("DATABASE_URL is not set. Run the read -s line first.")

    try:
        import psycopg
    except ImportError:
        sys.exit('psycopg is not installed. Run: pip install "psycopg[binary]"')

    try:
        conn = psycopg.connect(url, connect_timeout=15)
    except Exception as e:
        sys.exit(f"Could not connect to Supabase: {str(e).splitlines()[0]}")

    with conn:
        cur = conn.cursor()

        existing_threads = set()
        if table_exists(cur, "sessions"):
            cur.execute("SELECT thread_id FROM sessions WHERE thread_id = ANY(%s)", (thread_ids,))
            existing_threads = {r[0] for r in cur.fetchall()}

        new_sessions = [s for s in sessions if s["thread_id"] not in existing_threads]
        new_threads = {s["thread_id"] for s in new_sessions}
        new_messages = [m for m in messages if m["thread_id"] in new_threads]

        existing_fraud = set()
        if table_exists(cur, "fraud_assessments"):
            cur.execute(
                "SELECT thread_id, created_at FROM fraud_assessments WHERE username = %s",
                (args.to_user,),
            )
            existing_fraud = {(r[0], r[1]) for r in cur.fetchall()}
        new_fraud = [f for f in fraud if (f["thread_id"], f["created_at"]) not in existing_fraud]

        print("\nTo be copied (new rows only):")
        print(f"  sessions:          {len(new_sessions)}  ({len(existing_threads)} already in Supabase, skipped)")
        print(f"  messages:          {len(new_messages)}")
        print(f"  fraud_assessments: {len(new_fraud)}  ({len(fraud) - len(new_fraud)} already in Supabase, skipped)")

        if args.dry_run:
            print("\nDry run only. Nothing written.")
            return

        for stmt in DDL:
            cur.execute(stmt)

        cur.executemany(
            "INSERT INTO sessions (thread_id, username, title, created_at, updated_at, session_type) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (thread_id) DO NOTHING",
            [
                (s["thread_id"], args.to_user, s["title"], s["created_at"], s["updated_at"],
                 s["session_type"] or "chat")
                for s in new_sessions
            ],
        )
        cur.executemany(
            'INSERT INTO messages (thread_id, role, content, "timestamp") VALUES (%s, %s, %s, %s)',
            [(m["thread_id"], m["role"], m["content"], m["timestamp"]) for m in new_messages],
        )
        cur.executemany(
            "INSERT INTO fraud_assessments (thread_id, username, created_at, form_data, result, "
            "risk_level, probability, vehicle_ngn, vehicle_make, base_policy) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (f["thread_id"], args.to_user, f["created_at"], f["form_data"], f["result"],
                 f["risk_level"], f["probability"], f["vehicle_ngn"], f["vehicle_make"], f["base_policy"])
                for f in new_fraud
            ],
        )

        # Verify inside the same transaction
        cur.execute("SELECT COUNT(*) FROM sessions WHERE username = %s", (args.to_user,))
        s_total = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM messages WHERE thread_id IN (SELECT thread_id FROM sessions WHERE username = %s)",
            (args.to_user,),
        )
        m_total = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM fraud_assessments WHERE username = %s", (args.to_user,))
        f_total = cur.fetchone()[0]

    print("\nDone. Supabase now holds for this user:")
    print(f"  sessions:          {s_total}")
    print(f"  messages:          {m_total}")
    print(f"  fraud_assessments: {f_total}")
    print("Check them in Supabase under Table Editor.")


if __name__ == "__main__":
    main()