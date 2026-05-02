import sqlite3
from pathlib import Path
from typing import Iterable, Tuple

DB_PATH = Path(__file__).with_name("reviews.sqlite3")

def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

def init_db() -> None:
    conn = connect()
    conn.execute(
        """CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text_raw TEXT NOT NULL,
            text_clean TEXT NOT NULL,
            target TEXT NOT NULL,
            len_chars INTEGER NOT NULL,
            len_words INTEGER NOT NULL
        );"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_reviews_target ON reviews(target);")
    conn.commit()
    conn.close()

def insert_reviews(rows: Iterable[Tuple[str, str, str, int, int]]) -> int:
    conn = connect()
    cur = conn.cursor()
    cur.executemany(
        "INSERT INTO reviews(text_raw, text_clean, target, len_chars, len_words) VALUES(?,?,?,?,?)",
        rows
    )
    conn.commit()
    n = cur.rowcount
    conn.close()
    return n

def fetch_stats() -> dict:
    conn = connect()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM reviews;")
    n = cur.fetchone()[0]
    cur.execute("SELECT target, COUNT(*) FROM reviews GROUP BY target;")
    by_target = {t: c for t, c in cur.fetchall()}
    conn.close()
    return {"n": n, "by_target": by_target}
