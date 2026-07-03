import json

import pymysql

from config import MYSQL_DATABASE, MYSQL_HOST, MYSQL_PASSWORD, MYSQL_PORT, MYSQL_USER

SCHEMA = """
CREATE TABLE IF NOT EXISTS qa_logs (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    question TEXT NOT NULL,
    suggested_reply MEDIUMTEXT,
    rationale MEDIUMTEXT,
    sources JSON,
    top_k INT,
    model VARCHAR(64),
    latency_ms INT,
    feedback VARCHAR(10) DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
"""

# qa_logs may already exist from before the `feedback` column was added; ALTER is a no-op once
# the column is there.
ADD_FEEDBACK_COLUMN = """
ALTER TABLE qa_logs ADD COLUMN feedback VARCHAR(10) DEFAULT NULL
"""


def get_connection():
    return pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DATABASE,
        autocommit=True,
    )


def ensure_schema():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
            try:
                cur.execute(ADD_FEEDBACK_COLUMN)
            except pymysql.err.OperationalError as e:
                if "Duplicate column name" not in str(e):
                    raise
    finally:
        conn.close()


def log_qa(
    question: str,
    suggested_reply: str,
    rationale: str,
    sources: list[dict],
    top_k: int,
    model: str,
    latency_ms: int,
) -> int:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO qa_logs (question, suggested_reply, rationale, sources, top_k, model, latency_ms) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (question, suggested_reply, rationale, json.dumps(sources), top_k, model, latency_ms),
            )
            return cur.lastrowid
    finally:
        conn.close()


def set_feedback(log_id: int, feedback: str) -> bool:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE qa_logs SET feedback = %s WHERE id = %s", (feedback, log_id))
            return cur.rowcount > 0
    finally:
        conn.close()


def get_feedback_stats() -> dict:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT "
                "SUM(feedback = 'up') AS up_count, "
                "SUM(feedback = 'down') AS down_count "
                "FROM qa_logs WHERE feedback IS NOT NULL"
            )
            up_count, down_count = cur.fetchone()
            up_count = up_count or 0
            down_count = down_count or 0
            total = up_count + down_count
            return {
                "rated_count": total,
                "up_count": up_count,
                "down_count": down_count,
                "positive_pct": round(up_count / total * 100, 1) if total else None,
            }
    finally:
        conn.close()


def get_history(limit: int = 50) -> list[dict]:
    conn = get_connection()
    try:
        with conn.cursor(pymysql.cursors.DictCursor) as cur:
            cur.execute(
                "SELECT id, question, suggested_reply, rationale, sources, top_k, model, latency_ms, "
                "feedback, created_at "
                "FROM qa_logs ORDER BY id DESC LIMIT %s",
                (limit,),
            )
            rows = cur.fetchall()
            for row in rows:
                row["sources"] = json.loads(row["sources"]) if row["sources"] else []
                row["created_at"] = row["created_at"].isoformat()
            return rows
    finally:
        conn.close()
