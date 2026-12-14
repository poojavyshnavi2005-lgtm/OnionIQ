"""SQLite database initialization, versioned additive migrations, and persistence helpers for OnionIQ."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from werkzeug.security import generate_password_hash

from .config import DATABASE_PATH, DEFAULT_GRADING_CONFIG, DEMO_USERS, ensure_directories

CURRENT_SCHEMA_VERSION = 3


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row factory enabled."""
    target = db_path or DATABASE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_transaction(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager providing an atomic SQLite transaction."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'Field Quality Inspector',
    location TEXT NOT NULL DEFAULT 'Nashik, Maharashtra',
    camera_preference TEXT NOT NULL DEFAULT 'auto',
    report_include_crops INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS grading_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    min_diameter_mm REAL NOT NULL,
    grade_a_min_diameter_mm REAL NOT NULL,
    min_healthy_pct REAL NOT NULL,
    max_defective_pct REAL NOT NULL,
    mold_tolerance_pct REAL NOT NULL,
    rotten_tolerance_pct REAL NOT NULL,
    sprouted_tolerance_pct REAL NOT NULL,
    enable_urs INTEGER NOT NULL DEFAULT 0,
    urs_min_grade_a_pct REAL NOT NULL DEFAULT 75.0,
    updated_by INTEGER,
    updated_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (updated_by) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_code TEXT NOT NULL UNIQUE,
    inspector_id INTEGER NOT NULL,
    inspection_type TEXT NOT NULL CHECK (inspection_type IN ('single', 'batch')),
    batch_id TEXT,
    variety TEXT NOT NULL,
    location TEXT NOT NULL,
    inspected_at TEXT NOT NULL,
    reference_marker_mm REAL,
    confidence_threshold REAL NOT NULL DEFAULT 0.25,
    notes TEXT,
    total_onions INTEGER NOT NULL DEFAULT 0,
    healthy_count INTEGER NOT NULL DEFAULT 0,
    mold_count INTEGER NOT NULL DEFAULT 0,
    rotten_count INTEGER NOT NULL DEFAULT 0,
    sprouted_count INTEGER NOT NULL DEFAULT 0,
    healthy_pct REAL NOT NULL DEFAULT 0.0,
    defective_pct REAL NOT NULL DEFAULT 0.0,
    avg_diameter_mm REAL,
    min_diameter_mm REAL,
    max_diameter_mm REAL,
    undersized_count INTEGER,
    undersized_pct REAL,
    grade_a_count INTEGER,
    grade_a_pct REAL,
    ai_provisional_grade TEXT NOT NULL,
    ai_recommendation TEXT NOT NULL,
    final_grade TEXT NOT NULL,
    final_recommendation TEXT NOT NULL,
    urs_status TEXT NOT NULL DEFAULT 'Not Assessed',
    inspector_corrected INTEGER NOT NULL DEFAULT 0,
    inspector_remarks TEXT,
    status TEXT NOT NULL DEFAULT 'completed' CHECK (status IN ('draft', 'completed', 'finalized')),
    is_saved INTEGER NOT NULL DEFAULT 1,
    original_inspection_id INTEGER,
    grading_config_id INTEGER,
    inspector_verified INTEGER NOT NULL DEFAULT 0,
    verified_at TEXT,
    model_version TEXT NOT NULL DEFAULT 'YOLO11n-onioniq_corrected',
    grading_rule_version TEXT NOT NULL DEFAULT 'prototype-v2.0',
    created_at TEXT NOT NULL,
    FOREIGN KEY (inspector_id) REFERENCES users(id) ON DELETE RESTRICT,
    FOREIGN KEY (original_inspection_id) REFERENCES inspections(id) ON DELETE SET NULL,
    FOREIGN KEY (grading_config_id) REFERENCES grading_configs(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS inspection_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL,
    image_index INTEGER NOT NULL DEFAULT 0,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    annotated_filename TEXT,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    brightness_score REAL NOT NULL,
    blur_score REAL NOT NULL,
    quality_warnings_json TEXT NOT NULL DEFAULT '[]',
    calibration_json TEXT,
    detections_in_image INTEGER NOT NULL DEFAULT 0,
    file_sha256 TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL,
    image_id INTEGER NOT NULL,
    onion_index INTEGER NOT NULL,
    ai_class TEXT NOT NULL,
    final_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_x1 REAL NOT NULL,
    bbox_y1 REAL NOT NULL,
    bbox_x2 REAL NOT NULL,
    bbox_y2 REAL NOT NULL,
    bbox_width_px REAL NOT NULL,
    bbox_height_px REAL NOT NULL,
    estimated_diameter_mm REAL,
    is_undersized INTEGER,
    crop_filename TEXT,
    inspector_corrected INTEGER NOT NULL DEFAULT 0,
    is_excluded INTEGER NOT NULL DEFAULT 0,
    exclusion_reason TEXT,
    correction_reason TEXT,
    is_suspected_duplicate INTEGER NOT NULL DEFAULT 0,
    individual_grade TEXT,
    is_manual INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE,
    FOREIGN KEY (image_id) REFERENCES inspection_images(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS detection_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL,
    detection_id INTEGER,
    action TEXT NOT NULL,
    previous_value TEXT,
    new_value TEXT,
    reason TEXT,
    inspector_id INTEGER,
    created_at TEXT NOT NULL,
    FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE,
    FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE SET NULL,
    FOREIGN KEY (inspector_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_code TEXT NOT NULL UNIQUE,
    inspection_id INTEGER NOT NULL,
    generated_by INTEGER NOT NULL,
    pdf_filename TEXT NOT NULL,
    qr_payload TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    revision_number INTEGER NOT NULL DEFAULT 1,
    is_superseded INTEGER NOT NULL DEFAULT 0,
    superseded_by TEXT,
    model_version TEXT,
    grading_rule_version TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE,
    FOREIGN KEY (generated_by) REFERENCES users(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS reinspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_inspection_id INTEGER NOT NULL,
    child_inspection_id INTEGER NOT NULL UNIQUE,
    comparison_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (parent_inspection_id) REFERENCES inspections(id) ON DELETE CASCADE,
    FOREIGN KEY (child_inspection_id) REFERENCES inspections(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_inspections_created_at ON inspections(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inspections_inspector ON inspections(inspector_id);
CREATE INDEX IF NOT EXISTS idx_detections_inspection ON detections(inspection_id);
CREATE INDEX IF NOT EXISTS idx_reports_code ON reports(report_code);
CREATE INDEX IF NOT EXISTS idx_audit_inspection ON detection_audit_log(inspection_id);
"""


def _existing_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    return {str(r["name"]) for r in rows}


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if column not in _existing_columns(conn, table):
        conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{column}" {definition}')


def run_additive_migrations(conn: sqlite3.Connection) -> None:
    """Apply safe, non-destructive additive schema migrations preserving all existing records."""
    now = utc_now_iso()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )

    # Migration v2: add audit, exclusion, verification, version tracking, image hash, and report revisions
    existing_v2 = conn.execute("SELECT version FROM schema_migrations WHERE version = 2").fetchone()
    if existing_v2 is None:
        _ensure_column(conn, "inspections", "inspector_verified", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "inspections", "verified_at", "TEXT")
        _ensure_column(conn, "inspections", "model_version", "TEXT NOT NULL DEFAULT 'YOLO11n-onioniq_corrected'")
        _ensure_column(conn, "inspections", "grading_rule_version", "TEXT NOT NULL DEFAULT 'prototype-v1.0'")

        _ensure_column(conn, "inspection_images", "file_sha256", "TEXT")

        _ensure_column(conn, "detections", "is_excluded", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "detections", "exclusion_reason", "TEXT")
        _ensure_column(conn, "detections", "correction_reason", "TEXT")
        _ensure_column(conn, "detections", "is_suspected_duplicate", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "detections", "individual_grade", "TEXT")

        _ensure_column(conn, "reports", "revision_number", "INTEGER NOT NULL DEFAULT 1")
        _ensure_column(conn, "reports", "is_superseded", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "reports", "superseded_by", "TEXT")
        _ensure_column(conn, "reports", "model_version", "TEXT")
        _ensure_column(conn, "reports", "grading_rule_version", "TEXT")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_id INTEGER NOT NULL,
                detection_id INTEGER,
                action TEXT NOT NULL,
                previous_value TEXT,
                new_value TEXT,
                reason TEXT,
                inspector_id INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE,
                FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE SET NULL,
                FOREIGN KEY (inspector_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_inspection ON detection_audit_log(inspection_id)")
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (2, ?, ?)",
            ("Add detection exclusion, audit log, verification flags, image hashes, and report revisions", now),
        )

    # Migration v3: add is_manual flag for inspector-added missed onions (never fabricates AI confidence)
    existing_v3 = conn.execute("SELECT version FROM schema_migrations WHERE version = 3").fetchone()
    if existing_v3 is None:
        _ensure_column(conn, "detections", "is_manual", "INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (3, ?, ?)",
            ("Add is_manual column on detections for manual missed-onion entries", now),
        )


def init_db(db_path: Path | None = None) -> None:
    """Initialize SQLite schema, run additive migrations, and seed demo users & default grading config safely."""
    ensure_directories()
    now = utc_now_iso()
    with db_transaction(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        run_additive_migrations(conn)

        # Seed demo accounts only if they do not already exist (never overwrite existing data)
        for user in DEMO_USERS:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ? OR email = ?",
                (user["username"], user["email"]),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO users (username, email, password_hash, full_name, role, location, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user["username"],
                        user["email"],
                        generate_password_hash(user["password"], method="pbkdf2:sha256"),
                        user["full_name"],
                        user["role"],
                        user["location"],
                        now,
                    ),
                )

        # Seed default grading config only if table is empty
        cfg_count = conn.execute("SELECT COUNT(*) AS cnt FROM grading_configs").fetchone()["cnt"]
        if cfg_count == 0:
            cfg = DEFAULT_GRADING_CONFIG
            conn.execute(
                """
                INSERT INTO grading_configs (
                    name, min_diameter_mm, grade_a_min_diameter_mm,
                    min_healthy_pct, max_defective_pct,
                    mold_tolerance_pct, rotten_tolerance_pct, sprouted_tolerance_pct,
                    enable_urs, urs_min_grade_a_pct, updated_at, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    cfg["name"],
                    cfg["min_diameter_mm"],
                    cfg["grade_a_min_diameter_mm"],
                    cfg["min_healthy_pct"],
                    cfg["max_defective_pct"],
                    cfg["mold_tolerance_pct"],
                    cfg["rotten_tolerance_pct"],
                    cfg["sprouted_tolerance_pct"],
                    1 if cfg["enable_urs"] else 0,
                    cfg["urs_min_grade_a_pct"],
                    now,
                ),
            )
