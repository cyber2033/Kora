"""Local CSV and SQLite violation event logger with cooldown filtering."""
import csv
import sqlite3
import time
from datetime import datetime
from pathlib import Path

FIELDS = ["timestamp", "worker_id", "violation", "zone", "snapshot_path", "confidence_note"]


class ViolationLogger:
    """Writes cooldown-filtered violation rows to CSV and optional local SQLite."""

    def __init__(
        self,
        path="outputs/violations.csv",
        cooldown_seconds=15,
        db_path=None,
        source_name="local",
    ):
        self.path = Path(path)
        self.cooldown = cooldown_seconds
        self.source_name = str(source_name)
        self.last_logged = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.csv_fields = list(FIELDS)
        if not self.path.exists():
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.csv_fields).writeheader()
        else:
            # Preserve header compatibility if an older CSV file already exists.
            with open(self.path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                existing_header = next(reader, None)
                if existing_header:
                    self.csv_fields = existing_header

        self.db_path = Path(db_path) if db_path else None
        self._conn = None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    worker_id TEXT NOT NULL,
                    violation TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL,
                    confidence REAL
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events (timestamp)")
            self._conn.commit()

    def log(
        self,
        worker_id,
        violation,
        event_time=None,
        zone="",
        snapshot_path="",
        confidence=None,
    ):
        """Log a violation if the per-worker cooldown has elapsed."""
        now = time.monotonic() if event_time is None else float(event_time)
        key = (worker_id, violation)
        last_time = self.last_logged.get(key)
        if last_time is not None and (now - last_time) < self.cooldown:
            return False
        self.last_logged[key] = now

        ts = datetime.now().astimezone().isoformat(timespec="seconds")
        wid = str(worker_id) if worker_id is not None else "unknown"
        zone_text = zone or "-"
        snap_text = str(snapshot_path or "")

        row = {
            "timestamp": ts,
            "worker_id": wid,
            "violation": violation,
            "zone": zone_text,
            "snapshot_path": snap_text,
            "confidence_note": "Rule-based PPE association; review video before enforcement",
        }
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.csv_fields, extrasaction="ignore").writerow(row)

        if self._conn is not None:
            self._conn.execute(
                """
                INSERT INTO events (timestamp, source, worker_id, violation, zone, snapshot_path, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, self.source_name, wid, violation, zone_text, snap_text, confidence),
            )
            self._conn.commit()
        return True

    def get_recent_events(self, limit=50):
        """Fetch the most recent violation events from SQLite (or CSV fallback)."""
        if self._conn is not None:
            cur = self._conn.execute(
                "SELECT timestamp, source, worker_id, violation, zone, snapshot_path "
                "FROM events ORDER BY id DESC LIMIT ?",
                (int(limit),),
            )
            cols = ["timestamp", "source", "worker_id", "violation", "zone", "snapshot_path"]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

        if not self.path.exists():
            return []
        with open(self.path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return list(reversed(rows[-limit:]))

    def close(self):
        """Close the SQLite database connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
