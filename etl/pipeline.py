import csv
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "plasticfish.db"
RAW_DIR = BASE_DIR / "data" / "raw"
ARCHIVE_DIR = BASE_DIR / "data" / "archive"
REJECTS_DIR = BASE_DIR / "data" / "rejects"

CITY_COORDS = {
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "bengaluru": (12.9716, 77.5946),
    "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639),
    "kochi": (9.9312, 76.2673),
    "goa": (15.2993, 74.1240),
    "pune": (18.5204, 73.8567),
    "visakhapatnam": (17.6868, 83.2185),
}


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_etl_tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS etl_raw_ingest (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL,
            stream_type TEXT NOT NULL,
            source_file TEXT NOT NULL,
            record_hash TEXT UNIQUE NOT NULL,
            raw_json TEXT NOT NULL,
            ingested_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS etl_run_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            source_pattern TEXT NOT NULL,
            rows_read INTEGER NOT NULL DEFAULT 0,
            rows_valid INTEGER NOT NULL DEFAULT 0,
            rows_rejected INTEGER NOT NULL DEFAULT 0,
            rows_inserted INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            notes TEXT NOT NULL,
            ran_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS surge_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            zone TEXT NOT NULL,
            rainfall_mm REAL NOT NULL,
            tide_m REAL NOT NULL,
            day_of_week INTEGER NOT NULL,
            actual_plastic_kg REAL NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS city_pollution (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            city TEXT NOT NULL,
            area TEXT NOT NULL,
            tonnes REAL NOT NULL,
            lat REAL NOT NULL,
            lng REAL NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_surge_obs_zone ON surge_observations(zone);
        CREATE INDEX IF NOT EXISTS idx_city_pol_city ON city_pollution(city);

        DROP VIEW IF EXISTS vw_zone_surge_analytics;
        CREATE VIEW vw_zone_surge_analytics AS
        SELECT
            zone,
            COUNT(*) AS observation_count,
            ROUND(AVG(actual_plastic_kg), 1) AS avg_plastic_kg,
            ROUND(MAX(actual_plastic_kg), 1) AS max_plastic_kg,
            ROUND(AVG(rainfall_mm), 1) AS avg_rainfall_mm,
            ROUND(AVG(tide_m), 2) AS avg_tide_m
        FROM surge_observations
        GROUP BY zone
        ORDER BY avg_plastic_kg DESC;

        DROP VIEW IF EXISTS vw_city_pollution_summary;
        CREATE VIEW vw_city_pollution_summary AS
        SELECT
            city,
            COUNT(*) AS hotspot_count,
            ROUND(SUM(tonnes), 1) AS total_tonnes_per_month,
            ROUND(AVG(tonnes), 1) AS avg_tonnes_per_hotspot
        FROM city_pollution
        GROUP BY city
        ORDER BY total_tonnes_per_month DESC;
    """)
    conn.commit()


def detect_stream(row: Dict[str, Any]) -> str:
    keys = {k.strip().lower() for k in row.keys()}
    if "actual_plastic_kg" in keys or ("rainfall_mm" in keys and "tide_m" in keys):
        return "surge_observation"
    if "tonnes" in keys or "city" in keys:
        return "city_pollution"
    return "unknown"


def validate_surge_row(row: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        zone = str(row.get("zone") or "Mumbai Coastal Belt").strip()
        if len(zone) < 2:
            return False, "Zone too short", {}

        rainfall_mm = float(row["rainfall_mm"])
        tide_m = float(row["tide_m"])
        day_of_week = int(float(row["day_of_week"]))
        actual_plastic_kg = float(row["actual_plastic_kg"])

        if not (0.0 <= rainfall_mm <= 500.0):
            return False, f"rainfall_mm out of range (0..500): {rainfall_mm}", {}
        if not (0.1 <= tide_m <= 6.0):
            return False, f"tide_m out of range (0.1..6.0): {tide_m}", {}
        if not (0 <= day_of_week <= 6):
            return False, f"day_of_week out of range (0..6): {day_of_week}", {}
        if not (0.0 < actual_plastic_kg <= 10000.0):
            return False, f"actual_plastic_kg out of range (0..10000): {actual_plastic_kg}", {}

        return True, "OK", {
            "zone": zone.title(),
            "rainfall_mm": round(rainfall_mm, 2),
            "tide_m": round(tide_m, 2),
            "day_of_week": day_of_week,
            "actual_plastic_kg": round(actual_plastic_kg, 2),
        }
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"Surge parse error: {exc}", {}


def validate_pollution_row(row: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        city = str(row.get("city") or "").strip()
        area = str(row.get("area") or "Reported Hotspot").strip()
        if len(city) < 2:
            return False, "Missing or invalid city", {}
        if len(area) < 2:
            area = "Reported Hotspot"

        tonnes = float(row["tonnes"])
        if not (0.0 < tonnes <= 10000.0):
            return False, f"tonnes out of range (0..10000): {tonnes}", {}

        default_lat, default_lng = CITY_COORDS.get(city.lower(), (19.0760, 72.8777))
        lat_raw = row.get("lat")
        lng_raw = row.get("lng")
        lat = float(lat_raw) if lat_raw not in (None, "", "null") else default_lat
        lng = float(lng_raw) if lng_raw not in (None, "", "null") else default_lng

        if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
            return False, f"Invalid coordinates: ({lat}, {lng})", {}

        return True, "OK", {
            "city": city.title(),
            "area": area.title(),
            "tonnes": round(tonnes, 2),
            "lat": round(lat, 4),
            "lng": round(lng, 4),
        }
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"Pollution parse error: {exc}", {}


def read_batch_file(file_path: Path) -> List[Dict[str, Any]]:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    if suffix == ".json":
        content = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(content, list):
            return content
        if isinstance(content, dict) and isinstance(content.get("records"), list):
            return content["records"]
    raise ValueError(f"Unsupported batch format: {file_path.name}")


def run_etl(retrain: bool = False) -> Dict[str, Any]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    REJECTS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = f"ETL-{uuid.uuid4().hex[:8]}"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    conn = get_conn()
    init_etl_tables(conn)

    files = sorted(
        [p for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".json"}]
    )

    rows_read = 0
    rows_valid = 0
    rows_rejected = 0
    rows_inserted = 0
    surge_inserted = 0
    rejected_items: List[Dict[str, Any]] = []

    for file_path in files:
        batch_id = f"BATCH-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{file_path.stem}"
        records = read_batch_file(file_path)
        rows_read += len(records)

        for idx, rec in enumerate(records):
            stream = detect_stream(rec)
            if stream == "surge_observation":
                is_ok, reason, cleaned = validate_surge_row(rec)
            elif stream == "city_pollution":
                is_ok, reason, cleaned = validate_pollution_row(rec)
            else:
                is_ok, reason, cleaned = False, "Unrecognized record schema", {}

            if not is_ok:
                rows_rejected += 1
                rejected_items.append({
                    "file": file_path.name,
                    "row_index": idx,
                    "stream": stream,
                    "reason": reason,
                    "raw": rec,
                })
                continue

            rows_valid += 1
            canonical = json.dumps({"stream": stream, **cleaned}, sort_keys=True)
            rec_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

            cur = conn.cursor()
            cur.execute(
                """
                INSERT OR IGNORE INTO etl_raw_ingest (batch_id, stream_type, source_file, record_hash, raw_json, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (batch_id, stream, file_path.name, rec_hash, canonical, now_iso),
            )
            if cur.rowcount == 1:
                if stream == "surge_observation":
                    cur.execute(
                        """
                        INSERT INTO surge_observations (zone, rainfall_mm, tide_m, day_of_week, actual_plastic_kg)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            cleaned["zone"],
                            cleaned["rainfall_mm"],
                            cleaned["tide_m"],
                            cleaned["day_of_week"],
                            cleaned["actual_plastic_kg"],
                        ),
                    )
                    surge_inserted += 1
                elif stream == "city_pollution":
                    cur.execute(
                        """
                        INSERT INTO city_pollution (city, area, tonnes, lat, lng)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            cleaned["city"],
                            cleaned["area"],
                            cleaned["tonnes"],
                            cleaned["lat"],
                            cleaned["lng"],
                        ),
                    )
                rows_inserted += 1

        conn.commit()
        shutil.move(str(file_path), str(ARCHIVE_DIR / f"{batch_id}_{file_path.name}"))

    if rejected_items:
        reject_file = REJECTS_DIR / f"{run_id}_rejects.json"
        reject_file.write_text(json.dumps(rejected_items, indent=2), encoding="utf-8")

    notes = f"Files={len(files)}, valid={rows_valid}, rejected={rows_rejected}, inserted={rows_inserted}."
    conn.execute(
        """
        INSERT INTO etl_run_logs (run_id, source_pattern, rows_read, rows_valid, rows_rejected, rows_inserted, status, notes, ran_at)
        VALUES (?, ?, ?, ?, ?, ?, 'SUCCESS', ?, ?)
        """,
        (run_id, "data/raw/*.{csv,json}", rows_read, rows_valid, rows_rejected, rows_inserted, notes, now_iso),
    )
    conn.commit()
    conn.close()

    retrained = False
    if retrain and surge_inserted > 0:
        train_script = BASE_DIR / "ml" / "train.py"
        if train_script.exists():
            subprocess.run([sys.executable, str(train_script)], check=True)
            retrained = True

    summary = {
        "run_id": run_id,
        "files_processed": len(files),
        "rows_read": rows_read,
        "rows_valid": rows_valid,
        "rows_rejected": rows_rejected,
        "rows_inserted": rows_inserted,
        "surge_rows_inserted": surge_inserted,
        "retrained_model": retrained,
    }
    print(json.dumps(summary, indent=2))
    return summary


def inspect_pipeline() -> Dict[str, Any]:
    conn = get_conn()
    init_etl_tables(conn)
    runs = [dict(r) for r in conn.execute("SELECT * FROM etl_run_logs ORDER BY id DESC LIMIT 10").fetchall()]
    zone_stats = [dict(r) for r in conn.execute("SELECT * FROM vw_zone_surge_analytics").fetchall()]
    city_stats = [dict(r) for r in conn.execute("SELECT * FROM vw_city_pollution_summary").fetchall()]
    raw_count = conn.execute("SELECT COUNT(*) FROM etl_raw_ingest").fetchone()[0]
    obs_count = conn.execute("SELECT COUNT(*) FROM surge_observations").fetchone()[0]
    conn.close()

    report = {
        "raw_ingested_records": raw_count,
        "curated_surge_observations": obs_count,
        "recent_runs": runs,
        "zone_surge_analytics": zone_stats,
        "city_pollution_summary": city_stats,
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    if "--inspect" in sys.argv:
        inspect_pipeline()
    else:
        run_etl(retrain="--retrain" in sys.argv)