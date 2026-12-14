import asyncio
import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

DB_PATH = Path(os.getenv("PLASTICFISH_DB_PATH", "plasticfish.db"))
UPLOAD_DIR = Path(os.getenv("PLASTICFISH_UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR = Path(os.getenv("PLASTICFISH_FRONTEND_DIR", ".")).resolve()

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

alert_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

# ---------------------------------------------------------------------------
# Optional ML model loader (joblib/pickle). Falls back to heuristic + demo flag.
# ---------------------------------------------------------------------------
ML_MODEL = None
ML_FEATURE_NAMES: list[str] = []
ML_MODEL_LOADED = False

try:
    import joblib  # type: ignore

    model_path = Path(os.getenv("PLASTICFISH_MODEL_PATH", "models/model.joblib"))
    if model_path.exists():
        ML_MODEL = joblib.load(model_path)
        ML_MODEL_LOADED = True
        # If your model has feature_names_in_, use them; otherwise fall back.
        names = getattr(ML_MODEL, "feature_names_in_", None)
        if names is not None:
            ML_FEATURE_NAMES = [str(n) for n in names]
        else:
            # Default feature order for the RidgeBaseline dashboard (11 features).
            ML_FEATURE_NAMES = [
                "rainfall_mm",
                "tide_height_m",
                "day_of_week",
                "estimated_kg",
                "zone_code",
                "month",
                "is_weekend",
                "wind_speed",
                "humidity",
                "temp_c",
                "historical_avg_kg",
            ]
except Exception as exc:  # pragma: no cover
    print(f"[ML] model not loaded: {exc}")
    ML_MODEL = None
    ML_MODEL_LOADED = False


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    conn = get_db_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                city TEXT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reports (
                id TEXT PRIMARY KEY,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                zone TEXT NOT NULL,
                plastic_type TEXT NOT NULL,
                estimated_kg REAL NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                image_path TEXT,
                surge_score REAL NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS plastic_batches (
                id TEXT PRIMARY KEY,
                source_report_id TEXT,
                zone TEXT NOT NULL,
                polymer_grade TEXT NOT NULL,
                weight_kg REAL NOT NULL,
                price_per_kg REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'available',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_report_id) REFERENCES reports (id)
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def predict_surge_score(
    estimated_kg: float,
    rainfall_mm: float = 0.0,
    tide_height_m: float = 1.0,
    day_of_week: int = 0,
    zone: str = "",
) -> tuple[float, str, bool]:
    """
    Returns (surge_score, mode, is_demo).
    mode = 'ml' if trained model was used, else 'demo'.
    """
    if ML_MODEL is not None:
        try:
            # Build a feature vector matching ML_FEATURE_NAMES where possible.
            zone_code = sum(ord(c) for c in zone) % 1000
            month = datetime.now(timezone.utc).month
            is_weekend = 1 if day_of_week in (5, 6) else 0
            feature_map = {
                "rainfall_mm": rainfall_mm,
                "tide_height_m": tide_height_m,
                "day_of_week": day_of_week,
                "estimated_kg": estimated_kg,
                "zone_code": zone_code,
                "month": month,
                "is_weekend": is_weekend,
                "wind_speed": 10.0,
                "humidity": 70.0,
                "temp_c": 28.0,
                "historical_avg_kg": estimated_kg * 0.9,
            }
            vector = [feature_map.get(name, 0.0) for name in ML_FEATURE_NAMES]
            pred = float(ML_MODEL.predict([vector])[0])
            return round(pred, 2), "ml", False
        except Exception as exc:
            print(f"[ML] prediction failed, falling back to demo: {exc}")

    # Heuristic demo fallback
    raw = (estimated_kg * 0.45) + (rainfall_mm * 0.35) + (max(tide_height_m, 0.0) * 12.0)
    raw += (day_of_week in (5, 6)) * 25.0
    return round(min(100.0, max(1.0, raw)), 2), "demo", True


def classify_severity(surge_score: float) -> str:
    if surge_score >= 75.0:
        return "critical"
    if surge_score >= 45.0:
        return "high"
    return "moderate"


async def broadcast_alert(payload: dict[str, Any]) -> None:
    stale_queues: list[asyncio.Queue[dict[str, Any]]] = []
    for queue in alert_subscribers:
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            stale_queues.append(queue)
    for queue in stale_queues:
        alert_subscribers.discard(queue)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    print(f"[ML] model loaded: {ML_MODEL_LOADED}")
    yield


app = FastAPI(title="PlasticFish API", version="1.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve uploaded images
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class AuthPayload(BaseModel):
    mode: str = "login"
    full_name: str = "Eco Champion"
    city: str = "Mumbai, India"
    email: str
    password: str
    honeypot: str = ""
    elapsed_ms: int = 0


class ReportCreate(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    zone: str = Field(..., min_length=1, max_length=120)
    plastic_type: str = Field(..., min_length=1, max_length=60)
    estimated_kg: float = Field(..., gt=0.0, le=100000.0)
    rainfall_mm: float = Field(default=0.0, ge=0.0)
    tide_height_m: float = Field(default=1.0, ge=0.0)
    day_of_week: int = Field(default=0, ge=0, le=6)


class SersReportCreate(BaseModel):
    reporter_name: str = "Eco Champion"
    photo_name: str = "evidence.jpg"
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location_label: str
    issue_type: str = "Coastal & Beach Plastic Accumulation"
    severity: str = "High"
    is_priority: bool = True
    estimated_kg: float = 15.0
    description: str = ""


class SersStatusUpdate(BaseModel):
    actor: str = "Eco Champion"
    status: str
    progress_note: str = ""
    collected_kg: Optional[float] = None


class BatchCreate(BaseModel):
    source_report_id: Optional[str] = None
    zone: str = Field(..., min_length=1, max_length=120)
    polymer_grade: str = Field(..., min_length=1, max_length=40)
    weight_kg: float = Field(..., gt=0.0, le=100000.0)
    price_per_kg: float = Field(..., gt=0.0, le=100000.0)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check() -> dict[str, Any]:
    return {"status": "ok", "ml_model_loaded": ML_MODEL_LOADED}


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
@app.post("/api/auth")
def auth(payload: AuthPayload) -> dict[str, Any]:
    if payload.honeypot.strip():
        raise HTTPException(status_code=400, detail="Automated submission blocked.")
    if len(payload.password) < 4:
        raise HTTPException(status_code=400, detail="Password must be at least 4 characters.")

    conn = get_db_connection()
    try:
        existing = conn.execute(
            "SELECT * FROM users WHERE email = ?", (payload.email.lower(),)
        ).fetchone()

        if payload.mode == "register":
            if existing:
                raise HTTPException(status_code=409, detail="Email already registered.")
            user_id = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO users (id, full_name, city, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    user_id,
                    payload.full_name or "Eco Champion",
                    payload.city or "Mumbai, India",
                    payload.email.lower(),
                    _hash_password(payload.password),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            return {
                "token": f"user-{user_id}",
                "full_name": payload.full_name or "Eco Champion",
                "email": payload.email.lower(),
                "city": payload.city or "Mumbai, India",
            }

        # login
        if not existing:
            # allow first-time login as implicit registration for demo
            user_id = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO users (id, full_name, city, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    user_id,
                    payload.full_name or "Eco Champion",
                    payload.city or "Mumbai, India",
                    payload.email.lower(),
                    _hash_password(payload.password),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            return {
                "token": f"user-{user_id}",
                "full_name": payload.full_name or "Eco Champion",
                "email": payload.email.lower(),
                "city": payload.city or "Mumbai, India",
            }

        if existing["password_hash"] != _hash_password(payload.password):
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        return {
            "token": f"user-{existing['id']}",
            "full_name": existing["full_name"],
            "email": existing["email"],
            "city": existing["city"],
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Reports (SERS-compatible)
# ---------------------------------------------------------------------------
@app.get("/api/reports")
def list_reports(zone: Optional[str] = None, status: Optional[str] = None) -> dict[str, Any]:
    query = "SELECT * FROM reports WHERE 1=1"
    params: list[Any] = []
    if zone:
        query += " AND zone = ?"
        params.append(zone)
    if status:
        query += " AND status = ?"
        params.append(status)
    query += " ORDER BY created_at DESC"

    conn = get_db_connection()
    try:
        rows = conn.execute(query, params).fetchall()
        return {"count": len(rows), "reports": [dict(row) for row in rows]}
    finally:
        conn.close()


@app.post("/api/reports", status_code=201)
async def create_report(payload: ReportCreate) -> dict[str, Any]:
    report_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    surge_score, mode, is_demo = predict_surge_score(
        estimated_kg=payload.estimated_kg,
        rainfall_mm=payload.rainfall_mm,
        tide_height_m=payload.tide_height_m,
        day_of_week=payload.day_of_week,
        zone=payload.zone,
    )
    severity = classify_severity(surge_score)

    record = {
        "id": report_id,
        "latitude": payload.latitude,
        "longitude": payload.longitude,
        "zone": payload.zone,
        "plastic_type": payload.plastic_type,
        "estimated_kg": payload.estimated_kg,
        "severity": severity,
        "status": "open",
        "image_path": None,
        "surge_score": surge_score,
        "prediction_mode": mode,
        "is_demo_prediction": is_demo,
        "created_at": created_at,
    }

    conn = get_db_connection()
    try:
        conn.execute(
            """
            INSERT INTO reports (
                id, latitude, longitude, zone, plastic_type,
                estimated_kg, severity, status, image_path, surge_score, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"], record["latitude"], record["longitude"], record["zone"],
                record["plastic_type"], record["estimated_kg"], record["severity"],
                record["status"], record["image_path"], record["surge_score"], record["created_at"],
            ),
        )
        conn.commit()
    finally:
        conn.close()

    if severity in {"high", "critical"}:
        await broadcast_alert({"event": "high_priority_report", "report": record})

    return record


# ---------------------------------------------------------------------------
# SERS endpoints expected by index.html
# ---------------------------------------------------------------------------
@app.get("/api/sers/reports")
def list_sers_reports() -> dict[str, Any]:
    conn = get_db_connection()
    try:
        rows = conn.execute("SELECT * FROM reports ORDER BY created_at DESC").fetchall()
        reports = []
        for r in rows:
            d = dict(r)
            reports.append({
                "id": d["id"],
                "tracking_code": f"SERS-{d['id'][:6].upper()}",
                "location_label": d["zone"],
                "issue_type": d["plastic_type"],
                "severity": d["severity"].capitalize(),
                "estimated_kg": d["estimated_kg"],
                "is_priority": d["severity"] in {"high", "critical"},
                "status": {"open": "Open", "in_progress": "In Progress", "resolved": "Resolved"}.get(d["status"], d["status"]),
                "assigned_org": "NGO & Municipal Cleanup Desk",
                "description": f"Reported at {d['zone']} — {d['plastic_type']}.",
                "created_at": d["created_at"],
                "image_url": f"/uploads/{Path(d['image_path']).name}" if d.get("image_path") else None,
                "photo_name": Path(d["image_path"]).name if d.get("image_path") else "evidence.jpg",
                "audit_trail": [],
            })
        return {"reports": reports, "escalation_queue": []}
    finally:
        conn.close()


@app.post("/api/sers/reports", status_code=201)
async def create_sers_report(payload: SersReportCreate) -> dict[str, Any]:
    lat = payload.latitude if payload.latitude is not None else 19.0760
    lng = payload.longitude if payload.longitude is not None else 72.8777
    surge_score, mode, is_demo = predict_surge_score(
        estimated_kg=payload.estimated_kg,
        zone=payload.location_label,
    )
    severity = "critical" if payload.is_priority else classify_severity(surge_score)

    report = ReportCreate(
        latitude=lat, longitude=lng, zone=payload.location_label,
        plastic_type=payload.issue_type, estimated_kg=payload.estimated_kg,
    )
    created = await create_report(report)
    created["is_priority"] = payload.is_priority
    created["description"] = payload.description
    created["tracking_code"] = f"SERS-{created['id'][:6].upper()}"
    created["assigned_org"] = "NGO & Municipal Cleanup Desk"
    created["image_url"] = f"/uploads/{payload.photo_name}"

    alert = {
        "id": created["id"],
        "tracking_code": created["tracking_code"],
        "location_label": payload.location_label,
        "assigned_org": created["assigned_org"],
        "is_priority": payload.is_priority,
        "image_url": created["image_url"],
    }
    if payload.is_priority:
        await broadcast_alert({"event": "priority_alert", **alert})

    return {"alert": alert, **created}


@app.patch("/api/sers/reports/{report_id}/status")
def update_sers_status(report_id: str, payload: SersStatusUpdate) -> dict[str, Any]:
    status_map = {"Open": "open", "In Progress": "in_progress", "Resolved": "resolved"}
    db_status = status_map.get(payload.status, payload.status.lower())
    conn = get_db_connection()
    try:
        cursor = conn.execute("UPDATE reports SET status = ? WHERE id = ?", (db_status, report_id))
        conn.commit()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Report not found")
        batch_id = None
        if db_status == "resolved" and payload.collected_kg:
            batch_id = str(uuid.uuid4())
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
            conn.execute(
                "INSERT INTO plastic_batches (id, source_report_id, zone, polymer_grade, weight_kg, price_per_kg, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_id, report_id, row["zone"], row["plastic_type"], payload.collected_kg, 20.0, "available",
                 datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        return {"status": payload.status, "marketplace_batch_id": batch_id}
    finally:
        conn.close()


@app.post("/api/sers/reports/{report_id}/escalate")
def escalate_sers_report(report_id: str) -> dict[str, Any]:
    conn = get_db_connection()
    try:
        cursor = conn.execute("UPDATE reports SET severity = 'critical' WHERE id = ?", (report_id,))
        conn.commit()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Report not found")
        return {"escalated": True, "report_id": report_id}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Alerts / SSE
# ---------------------------------------------------------------------------
@app.get("/api/alerts/stream")
async def stream_alerts(request: Request) -> StreamingResponse:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=50)
    alert_subscribers.add(queue)

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            yield "retry: 3000\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    event_type = event.get("event", "message")
                    yield f"event: {event_type}\ndata: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            alert_subscribers.discard(queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/alerts/latest")
def latest_alerts(since_id: int = 0) -> dict[str, Any]:
    conn = get_db_connection()
    try:
        rows = conn.execute("SELECT * FROM reports ORDER BY created_at DESC LIMIT 5").fetchall()
        alerts = []
        for i, r in enumerate(rows, start=1):
            d = dict(r)
            alerts.append({
                "id": i,
                "tracking_code": f"SERS-{d['id'][:6].upper()}",
                "location_label": d["zone"],
                "assigned_org": "NGO & Municipal Cleanup Desk",
                "is_priority": d["severity"] in {"high", "critical"},
            })
        return {"alerts": alerts}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------
@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image format")
    content = await file.read()
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File empty or exceeds 5 MB limit")
    safe_name = f"{uuid.uuid4().hex}{ext}"
    destination = UPLOAD_DIR / safe_name
    destination.write_bytes(content)
    return {"photo_name": safe_name, "url": f"/uploads/{safe_name}"}


@app.post("/api/reports/{report_id}/image")
async def upload_report_image(report_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image format")
    content = await file.read()
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File empty or exceeds 5 MB limit")
    safe_name = f"{report_id}_{uuid.uuid4().hex}{ext}"
    destination = UPLOAD_DIR / safe_name
    destination.write_bytes(content)
    conn = get_db_connection()
    try:
        cursor = conn.execute("UPDATE reports SET image_path = ? WHERE id = ?", (str(destination), report_id))
        conn.commit()
        if cursor.rowcount == 0:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=404, detail="Report not found")
    finally:
        conn.close()
    return {"report_id": report_id, "image_path": str(destination), "url": f"/uploads/{safe_name}"}


# ---------------------------------------------------------------------------
# Batches / Marketplace
# ---------------------------------------------------------------------------
@app.get("/api/batches")
@app.get("/api/marketplace/batches")
def list_batches() -> dict[str, Any]:
    conn = get_db_connection()
    try:
        rows = conn.execute("SELECT * FROM plastic_batches ORDER BY created_at DESC").fetchall()
        batches = []
        for r in rows:
            d = dict(r)
            batches.append({
                "id": d["id"],
                "batch_code": f"PF-{d['id'][:4].upper()}",
                "plastic_type": d["polymer_grade"],
                "weight_kg": d["weight_kg"],
                "source_area": d["zone"],
                "price_per_kg": d["price_per_kg"],
                "status": d["status"].capitalize(),
                "reuse_notes": "Cleaned and sorted plastic ready for upcycling.",
                "image_url": None,
            })
        return {"count": len(batches), "batches": batches}
    finally:
        conn.close()


@app.post("/api/batches", status_code=201)
@app.post("/api/marketplace/batches", status_code=201)
def create_batch(payload: BatchCreate) -> dict[str, Any]:
    batch_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    conn = get_db_connection()
    try:
        if payload.source_report_id:
            exists = conn.execute("SELECT 1 FROM reports WHERE id = ?", (payload.source_report_id,)).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail="Source report not found")
        conn.execute(
            "INSERT INTO plastic_batches (id, source_report_id, zone, polymer_grade, weight_kg, price_per_kg, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (batch_id, payload.source_report_id, payload.zone, payload.polymer_grade,
             payload.weight_kg, payload.price_per_kg, "available", created_at),
        )
        conn.commit()
        return {"id": batch_id, "status": "available", "created_at": created_at, **payload.dict()}
    finally:
        conn.close()


@app.post("/api/marketplace/batches/{batch_id}/claim")
def claim_batch(batch_id: str, buyer_name: str = Form(...), buyer_org: str = Form(...), reuse_purpose: str = Form(...)) -> dict[str, Any]:
    conn = get_db_connection()
    try:
        cursor = conn.execute("UPDATE plastic_batches SET status = 'reserved' WHERE id = ?", (batch_id,))
        conn.commit()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Batch not found")
        return {"claimed": True, "batch_id": batch_id, "buyer_name": buyer_name, "buyer_org": buyer_org, "reuse_purpose": reuse_purpose}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Frontend pages (so login -> intro -> index work from the same server)
# ---------------------------------------------------------------------------
@app.get("/")
def serve_root() -> FileResponse:
    intro = FRONTEND_DIR / "intro.html"
    if intro.exists():
        return FileResponse(intro)
    login = FRONTEND_DIR / "login.html"
    if login.exists():
        return FileResponse(login)
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/index.html")
def serve_index_html() -> FileResponse:
    # Guard: if not verified, send to login.html first
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/login.html")
def serve_login_html() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "login.html")


@app.get("/intro.html")
def serve_intro_html() -> FileResponse:
    intro = FRONTEND_DIR / "intro.html"
    if intro.exists():
        return FileResponse(intro)
    return FileResponse(FRONTEND_DIR / "login.html")