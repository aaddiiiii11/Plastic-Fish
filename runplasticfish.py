import json
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ETL_SCRIPT = BASE_DIR / "etl" / "pipeline.py"
TRAIN_SCRIPT = BASE_DIR / "ml" / "train.py"
META_FILE = BASE_DIR / "models" / "model_meta.json"
ACCURACY_FILE = BASE_DIR / "models" / "accuracy_report.json"


def detect_uvicorn_target() -> str:
    # Adjust if your FastAPI app lives in a subfolder (e.g., app/main.py or backend/main.py)
    candidates = [
        ("main.py", "main:app"),
        ("app/main.py", "app.main:app"),
        ("backend/main.py", "backend.main:app"),
        ("src/main.py", "src.main:app"),
    ]
    for rel_path, target in candidates:
        if (BASE_DIR / rel_path).is_file():
            return target
    return "main:app"


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n=== {label} ===")
    res = subprocess.run(cmd, cwd=str(BASE_DIR), text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {res.returncode}")


def open_browser_when_ready(url: str, delay_sec: float = 1.8) -> None:
    time.sleep(delay_sec)
    print(f"\nOpening browser at: {url}")
    webbrowser.open(url)


def main() -> None:
    retrain = "--no-retrain" not in sys.argv
    port = "8000"
    for arg in sys.argv[1:]:
        if arg.startswith("--port="):
            port = arg.split("=", 1)[1].strip() or "8000"

    # 1. Run ETL pipeline (ingests data/raw/*.{csv,json}, updates SQLite tables & views)
    if ETL_SCRIPT.exists():
        run_step("Running ETL Pipeline", [sys.executable, str(ETL_SCRIPT)])

    # 2. Train & run accuracy test if requested (or if model.joblib doesn't exist yet)
    model_joblib = BASE_DIR / "models" / "model.joblib"
    if TRAIN_SCRIPT.exists() and (retrain or not model_joblib.exists()):
        run_step("Training ML Model & Running Accuracy Test", [sys.executable, str(TRAIN_SCRIPT)])

    if META_FILE.exists():
        print("\n--- Latest Model Summary (model_meta.json) ---")
        print(META_FILE.read_text(encoding="utf-8"))

    if ACCURACY_FILE.exists():
        acc = json.loads(ACCURACY_FILE.read_text(encoding="utf-8"))
        reg = acc.get("regression_metrics", {})
        clf = acc.get("surge_alert_classification_test", {})
        print("--- Accuracy Test Snapshot ---")
        print(
            f"Test MAE: {reg.get('test_mae_kg')} kg | Test RMSE: {reg.get('test_rmse_kg')} kg | "
            f"Test R²: {reg.get('test_r2')} | Tier Accuracy: {clf.get('tier_accuracy_pct')}%"
        )

    # 3. Launch FastAPI server and open index.html in browser
    app_target = detect_uvicorn_target()
    app_url = f"http://127.0.0.1:{port}/index.html"
    threading.Thread(target=open_browser_when_ready, args=(app_url,), daemon=True).start()

    print(f"\nStarting FastAPI ({app_target}) on port {port}...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            app_target,
            "--host",
            "127.0.0.1",
            "--port",
            port,
            "--reload",
        ],
        cwd=str(BASE_DIR),
    )


if __name__ == "__main__":
    main()