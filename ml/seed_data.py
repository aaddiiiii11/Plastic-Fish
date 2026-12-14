import random
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "database" / "plasticfish.db"


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    random.seed(42)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS plastic_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rainfall_mm REAL NOT NULL,
            tide_m REAL NOT NULL,
            day_of_week INTEGER NOT NULL,
            plastic_kg REAL NOT NULL
        )
    """)
    cur.execute("DELETE FROM plastic_logs")

    rows = []
    for day in range(120):
        day_of_week = day % 7
        rainfall_mm = round(max(0.0, random.gauss(18.0, 22.0)), 1)
        tide_m = round(1.4 + 0.9 * ((day % 14) / 14.0) + random.uniform(-0.15, 0.15), 2)
        weekend_bonus = 25.0 if day_of_week in (5, 6) else 0.0
        plastic_kg = round(
            85.0 + (rainfall_mm * 1.4) + (tide_m * 28.0) + weekend_bonus + random.gauss(0, 12.0),
            1,
        )
        rows.append((rainfall_mm, tide_m, day_of_week, max(20.0, plastic_kg)))

    cur.executemany(
        "INSERT INTO plastic_logs (rainfall_mm, tide_m, day_of_week, plastic_kg) VALUES (?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    print(f"Seeded {len(rows)} rows into {DB_PATH}")


if __name__ == "__main__":
    main()