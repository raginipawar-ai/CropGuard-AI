
"""
CropGuard AI - Prediction History Manager
Stores and retrieves farmer activity using SQLite.
"""

import sqlite3
import json
from pathlib import Path
from datetime import datetime


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "cropguard_history.db"


def get_connection():
    """Create database connection."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    return sqlite3.connect(DATABASE_PATH)


def initialize_database():
    """Create history table if it does not exist."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                module TEXT NOT NULL,
                input_data TEXT,
                result TEXT NOT NULL,
                confidence REAL,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

    finally:
        connection.close()


def save_history(module, input_data, result, confidence=None):
    """Save a prediction or weather report."""

    initialize_database()

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO prediction_history
            (module, input_data, result, confidence, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            module,
            json.dumps(input_data),
            str(result),
            confidence,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        connection.commit()

        print("History saved successfully!")

    finally:
        connection.close()


def get_history(limit=20):
    """Retrieve recent history records."""

    initialize_database()

    connection = get_connection()

    try:
        connection.row_factory = sqlite3.Row
        cursor = connection.cursor()

        cursor.execute("""
            SELECT * FROM prediction_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

        records = [dict(row) for row in cursor.fetchall()]

        for record in records:
            record["input_data"] = json.loads(
                record["input_data"] or "{}"
            )

        return records

    finally:
        connection.close()


if __name__ == "__main__":

    initialize_database()

    print("=" * 45)
    print("CROPGUARD AI - PREDICTION HISTORY")
    print("=" * 45)

    print("Database initialized successfully!")

    history = get_history()

    if history:
        for item in history:
            print(f"\nID: {item['id']}")
            print(f"Module: {item['module']}")
            print(f"Result: {item['result']}")
            print(f"Date: {item['created_at']}")
    else:
        print("\nNo history records found yet.")

    print("\nHistory module is ready!")
