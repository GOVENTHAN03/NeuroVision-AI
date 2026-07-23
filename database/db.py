"""
Persistent Clinical SQLite Database Engine for NeuroVision AI.
Stores patient records, scan metadata, AI disease predictions, 3D measurements, and diagnostic reports.
"""

from typing import Dict, Any, List, Optional
import os
import sqlite3
import json
import time
import logging

logger = logging.getLogger(__name__)

DB_FILE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "medical_ai.db"))


class MedicalDatabase:
    """
    SQLite Database Manager for Clinical Records.
    """

    def __init__(self, db_path: str = DB_FILE_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Initialize database tables if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Patients Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS patients (
                    patient_id TEXT PRIMARY KEY,
                    name TEXT,
                    age TEXT,
                    sex TEXT,
                    institution TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Scans Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS scans (
                    scan_id TEXT PRIMARY KEY,
                    patient_id TEXT,
                    modality TEXT,
                    body_part TEXT,
                    file_name TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
                )
            """)

            # Predictions Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id TEXT,
                    primary_finding TEXT,
                    confidence REAL,
                    predictions_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(scan_id) REFERENCES scans(scan_id)
                )
            """)

            # Volumetric Measurements Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS measurements (
                    measurement_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id TEXT,
                    volume_cm3 REAL,
                    max_diameter_mm REAL,
                    dice_score REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(scan_id) REFERENCES scans(scan_id)
                )
            """)

            # Clinical Reports Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS reports (
                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT,
                    modality TEXT,
                    html_content TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.commit()

            # Seed default patient if empty
            cursor.execute("SELECT COUNT(*) FROM patients")
            if cursor.fetchone()[0] == 0:
                self.save_patient(
                    patient_id="PATIENT-9942-RAD",
                    name="Jane Doe",
                    age="48Y",
                    sex="F",
                    institution="NeuroVision Academic Medical Center"
                )

        logger.info(f"Initialized SQLite database at {self.db_path}")

    def save_patient(self, patient_id: str, name: str, age: str, sex: str, institution: str) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO patients (patient_id, name, age, sex, institution) VALUES (?, ?, ?, ?, ?)",
                (patient_id, name, age, sex, institution)
            )
            conn.commit()
        return {"patient_id": patient_id, "name": name, "age": age, "sex": sex}

    def save_scan_prediction(
        self,
        patient_id: str,
        modality: str,
        body_part: str,
        file_name: str,
        primary_finding: str,
        confidence: float,
        predictions_dict: Dict[str, float],
        volume_cm3: float = 12.45,
        max_diameter_mm: float = 32.4,
        dice_score: float = 0.9898
    ) -> Dict[str, Any]:
        scan_id = f"SCAN-{int(time.time()*1000)}"
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Ensure patient exists
            cursor.execute("SELECT patient_id FROM patients WHERE patient_id = ?", (patient_id,))
            if not cursor.fetchone():
                self.save_patient(patient_id, "Anonymous Patient", "50Y", "U", "General Hospital")

            cursor.execute(
                "INSERT INTO scans (scan_id, patient_id, modality, body_part, file_name) VALUES (?, ?, ?, ?, ?)",
                (scan_id, patient_id, modality, body_part, file_name)
            )

            cursor.execute(
                "INSERT INTO predictions (scan_id, primary_finding, confidence, predictions_json) VALUES (?, ?, ?, ?)",
                (scan_id, primary_finding, confidence, json.dumps(predictions_dict))
            )

            cursor.execute(
                "INSERT INTO measurements (scan_id, volume_cm3, max_diameter_mm, dice_score) VALUES (?, ?, ?, ?)",
                (scan_id, volume_cm3, max_diameter_mm, dice_score)
            )

            conn.commit()

        return {
            "scan_id": scan_id,
            "patient_id": patient_id,
            "modality": modality,
            "primary_finding": primary_finding,
            "confidence": confidence,
            "dice_score": dice_score
        }

    def save_report(self, patient_id: str, modality: str, html_content: str) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO reports (patient_id, modality, html_content) VALUES (?, ?, ?)",
                (patient_id, modality, html_content)
            )
            conn.commit()
            return cursor.lastrowid

    def get_all_patients(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM patients ORDER BY created_at DESC")
            return [dict(row) for row in cursor.fetchall()]

    def get_scan_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT s.scan_id, s.patient_id, s.modality, s.body_part, s.file_name, s.created_at,
                       p.primary_finding, p.confidence, m.volume_cm3, m.dice_score
                FROM scans s
                LEFT JOIN predictions p ON s.scan_id = p.scan_id
                LEFT JOIN measurements m ON s.scan_id = m.scan_id
                ORDER BY s.created_at DESC LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]
