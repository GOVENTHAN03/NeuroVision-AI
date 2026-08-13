-- NeuroVision AI — Reference Database Schema
-- SQLite-compatible DDL (maps cleanly to PostgreSQL)
-- 
-- Tables: doctors, patients, studies, ai_analyses, doctor_reviews, reports, audit_logs

CREATE TABLE IF NOT EXISTS doctors (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name       TEXT NOT NULL,
    email           TEXT UNIQUE NOT NULL,
    hashed_password TEXT NOT NULL,
    license_number  TEXT,
    role            TEXT NOT NULL DEFAULT 'doctor',   -- 'doctor' | 'admin'
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS patients (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_code TEXT UNIQUE NOT NULL,   -- pseudonymous ID, not a real name
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS studies (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   INTEGER NOT NULL REFERENCES patients(id),
    doctor_id    INTEGER NOT NULL REFERENCES doctors(id),
    image_path   TEXT NOT NULL,
    modality     TEXT NOT NULL DEFAULT 'MRI',  -- 'MRI' | 'CT' | 'XR'
    status       TEXT NOT NULL DEFAULT 'uploaded',
                 -- 'uploaded' | 'processing' | 'analyzed' | 'reviewed' | 'finalized'
    upload_date  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ai_analyses (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    study_id           INTEGER NOT NULL REFERENCES studies(id),
    model_name         TEXT NOT NULL,          -- e.g. 'efficientnet_b0'
    model_version      TEXT NOT NULL,          -- checkpoint hash/tag
    predicted_class    TEXT NOT NULL,          -- glioma | meningioma | pituitary | normal
    confidence_score   REAL NOT NULL,
    confidence_tier    TEXT NOT NULL,          -- high | medium | low | inconclusive
    raw_probabilities  TEXT NOT NULL,          -- JSON: {"glioma":0.02,...}
    gradcam_path       TEXT,
    inference_time_ms  REAL,
    created_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS doctor_reviews (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    study_id        INTEGER NOT NULL REFERENCES studies(id),
    doctor_id       INTEGER NOT NULL REFERENCES doctors(id),
    edited_finding  TEXT,           -- doctor's corrected finding, if different from AI
    doctor_notes    TEXT,
    final_diagnosis TEXT,           -- only the doctor's word goes here
    approved_at     TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reports (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    study_id     INTEGER NOT NULL REFERENCES studies(id),
    pdf_path     TEXT,
    is_final     BOOLEAN NOT NULL DEFAULT 0,
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id    INTEGER NOT NULL,
    action      TEXT NOT NULL,        -- 'study.upload' | 'analysis.run' | 'report.approve' | ...
    entity_type TEXT NOT NULL,
    entity_id   INTEGER NOT NULL,
    details     TEXT,                 -- Optional JSON with additional context
    timestamp   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_studies_patient ON studies(patient_id);
CREATE INDEX IF NOT EXISTS idx_studies_doctor ON studies(doctor_id);
CREATE INDEX IF NOT EXISTS idx_studies_status ON studies(status);
CREATE INDEX IF NOT EXISTS idx_analyses_study ON ai_analyses(study_id);
CREATE INDEX IF NOT EXISTS idx_reviews_study ON doctor_reviews(study_id);
CREATE INDEX IF NOT EXISTS idx_reports_study ON reports(study_id);
CREATE INDEX IF NOT EXISTS idx_audit_actor ON audit_logs(actor_id);
CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_logs(entity_type, entity_id);
