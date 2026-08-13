"""
Seed data script for development.
Creates an initial admin doctor, a demo patient, and a mock study.
"""

import sys
import os
import argparse
from sqlalchemy.orm import Session

# Add the root project directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from backend.app.db.session import SessionLocal, init_db
from backend.app.models.doctor import Doctor
from backend.app.models.patient import Patient
from backend.app.models.study import Study
from backend.app.core.security import hash_password

def seed_db():
    print("Initializing database tables...")
    init_db()
    
    db: Session = SessionLocal()
    
    try:
        # Check if admin already exists
        admin = db.query(Doctor).filter(Doctor.email == "admin@neurovision.ai").first()
        if not admin:
            print("Creating default admin doctor...")
            admin = Doctor(
                full_name="Dr. Admin System",
                email="admin@neurovision.ai",
                hashed_password=hash_password("admin123"),
                license_number="SYS-0001",
                role="admin"
            )
            db.add(admin)
            db.commit()
            db.refresh(admin)
            print(f"Created Admin ID: {admin.id}")
            
        # Create a test patient
        patient = db.query(Patient).filter(Patient.patient_code == "DEMO-PT-001").first()
        if not patient:
            print("Creating test patient...")
            patient = Patient(patient_code="DEMO-PT-001")
            db.add(patient)
            db.commit()
            db.refresh(patient)
            print(f"Created Patient ID: {patient.id}")
            
        print("Database seeded successfully.")
        print("\nLogin credentials:")
        print("Email: admin@neurovision.ai")
        print("Password: admin123")
        
    except Exception as e:
        db.rollback()
        print(f"Error seeding database: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    seed_db()
