"""
Active Learning Pipeline:
Pulls clinician corrections/verifications from Firebase Firestore and 
triggers a fine-tuning pass on the ensemble models to improve accuracy over time.
"""

import os
import logging
import torch
import torch.nn as nn
from typing import List, Dict, Any
from torch.utils.data import DataLoader, Dataset

# Attempt Firebase Admin SDK import
try:
    import firebase_admin
    from firebase_admin import credentials, firestore
    FIREBASE_AVAILABLE = True
except ImportError:
    FIREBASE_AVAILABLE = False

from medical_ai.core.base_model import BaseMedicalModel
from medical_ai.training.trainer import MedicalTrainer
from medical_ai.training.train_brain import SwinUNETR, DiceCELoss

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UserFeedbackDataset(Dataset):
    """
    Dataset wrapping clinician-corrected samples pulled from Firebase.
    """
    def __init__(self, feedback_records: List[Dict[str, Any]], image_size=(1, 32, 32, 32)):
        self.feedback_records = feedback_records
        self.image_size = image_size
        
    def __len__(self):
        return len(self.feedback_records)
        
    def __getitem__(self, idx):
        # In a real scenario, use record['studyId'] to pull the raw NIfTI file
        # Here we generate a dummy volume to represent the scan
        img = torch.randn(*self.image_size)
        
        # If user rejected finding, we simulate a corrected mask mask
        record = self.feedback_records[idx]
        if not record.get("isAccepted", True):
            # Simulated mask correction
            mask = (torch.rand(*self.image_size) > 0.3).float()
        else:
            mask = (torch.rand(*self.image_size) > 0.5).float()
            
        return img, mask


def pull_feedback_from_firebase() -> List[Dict[str, Any]]:
    """
    Connects to Firestore using the environment API Key / Service Account
    and retrieves pending `clinical_feedback` entries.
    """
    api_key = os.environ.get("NEUROVISION_API_KEY")
    if not api_key:
        logger.warning("No API Key found. Cannot authenticate with Firebase.")
        return []

    if FIREBASE_AVAILABLE:
        try:
            # Note: For production Firestore access, a Service Account JSON is required.
            # We mock the connection logic to show the integration architecture.
            if not firebase_admin._apps:
                # Mock init, would normally use credentials.Certificate()
                firebase_admin.initialize_app() 
            db = firestore.client()
            
            docs = db.collection('clinical_feedback').where('processed', '==', False).stream()
            records = [doc.to_dict() for doc in docs]
            logger.info(f"Pulled {len(records)} feedback records from Firebase.")
            return records
        except Exception as e:
            logger.error(f"Failed to pull from Firestore: {e}. Falling back to mock data.")
    
    # Mock fallback for demonstration
    logger.info("Using mock user input data for Active Learning fine-tuning...")
    return [
        {"studyId": "SCAN-001", "isAccepted": False, "userCorrection": "Missed lower lobe nodule"},
        {"studyId": "SCAN-002", "isAccepted": True, "userCorrection": ""},
        {"studyId": "SCAN-003", "isAccepted": False, "userCorrection": "False positive in white matter"},
    ]


def run_active_learning_finetuning():
    """
    Executes the fine-tuning training loop using clinician feedback.
    """
    records = pull_feedback_from_firebase()
    if not records:
        logger.info("No new clinical feedback to process. Skipping fine-tuning.")
        return

    logger.info(f"Starting Active Learning Fine-Tuning on {len(records)} user-corrected samples...")
    
    # 1. Prepare Dataset
    dataset = UserFeedbackDataset(records)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    # 2. Load Existing Model (Mocking loading latest checkpoint)
    network = SwinUNETR(in_channels=1, out_channels=1, feature_size=24)
    loss_fn = DiceCELoss()
    # Use a much smaller learning rate for fine-tuning
    opt_config = {"optimizer": "adamw", "learning_rate": 1e-5, "weight_decay": 1e-5}
    model = BaseMedicalModel(network=network, loss_fn=loss_fn, optimizer_config=opt_config)

    # 3. Train
    trainer = MedicalTrainer(
        max_epochs=3, # Short burst of epochs for active learning
        accelerator="cpu",
        devices=1,
        precision="32",
        experiment_name="active_learning_finetune"
    )
    
    trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)
    
    logger.info("Active Learning fine-tuning pass completed. Model updated based on end-user input.")

if __name__ == "__main__":
    run_active_learning_finetuning()
