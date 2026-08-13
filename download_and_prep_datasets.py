"""
Dataset Downloader & Local Synthetic Generator Script for NeuroVision AI.
Downloads clinical datasets (Kaggle Brain Tumor MRI, BraTS 2023) via Kaggle API / HTTP links
and generates local 3D MRI volumes for offline model execution.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from medical_ai.datasets.synthetic_mri_dataset import SyntheticMRIDataset

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))
SYNTH_DIR = os.path.join(DATA_DIR, "synthetic_mri_volumes")

def generate_local_synthetic_dataset(num_samples=50):
    """Generate 3D synthetic MRI volumes with micro-lesions for offline training/testing."""
    print(f"[PREP] Generating {num_samples} 3D Synthetic MRI volumes in {SYNTH_DIR}...")
    os.makedirs(SYNTH_DIR, exist_ok=True)
    
    dataset = SyntheticMRIDataset(num_samples=num_samples, spatial_dims=(64, 64, 64))
    metadata_rows = []
    
    for i in range(num_samples):
        img_tensor, mask_tensor = dataset[i]
        np_img = img_tensor.squeeze(0).numpy()
        np_mask = mask_tensor.squeeze(0).numpy()
        
        file_id = f"synth_mri_{i:04d}"
        img_path = os.path.join(SYNTH_DIR, f"{file_id}_vol.pt")
        mask_path = os.path.join(SYNTH_DIR, f"{file_id}_mask.pt")
        
        torch.save(img_tensor, img_path)
        torch.save(mask_tensor, mask_path)
        
        metadata_rows.append({
            "image_id": file_id,
            "modality": "MRI",
            "file_path": img_path,
            "mask_path": mask_path,
            "diagnosis": "Glioma" if i % 3 == 0 else ("Meningioma" if i % 3 == 1 else "Normal"),
            "spatial_dims": "64x64x64",
            "lesion_volume_voxels": int(np_mask.sum())
        })
    
    df = pd.DataFrame(metadata_rows)
    csv_path = os.path.join(DATA_DIR, "synthetic_metadata.csv")
    df.to_csv(csv_path, index=False)
    print(f"[OK] Generated {num_samples} volumes! Metadata saved to: {csv_path}")

def print_dataset_download_instructions():
    """Print download commands & official URLs for clinical datasets."""
    print("\n" + "═"*70)
    print("🌐 REAL CLINICAL DATASET DOWNLOAD DIRECTORY & COMMANDS")
    print("═"*70)
    print("\n1. Kaggle Brain Tumor MRI Dataset (6,192 Scans):")
    print("   • URL: https://www.kaggle.com/datasets/susandaneshmand/mri-images")
    print("   • Command: kaggle datasets download -d susandaneshmand/mri-images --unzip -p ./data/kaggle_brain_mri")
    
    print("\n2. BraTS 2023 3D Glioma Challenge Dataset:")
    print("   • URL: https://www.synapse.org/#!Synapse:syn51156910/wiki/622351")
    print("   • Command: kaggle competitions download -c brats-2023 --unzip -p ./data/brats2023")
    
    print("\n3. ChestX-ray14 (NIH 112k Chest Radiographs):")
    print("   • URL: https://nihcc.app.box.com/v/ChestXray-NIHCC")
    
    print("\n4. RSNA Pneumonia Detection Dataset:")
    print("   • URL: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge")
    print("   • Command: kaggle competitions download -c rsna-pneumonia-detection-challenge -p ./data/rsna")
    print("═"*70 + "\n")

if __name__ == "__main__":
    generate_local_synthetic_dataset(num_samples=30)
    print_dataset_download_instructions()
