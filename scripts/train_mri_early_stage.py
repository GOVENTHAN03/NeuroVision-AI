import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
import time

from medical_ai.datasets.synthetic_mri_dataset import SyntheticMRIDataset
from medical_ai.segmentation.unet_models import NativeUNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Specialized Combined Loss for Early-Stage Small Target Detection
class EarlyStageFocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2.0, smooth=1e-5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets):
        # Focal Loss component (focuses on hard/subtle small lesions)
        bce_loss = self.bce(logits, targets.float())
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_loss = (self.alpha * (1 - p_t) ** self.gamma * bce_loss).mean()
        
        # Dice Loss component (spatial overlap)
        intersection = (probs * targets).sum(dim=(2,3,4))
        union = probs.sum(dim=(2,3,4)) + targets.sum(dim=(2,3,4))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()
        
        return focal_loss + dice_loss

def train_early_stage_mri_model(epochs: int = 5, batch_size: int = 2):
    logger.info("Initializing MRI Early-Stage Disease Training Pipeline...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize specialized MRI dataset
    train_dataset = SyntheticMRIDataset(num_samples=40, spatial_dims=(64, 64, 64))
    val_dataset = SyntheticMRIDataset(num_samples=10, spatial_dims=(64, 64, 64))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize 3D UNet (Spatial Dims = 3)
    model = NativeUNet(is_3d=True, in_channels=1, out_channels=1, features=(16, 32, 64, 128, 256)).to(device)
    
    # Use specialized early-stage loss
    criterion = EarlyStageFocalDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    logger.info("Starting training loop focused on micro-lesion detection...")
    best_val_loss = float('inf')
    
    os.makedirs("weights/saved_models", exist_ok=True)
    save_path = "weights/saved_models/mri_early_stage_unet.pt"

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        dice_score = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                intersection = (preds * labels).sum()
                union = preds.sum() + labels.sum()
                dice = (2. * intersection + 1e-5) / (union + 1e-5)
                dice_score += dice.item()
                
        val_loss /= len(val_loader)
        dice_score /= len(val_loader)
        
        logger.info(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Dice (Early Stage): {dice_score:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save the specialized weights
            torch.save(model.state_dict(), save_path)
            logger.info(f"Saved new best MRI early-stage model to {save_path}")

    logger.info(f"Training completed in {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    train_early_stage_mri_model(epochs=10)
