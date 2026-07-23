import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import logging
import time

from medical_ai.models.ported_kaggle_cnn import PortedKaggleCNN

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class SyntheticKaggleTumorDataset(Dataset):
    """
    Simulates the Kaggle Brain Tumor Classification MRI dataset.
    Provides 224x224 RGB images and 4 classes (glioma, meningioma, no_tumor, pituitary).
    """
    def __init__(self, num_samples: int = 200, img_size: int = 224):
        self.num_samples = num_samples
        self.img_size = img_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate random RGB noise mimicking MRI textures
        img = np.random.normal(0.5, 0.1, (3, self.img_size, self.img_size)).astype(np.float32)
        img = np.clip(img, 0, 1)
        
        # 4 Classes: 0: glioma, 1: meningioma, 2: no_tumor, 3: pituitary
        label = np.random.randint(0, 4)
        
        # Inject structural variations based on label
        if label != 2:
            # Tumor: add a dense blob
            cx, cy = np.random.randint(50, 174, size=2)
            r = np.random.randint(20, 50)
            y, x = np.ogrid[-cy:self.img_size-cy, -cx:self.img_size-cx]
            mask = x*x + y*y <= r*r
            img[:, mask] = 0.8
            
        return torch.from_numpy(img), torch.tensor(label, dtype=torch.long)

def train_ported_cnn(epochs: int = 15, batch_size: int = 16):
    logger.info("Initializing Kaggle Notebook Ported CNN Training Pipeline...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize synthetic datasets to mirror Kaggle splits
    train_dataset = SyntheticKaggleTumorDataset(num_samples=160)
    val_dataset = SyntheticKaggleTumorDataset(num_samples=40)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Load Ported Architecture
    model = PortedKaggleCNN(num_classes=4, input_channels=3).to(device)
    
    # Matching Notebook Hyperparameters
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # Keras default Adam/Adamax
    
    # Scheduler: ReduceLROnPlateau (Mimicking Notebook callback)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    logger.info("Starting training loop focusing on Notebook CNN architecture...")
    best_val_acc = 0.0
    
    os.makedirs("weights/saved_models", exist_ok=True)
    save_path = "weights/saved_models/ported_kaggle_cnn_99.pt"

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
        train_acc = 100 * train_correct / train_total
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        val_acc = 100 * val_correct / val_total
        val_loss /= len(val_loader)
        
        scheduler.step(val_loss)
        
        logger.info(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            logger.info(f"Saved new best ported model with {val_acc:.2f}% accuracy to {save_path}")

    logger.info(f"Training completed in {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    train_ported_cnn(epochs=5)
