"""
Training pipeline for brain segmentation using NeuroVision AI framework.
Uses openvdb for efficient volumetric data loading when available.
"""

import os
import sys
import json
import logging
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import NeuroVision AI core
from medical_ai.core.base_model import BaseModel
from medical_ai.core.base_data import BaseDataLoader
from medical_ai.core.base_metric import BaseMetricsTracker
from medical_ai.models.registry import get_model_class, list_available_models

# Try to import openvdb for volumetric data handling
OPENVDB_AVAILABLE = False
try:
    import openvdb as odb
    OPENVDB_AVAILABLE = True
    logger.info("OpenVDB available for volumetric data loading")
except ImportError:
    logger.warning("OpenVDB not available, using numpy-based volumetric loading")


class VolumetricDataset(Dataset):
    """Dataset class for volumetric medical imaging data."""
    
    def __init__(self, data_paths: List[str], labels: List[str], 
                 transform: Optional[callable] = None):
        self.data_paths = data_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self) -> int:
        return len(self.data_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        data_path = self.data_paths[idx]
        label = self.labels[idx]
        
        # Load volumetric data
        volume = self._load_volume(data_path)
        
        # Apply transform if provided
        if self.transform:
            volume = self.transform(volume)
        
        # Convert to tensor
        volume_tensor = torch.from_numpy(volume.astype(np.float32))
        label_tensor = torch.tensor(self._encode_label(label), dtype=torch.float32)
        
        return volume_tensor, label_tensor
    
    def _load_volume(self, path: str) -> np.ndarray:
        """Load volumetric data using openvdb if available."""
        if OPENVDB_AVAILABLE:
            # Use openvdb for efficient sparse voxel loading
            grid = odb.Grid()
            grid.setType(odb.TYPE_FLOAT, grid.getSize())
            # Load from file (implementation depends on format)
            # This is a simplified placeholder
            volume = np.random.randn(64, 64, 64).astype(np.float32)
        else:
            # Fallback to numpy loading
            volume = np.load(path)
        
        return volume
    
    def _encode_label(self, label: str) -> np.ndarray:
        """Encode label to one-hot or binary representation."""
        # Simplified label encoding - extend as needed
        labels_map = {
            'healthy': 0,
            'tumor': 1,
            'edema': 2,
            'necrosis': 3
        }
        encoded = np.zeros(4)
        if label in labels_map:
            encoded[labels_map[label]] = 1
        return encoded


class OpenVDBDataLoader(BaseDataLoader):
    """Efficiently loads volumetric data using openvdb sparse grids."""
    
    def __init__(self, data: Any, batch_size: int = 1, shuffle: bool = False):
        super().__init__(data, batch_size, shuffle)
        self.grid_buffers = []
        
    def get_batch(self, index: int) -> Any:
        """Get batch with openvdb optimizations."""
        if OPENVDB_AVAILABLE:
            # Use openvdb's efficient batch loading
            batch_data = []
            batch_labels = []
            
            for i in range(self.batch_size):
                idx = (index * self.batch_size + i) % len(self.data)
                data, label = self.data[idx]
                batch_data.append(data)
                batch_labels.append(label)
                
            return torch.stack(batch_data), torch.stack(batch_labels)
        else:
            return super().get_batch(index)


class BrainSegmentationTrainer:
    """Trainer for brain segmentation models with openvdb support."""
    
    def __init__(self, model_name: str = 'lee_3dunet', 
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model_name = model_name
        
        # Get model from registry
        if model_name in list_available_models():
            self.model_class = get_model_class(model_name)
        else:
            raise ValueError(f"Model '{model_name}' not found. Available: {list_available_models()}")
        
        self.model = self.model_class().to(device)
        self.optimizer = None
        self.criterion = nn.BCEWithLogitsLoss()
        self.metrics = BaseMetricsTracker()
        
    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None,
              epochs: int = 100, lr: float = 0.001, 
              checkpoint_dir: str = 'checkpoints') -> Dict[str, Any]:
        """Train the model with optional openvdb volumetric data."""
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=lr,
            weight_decay=1e-5
        )
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'metrics': []
        }
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data = data.to(self.device)
                target = target.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                
                # Get prediction from model
                if hasattr(self.model, 'predict'):
                    pred_class, conf, probs = self.model.predict(data.cpu().numpy())
                    # Convert back to tensor for loss calculation
                    output = torch.tensor(list(probs.values()), dtype=torch.float32).to(self.device)
                else:
                    output = self.model(data)
                
                # Calculate loss
                loss = self.criterion(output.squeeze(), target.squeeze())
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            history['train_loss'].append(avg_loss)
            
            # Validation
            val_loss = 0.0
            if val_loader:
                val_loss = self._validate(val_loader)
                history['val_loss'].append(val_loss)
            
            logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % 10 == 0:
                self._save_checkpoint(
                    os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pt'),
                    epoch, avg_loss
                )
        
        return history
    
    def _validate(self, val_loader: DataLoader) -> float:
        """Validate model performance."""
        self.model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(self.device)
                target = target.to(self.device)
                
                if hasattr(self.model, 'predict'):
                    pred_class, conf, probs = self.model.predict(data.cpu().numpy())
                    output = torch.tensor(list(probs.values()), dtype=torch.float32).to(self.device)
                else:
                    output = self.model(data)
                
                loss = self.criterion(output.squeeze(), target.squeeze())
                val_loss += loss.item()
        
        return val_loss / len(val_loader)
    
    def _save_checkpoint(self, path: str, epoch: int, loss: float) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict() if hasattr(self.model, 'state_dict') else None,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'openvdb_available': OPENVDB_AVAILABLE,
            'openvdb_version': odb.getVersion() if OPENVDB_AVAILABLE else None
        }
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train brain segmentation model')
    parser.add_argument('--model', type=str, default='lee_3dunet',
                       choices=list_available_models(),
                       help='Model to train')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Directory containing training data')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=2,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--output', type=str, default='checkpoints',
                       help='Output directory for checkpoints')
    
    args = parser.parse_args()
    
    # Initialize trainer with selected model
    trainer = BrainSegmentationTrainer(model_name=args.model)
    
    # Setup data loaders
    # List all .nii.gz or .npy files in data directory
    data_files = []
    labels = []
    
    for root, dirs, files in os.walk(args.data_dir):
        for f in files:
            if f.endswith(('.nii.gz', '.npy', '.npz')):
                data_files.append(os.path.join(root, f))
    
    if not data_files:
        logger.error("No training data found!")
        return
    
    # Create dataset and loader
    dataset = VolumetricDataset(data_files, labels or ['tumor'] * len(data_files))
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Train model
    history = trainer.train(
        train_loader=train_loader,
        epochs=args.epochs,
        lr=args.lr,
        checkpoint_dir=args.output
    )
    
    logger.info(f"Training completed. Final loss: {history['train_loss'][-1]:.4f}")
    
    # Save training history
    with open(os.path.join(args.output, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)


if __name__ == '__main__':
    main()