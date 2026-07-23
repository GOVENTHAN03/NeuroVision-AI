import torch
from torch.utils.data import Dataset
import numpy as np

class SyntheticMRIDataset(Dataset):
    """
    Advanced synthetic MRI dataset generator optimized for early-stage disease detection.
    Simulates T1w/T2w brain MRI volumes and injects extremely subtle, low-contrast 
    micro-lesions to train models to detect early-stage pathologies.
    """
    def __init__(self, num_samples: int = 100, spatial_dims: tuple = (64, 64, 64)):
        self.num_samples = num_samples
        self.spatial_dims = spatial_dims

    def __len__(self):
        return self.num_samples

    def _generate_brain_background(self):
        # Generate a base "brain-like" ellipsoid with varying intensities (simulating GM/WM/CSF)
        vol = np.zeros(self.spatial_dims, dtype=np.float32)
        cx, cy, cz = [d // 2 for d in self.spatial_dims]
        
        # Outer skull/CSF boundary
        rx, ry, rz = cx - 5, cy - 8, cz - 5
        x, y, z = np.ogrid[:self.spatial_dims[0], :self.spatial_dims[1], :self.spatial_dims[2]]
        
        # Base brain mask
        mask = ((x - cx)**2 / rx**2) + ((y - cy)**2 / ry**2) + ((z - cz)**2 / rz**2) <= 1
        vol[mask] = 0.3  # White Matter base intensity
        
        # Add smooth Perlin-like noise for texture (simulating gyri/sulci)
        noise = np.random.normal(0, 0.05, self.spatial_dims).astype(np.float32)
        vol = np.clip(vol + (mask * noise), 0, 1)
        
        return vol

    def _inject_early_stage_lesion(self, vol):
        # Inject a very subtle, small lesion (early stage)
        mask = np.zeros_like(vol)
        
        # Small radius for early-stage (e.g., 2-4 voxels)
        lx, ly, lz = np.random.randint(15, self.spatial_dims[0]-15, size=3)
        radius = np.random.uniform(2.0, 4.0)
        
        x, y, z = np.ogrid[:self.spatial_dims[0], :self.spatial_dims[1], :self.spatial_dims[2]]
        lesion_mask = ((x - lx)**2 + (y - ly)**2 + (z - lz)**2) <= radius**2
        
        # Very low contrast injection (subtle intensity shift)
        vol[lesion_mask] += np.random.uniform(0.1, 0.2)
        mask[lesion_mask] = 1.0
        
        return np.clip(vol, 0, 1), mask

    def __getitem__(self, idx):
        # Generate brain background
        image = self._generate_brain_background()
        
        # Inject early stage pathology
        image, label = self._inject_early_stage_lesion(image)
        
        # Convert to tensors and add channel dimension (C, D, H, W)
        image_tensor = torch.from_numpy(image).unsqueeze(0)
        label_tensor = torch.from_numpy(label).unsqueeze(0).long()
        
        return image_tensor, label_tensor
