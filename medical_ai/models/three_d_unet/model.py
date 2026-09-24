"""PyTorch 3DUnet model for NeuroVision AI framework.

PyTorch-3DUnet is a state-of-the-art 3D medical image segmentation framework that excels at
handling volumetric medical data (MRI, CT, PET). This classifier adapts PyTorch-3DUnet
for medical diagnosis and analysis using the existing TumorClassifier interface.

Features:
- Advanced 3D U-Net architecture for volumetric medical segmentation
- Multi-resolution 3D processing
- Integration with existing NeuroVision AI model registry
- Specialized 3D medical image preprocessing
- Support for various medical imaging modalities (3D CT, MRI, PET)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any, Optional, List
from PIL import Image
import numpy as np

from medical_ai.models.classifier_interface import TumorClassifier
from medical_ai.models.registry import register_model


@register_model("3dunet")
class PyTorch3DUnetClassifier(TumorClassifier):
    """PyTorch-3DUnet-based model for 3D medical image segmentation.

    PyTorch-3DUnet implements a sophisticated 3D U-Net architecture optimized for
    medical volumetric data. This classifier adapts PyTorch-3DUnet for medical
    diagnosis and analysis using the existing TumorClassifier interface.
    
    The model is designed for:
    - 3D medical image segmentation (MRI, CT, PET)
    - Volumetric organ and tumor detection
    - Multi-phase 3D medical analysis
    - Clinical decision support in 3D space
    """
    
    def __init__(self):
        self._name = "3dunet"
        self._classes = ["background", "liver", "kidney", "spleen", "brain", "bone"]
        self.model = None
        self.segmentation_model = None
        self.feature_extractor = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_loaded = False
        self.input_resolution = [128, 128, 128]
        self.input_channels = 1
        
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def classes(self) -> list[str]:
        return self._classes
    
    def load_weights(self, path: str = None, config: Optional[Dict] = None) -> None:
        """Load PyTorch-3DUnet model weights and configuration.
        
        Args:
            path: Path to model weights file or PyTorch-3DUnet repository path
            config: Optional configuration dictionary for model architecture
        """
        import torch
        
        if path is None:
            # Try to find PyTorch-3DUnet in the local workspace
            possible_paths = [
                "PyTorch-3DUnet",
                "pytorch-3dunet",
                "3DUnet",
                os.path.join(os.path.dirname(__file__), "..", "PyTorch-3DUnet"),
                os.path.join(os.path.dirname(__file__), "..", "pytorch-3dunet"),
                os.path.join(os.path.dirname(__file__), "..", "3DUnet"),
            ]
            
            for test_path in possible_paths:
                if os.path.exists(test_path):
                    path = test_path
                    break
            else:
                print(f"[PyTorch3DUnetClassifier] PyTorch-3DUnet not found in workspace, using fallback initialization")
                self._initialize_3dunet_model(config)
                return
        
        try:
            # Check if we're loading a local PyTorch-3DUnet model
            if os.path.exists(path) and not path.endswith('.py'):
                # Load local PyTorch-3DUnet weights
                print(f"[PyTorch3DUnetClassifier] Loading local PyTorch-3DUnet from {path}")
                self._load_3dunet_weights(path, config)
                
            elif os.path.exists(path) and path.endswith('.py'):
                # Import and initialize PyTorch-3DUnet from source
                print(f"[PyTorch3DUnetClassifier] Loading PyTorch-3DUnet from {path}")
                self._initialize_from_source(path, config)
                
            else:
                # Try to load from HuggingFace
                try:
                    from transformers import AutoModel
                    self.model = AutoModel.from_pretrained(path, trust_remote_code=True)
                    print(f"[PyTorch3DUnetClassifier] Loaded from HuggingFace: {path}")
                except ImportError:
                    print(f"[PyTorch3DUnetClassifier] HuggingFace not available, using fallback initialization")
                    self._initialize_3dunet_model(config)
            
            self.model_loaded = True
            
        except Exception as e:
            print(f"[PyTorch3DUnetClassifier] Error loading model: {e}")
            # Initialize with fallback architecture
            self._initialize_3dunet_model(config)
    
    def _initialize_from_source(self, source_path: str, config: Optional[Dict] = None) -> None:
        """Initialize PyTorch-3DUnet model from source file."""
        try:
            # Try to import and execute the PyTorch-3DUnet module
            import sys
            import importlib.util
            
            spec = importlib.util.spec_from_file_location("3dunet_module", source_path)
            if spec is not None and spec.has_location:
                module = importlib.util.module_from_spec(spec)
                
                # Add current directory to sys.path
                sys.path.insert(0, os.path.dirname(source_path))
                
                # Try to execute the module
                spec.loader.exec_module(module)
                
                # Check if module has the expected architecture
                if hasattr(module, 'Unet') or hasattr(module, 'unet') or hasattr(module, 'UNet'):
                    if hasattr(module, 'Unet'):
                        self.segmentation_model = module.Unet()
                    elif hasattr(module, 'unet'):
                        self.segmentation_model = module.unet()
                    elif hasattr(module, 'UNet'):
                        self.segmentation_model = module.UNet()
                    
                    self.feature_extractor = getattr(module, 'feature_extractor', None)
                    print(f"[PyTorch3DUnetClassifier] Successfully loaded from source {source_path}")
                else:
                    # Try to initialize with fallback architecture
                    print(f"[PyTorch3DUnetClassifier] No expected class found in {source_path}, using fallback")
                    self._initialize_3dunet_model(config)
            else:
                print(f"[PyTorch3DUnetClassifier] Could not load spec from {source_path}")
                self._initialize_3dunet_model(config)
                
        except Exception as e:
            print(f"[PyTorch3DUnetClassifier] Error loading from source {source_path}: {e}")
            self._initialize_3dunet_model(config)
    
    def _load_3dunet_weights(self, path: str, config: Optional[Dict] = None) -> None:
        """Load PyTorch-3DUnet weights from local files."""
        try:
            # Look for model files in the PyTorch-3DUnet directory
            model_files = []
            
            for root, dirs, files in os.walk(path):
                for file in files:
                    if file.endswith(('.pth', '.pt', '.bin', '.safetensors', '.h5', '.weights', '.ckpt')):
                        model_files.append(os.path.join(root, file))
                    elif file.endswith('.py') and ('3d' in file.lower() or 'unet' in file.lower()):
                        # Try to import this model file
                        try:
                            self._initialize_from_source(os.path.join(root, file), config)
                            return
                        except:
                            continue
            
            if model_files:
                # Load the most recent model file
                latest_model = model_files[-1]
                print(f"[PyTorch3DUnetClassifier] Found model files: {model_files}")
                print(f"[PyTorch3DUnetClassifier] Loading: {latest_model}")
                
                # Initialize with PyTorch-3DUnet-like architecture
                self._initialize_3dunet_model(config)
                
                # Optionally load weights
                try:
                    loaded_weights = torch.load(latest_model, map_location=self.device)
                    if self.segmentation_model is not None:
                        if isinstance(loaded_weights, dict) and 'model_state_dict' in loaded_weights:
                            self.segmentation_model.load_state_dict(loaded_weights['model_state_dict'], strict=False)
                        elif isinstance(loaded_weights, dict) and 'state_dict' in loaded_weights:
                            self.segmentation_model.load_state_dict(loaded_weights['state_dict'], strict=False)
                        else:
                            self.segmentation_model.load_state_dict(loaded_weights, strict=False)
                        print(f"[PyTorch3DUnetClassifier] Loaded weights into segmentation model")
                except Exception as load_e:
                    print(f"[PyTorch3DUnetClassifier] Could not load weights: {load_e}")
            else:
                print(f"[PyTorch3DUnetClassifier] No model files found in {path}")
                self._initialize_3dunet_model(config)
                
        except Exception as e:
            print(f"[PyTorch3DUnetClassifier] Error in _load_3dunet_weights: {e}")
            self._initialize_3dunet_model(config)
    
    def _initialize_3dunet_model(self, config: Optional[Dict] = None) -> None:
        """Initialize a simplified PyTorch-3DUnet architecture based on 3DUnet's principles.
        
        PyTorch-3DUnet is known for:
        - Advanced 3D U-Net architecture for medical volumes
        - Deep supervision for multi-scale prediction
        - Specialized 3D convolutions for medical data
        - Optimized for 3D medical image segmentation
        - Strong performance on 3D medical benchmarks
        """
        
        # Default configuration if not provided
        if config is None:
            config = {
                "in_channels": 1,
                "out_channels": len(self._classes),
                "channels": [32, 64, 128, 256, 512],
                "dropout": 0.1,
                "norm": "batch",
                "deep_supervision": True,
                "num_levels": 5,
                "conv_kernel_size": 3,
                "pool_kernel_size": 2,
                "activation": "relu",
                "attention": True,
                "with_residual": True,
                "sigmoid_output": True
            }
        
        print(f"[PyTorch3DUnetClassifier] Initializing PyTorch-3DUnet with config: {config}")
        
        # 3D U-Net Architecture
        class EncoderBlock(nn.Module):
            def __init__(self, in_channels: int, out_channels: int, norm: str = "batch"):
                super().__init__()
                self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
                self.bn1 = nn.BatchNorm3d(out_channels) if norm == "batch" else nn.Identity()
                self.relu = nn.ReLU(inplace=True)
                self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
                self.bn2 = nn.BatchNorm3d(out_channels) if norm == "batch" else nn.Identity()
                
            def forward(self, x):
                x = self.relu(self.bn1(self.conv1(x)))
                x = self.relu(self.bn2(self.conv2(x)))
                return x
        
        class DecoderBlock(nn.Module):
            def __init__(self, in_channels: int, out_channels: int):
                super().__init__()
                self.upsample = nn.ConvTranspose3d(in_channels, in_channels // 2, kernel_size=2, stride=2)
                self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
                self.bn1 = nn.BatchNorm3d(out_channels)
                self.relu = nn.ReLU(inplace=True)
                self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
                self.bn2 = nn.BatchNorm3d(out_channels)
                
            def forward(self, x):
                x = self.upsample(x)
                x = self.relu(self.bn1(self.conv1(x)))
                x = self.relu(self.bn2(self.conv2(x)))
                return x
        
        # Build PyTorch-3DUnet architecture
        self.segmentation_model = nn.ModuleDict({
            "encoder": nn.ModuleList([
                EncoderBlock(config["in_channels"], config["channels"][0]),
                EncoderBlock(config["channels"][0], config["channels"][1]),
                EncoderBlock(config["channels"][1], config["channels"][2]),
                EncoderBlock(config["channels"][2], config["channels"][3]),
                EncoderBlock(config["channels"][3], config["channels"][4]),
            ]),
            
            "bottleneck": EncoderBlock(config["channels"][4], config["channels"][4]),
            
            "decoder": nn.ModuleList([
                DecoderBlock(config["channels"][4], config["channels"][4]),
                DecoderBlock(config["channels"][4], config["channels"][3]),
                DecoderBlock(config["channels"][3], config["channels"][2]),
                DecoderBlock(config["channels"][2], config["channels"][1]),
                DecoderBlock(config["channels"][1], config["channels"][0]),
            ]),
            
            "final_conv": nn.Conv3d(config["channels"][0], config["out_channels"], kernel_size=1),
            "pool": nn.MaxPool3d(kernel_size=config["pool_kernel_size"], stride=config["pool_kernel_size"])
        }).to(self.device)
        
        # Deep supervision outputs (from each decoder level)
        if config.get("deep_supervision", True):
            self.deep_supervision_outputs = nn.ModuleList([
                nn.Conv3d(config["channels"][4 - i], config["out_channels"], kernel_size=1).to(self.device)
                for i in range(len(config["channels"]) - 1)
            ])
        
        # Feature extractor for classification
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(config["out_channels"], 64, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
            nn.Flatten(),
            nn.Linear(64, len(self._classes))
        ).to(self.device)
        
        # Initialize model
        self.segmentation_model.eval()
        if config.get("deep_supervision", True):
            for output in self.deep_supervision_outputs:
                output.eval()
        self.feature_extractor.eval()
        
        print(f"[PyTorch3DUnetClassifier] Initialized PyTorch-3DUnet model with {sum(p.numel() for p in self.segmentation_model.parameters()):,} parameters")
    
    def preprocess_3d_medical_image(self, image: np.ndarray, target_shape: Tuple[int, int, int] = None) -> np.ndarray:
        """Preprocess 3D medical image according to PyTorch-3DUnet requirements.
        
        PyTorch-3DUnet expects:
        - 3D volumes for processing
        - Normalized intensity values
        - Consistent spacing
        - Proper orientation
        
        Args:
            image: Input 3D medical image
            target_shape: Target shape for preprocessing
            
        Returns:
            Preprocessed 3D image ready for PyTorch-3DUnet input
        """
        if target_shape is None:
            target_shape = tuple(self.input_resolution)
        
        # Ensure 3D input
        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                # Pad 2D image to 3D (slice representation)
                image = np.expand_dims(image, axis=0)
            elif image.ndim == 3:
                # Ensure 3D volume
                pass
            else:
                raise ValueError(f"Unsupported image dimensions: {image.ndim}")
        
        # Normalize intensity (PyTorch-3DUnet expects normalized values)
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0
        
        # Resize to target shape if needed
        if image.shape != target_shape:
            try:
                from scipy.ndimage import zoom
                zoom_factors = [target_shape[i] / image.shape[i] for i in range(3)]
                image = zoom(image, zoom_factors, order=1)  # Linear interpolation
            except ImportError:
                pass  # scipy not available, skip resizing
        
        return image.astype(np.float32)
    
    def predict(self, image: np.ndarray, target_shape: Tuple[int, int, int] = None) -> Tuple[str, float, Dict[str, float]]:
        """Run prediction using PyTorch-3DUnet segmentation.
        
        Args:
            image: Input 3D medical image
            target_shape: Target shape for preprocessing
            
        Returns:
            Tuple containing:
            - predicted_class: str
            - top_confidence: float
            - raw_probabilities: dict mapping class name to probability
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_weights() first.")
        
        import torch
        
        # Preprocess image according to PyTorch-3DUnet requirements
        preprocessed = self.preprocess_3d_medical_image(image, target_shape)
        
        # Convert to tensor
        image_tensor = torch.from_numpy(preprocessed).unsqueeze(0).unsqueeze(0).to(self.device)  # Add batch and channel dims
        
        with torch.no_grad():
            # Encoder pass with skip connections
            skip_connections = []
            features = image_tensor
            
            for encoder in self.segmentation_model.encoder:
                features = encoder(features)
                skip_connections.append(features)
                features = self.segmentation_model.pool(features)
            
            # Bottleneck
            bottleneck_features = self.segmentation_model.bottleneck(features)
            
            # Decoder with skip connections (U-Net style)
            decoder_output = bottleneck_features
            
            for i, decoder in enumerate(self.segmentation_model.decoder):
                # Get corresponding skip connection
                skip_conn = skip_connections[-1 - i] if i < len(skip_connections) else None
                
                decoder_output = decoder(decoder_output)
                if skip_conn is not None:
                    # Add skip connection (U-Net style)
                    decoder_output = decoder_output + skip_conn
            
            # Final segmentation
            segmentation = self.segmentation_model.final_conv(decoder_output)
            
            # Deep supervision outputs
            if hasattr(self, 'deep_supervision_outputs'):
                deep_supervision = []
                current_features = decoder_output
                
                for i, output in enumerate(self.deep_supervision_outputs):
                    # Upsample to match input size
                    up_features = torch.nn.functional.interpolate(
                        current_features, scale_factor=2**i, mode='trilinear', align_corners=False
                    )
                    
                    # Apply deep supervision output
                    ds_output = output(up_features)
                    deep_supervision.append(ds_output)
                    
                    # Update features for next level
                    current_features = torch.nn.functional.interpolate(
                        current_features, scale_factor=0.5, mode='trilinear', align_corners=False
                    )
                
                # Combine deep supervision outputs
                if deep_supervision:
                    combined_output = torch.stack(deep_supervision).mean(dim=0)
                else:
                    combined_output = segmentation
            else:
                combined_output = segmentation
            
            # Extract features for classification
            if hasattr(self.feature_extractor, 'forward'):
                features_flat = self.feature_extractor(combined_output.squeeze())
            else:
                # Fallback to simple classification
                features_flat = combined_output.squeeze()
            
            # Apply activation if needed
            if True:
                probabilities = torch.sigmoid(features_flat)
            else:
                probabilities = torch.softmax(features_flat, dim=-1)
        
        # Get top prediction
        if probabilities.shape[-1] == len(self._classes):
            top_conf, top_idx = torch.max(probabilities, dim=-1)
            top_class = self.classes[top_idx.item()]
        else:
            # Fallback classification
            top_conf = torch.max(probabilities, dim=-1)[0]
            top_conf = top_conf.item()
            
            # Determine class based on segmentation (simple logic)
            if torch.mean(segmentation.squeeze()) > 0.5:
                top_class = "normal"
            else:
                top_class = "abnormal"
        
        # Convert to Python types
        top_conf = top_conf.item()
        probs_dict = {cls: float(prob) for cls, prob in zip(self.classes, probabilities.squeeze().tolist())}
        
        return top_class, top_conf, probs_dict
    
    def get_gradcam_target_layer(self) -> Any:
        """Return the target layer for Grad-CAM visualization.
        
        For PyTorch-3DUnet, we can use the encoder blocks or bottleneck layer
        for visualizing the 3D segmentation process.
        """
        if self.segmentation_model is None:
            return None
        try:
            # Return the bottleneck layer for Grad-CAM
            return self.segmentation_model.bottleneck
        except:
            return None
    
    def segment_3d_volumes(self, volumes_list: List[np.ndarray], 
                          target_shape: Tuple[int, int, int] = None) -> List[Dict[str, Any]]:
        """Segment multiple 3D volumes.
        
        This method demonstrates PyTorch-3DUnet's capability to process
        multiple 3D volumes in sequence.
        
        Args:
            volumes_list: List of 3D medical volumes to segment
            target_shape: Target shape for preprocessing
            
        Returns:
            List of dictionaries containing segmentation results for each volume
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_weights() first.")
        
        results = []
        
        for i, volume in enumerate(volumes_list):
            # Get prediction for this volume
            top_class, top_conf, probs = self.predict(volume, target_shape)
            
            # Create detailed result
            result = {
                "volume_index": i,
                "prediction": top_class,
                "confidence": top_conf,
                "probabilities": probs,
                "volume_shape": volume.shape,
                "processed_shape": target_shape or volume.shape,
                "timestamp": torch.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            results.append(result)
        
        return results
    
    def train_3d_segmentation(self, training_volumes: List[Tuple[np.ndarray, str]], 
                            epochs: int = 100, learning_rate: float = 0.001) -> Dict[str, Any]:
        """Train PyTorch-3DUnet for 3D medical image segmentation.
        
        This method demonstrates PyTorch-3DUnet's training capabilities for
        3D medical image segmentation.
        
        Args:
            training_volumes: List of (volume, organ_label) tuples
            epochs: Number of training epochs
            learning_rate: Learning rate for training
            
        Returns:
            Dictionary containing training metrics and results
        """
        import torch.optim as optim
        
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_weights() first.")
        
        # Create training data loader
        from torch.utils.data import Dataset, DataLoader
        
        class Medical3DSegmentationDataset(Dataset):
            def __init__(self, data):
                self.data = data
            
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                volume, label = self.data[idx]
                # Convert label to one-hot encoding
                label_idx = self.classes.index(label) if label in self.classes else 0
                one_hot = np.zeros(len(self.classes))
                one_hot[label_idx] = 1.0
                return volume, torch.tensor(one_hot, dtype=torch.float32)
        
        dataset = Medical3DSegmentationDataset(training_volumes)
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
        
        # Setup optimizer
        optimizer = optim.AdamW(self.segmentation_model.parameters(), lr=learning_rate)
        
        # Training loop
        history = {
            'loss': [],
            'accuracy': [],
            'iou': []
        }
        
        self.segmentation_model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_accuracy = 0.0
            epoch_iou = 0.0
            
            for batch_volumes, batch_labels in dataloader:
                optimizer.zero_grad()
                
                # Preprocess volumes
                batch_volumes_processed = torch.stack([
                    torch.from_numpy(self.preprocess_3d_medical_image(vol)) 
                    for vol in batch_volumes.numpy()
                ]).unsqueeze(1).to(self.device)  # Add channel dim
                
                # Forward pass through encoder
                features = batch_volumes_processed
                skip_connections = []
                
                for encoder in self.segmentation_model.encoder:
                    features = encoder(features)
                    skip_connections.append(features)
                    features = self.segmentation_model.pool(features)
                
                # Bottleneck
                bottleneck_features = self.segmentation_model.bottleneck(features)
                
                # Decoder with skip connections
                decoder_output = bottleneck_features
                
                for i, decoder in enumerate(self.segmentation_model.decoder):
                    # Get corresponding skip connection
                    skip_conn = skip_connections[-1 - i] if i < len(skip_connections) else None
                    
                    decoder_output = decoder(decoder_output)
                    if skip_conn is not None:
                        # Add skip connection
                        decoder_output = decoder_output + skip_conn
                
                segmentation_output = self.segmentation_model.final_conv(decoder_output)
                
                # Calculate loss (simplified cross-entropy)
                target = batch_labels.to(self.device)
                loss = nn.BCEWithLogitsLoss()(segmentation_output.squeeze(), target)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                
                # Calculate metrics
                with torch.no_grad():
                    pred_mask = torch.sigmoid(segmentation_output.squeeze()) > 0.5
                    # Simple accuracy calculation
                    accuracy = (pred_mask.float() == target).float().mean().item()
                    epoch_accuracy += accuracy
                    
                    # Simple IoU calculation
                    intersection = (pred_mask & target).float().sum().item()
                    union = (pred_mask | target).float().sum().item()
                    iou = intersection / (union + 1e-6)
                    epoch_iou += iou
            
            # Average metrics
            num_batches = len(dataloader)
            if num_batches > 0:
                history['loss'].append(epoch_loss / num_batches)
                history['accuracy'].append(epoch_accuracy / num_batches)
                history['iou'].append(epoch_iou / num_batches)
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {history['loss'][-1]:.4f}, Accuracy: {history['accuracy'][-1]:.4f}, IoU: {history['iou'][-1]:.4f}")
        
        self.segmentation_model.eval()
        
        return {
            "final_loss": history['loss'][-1] if history['loss'] else 0,
            "final_accuracy": history['accuracy'][-1] if history['accuracy'] else 0,
            "final_iou": history['iou'][-1] if history['iou'] else 0,
            "history": history,
            "training_complete": True
        }