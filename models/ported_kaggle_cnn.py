import torch
import torch.nn as nn
import torch.nn.functional as F

class PortedKaggleCNN(nn.Module):
    """
    PyTorch port of the Custom CNN from the Kaggle notebook:
    'brain-tumor-mri-accuracy-99.ipynb'
    
    Original Architecture (Keras):
    Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Conv2D(128) -> MaxPool -> Flatten -> Dense(512) -> Dropout(0.5) -> Dense(4)
    """
    def __init__(self, num_classes: int = 4, input_channels: int = 3):
        super(PortedKaggleCNN, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv2d(in_channels=input_channels, out_channels=32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 3
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Adaptive pooling to handle variable input sizes gracefully before the dense layer
        # Assuming input is around 224x224, after 3 pools it's 28x28.
        # We'll use AdaptiveAvgPool2d to enforce a 7x7 output for the dense layer to mimic the notebook's flatten size.
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        
        # Fully Connected
        self.fc1 = nn.Linear(128 * 7 * 7, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        
        # Block 2
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        
        # Block 3
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        
        # Flatten and Dense
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
