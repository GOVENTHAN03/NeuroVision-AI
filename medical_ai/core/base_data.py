"""
Base Data Interface for NeuroVision AI Framework.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional, Iterator
from pathlib import Path
import numpy as np


class BaseData(ABC):
    """
    Abstract base class for data handling in NeuroVision AI.
    """
    
    @abstractmethod
    def load(self, path: str) -> Any:
        """Load data from the specified path."""
        pass
        
    @abstractmethod
    def save(self, data: Any, path: str) -> None:
        """Save data to the specified path."""
        pass
        
    @abstractmethod
    def preprocess(self, data: Any) -> Any:
        """Preprocess data for model input."""
        pass
        
    @abstractmethod
    def get_shape(self, data: Any) -> Tuple[int, ...]:
        """Get the shape of the data."""
        pass


class BaseDataLoader(ABC):
    """
    Abstract base class for data loaders.
    """
    
    def __init__(self, data: Any, batch_size: int = 1, shuffle: bool = False):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.index = 0
        
    @abstractmethod
    def __iter__(self) -> Iterator:
        """Return iterator for data."""
        pass
        
    @abstractmethod
    def __len__(self) -> int:
        """Return the number of batches."""
        pass
        
    @abstractmethod
    def get_batch(self, index: int) -> Any:
        """Get a specific batch of data."""
        pass
        
    def reset(self) -> None:
        """Reset the data loader."""
        self.index = 0