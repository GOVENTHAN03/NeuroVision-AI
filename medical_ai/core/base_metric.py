"""
Base Metrics Interface for NeuroVision AI Framework.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np


class BaseMetric(ABC):
    """
    Abstract base class for evaluation metrics in NeuroVision AI.
    """
    
    @abstractmethod
    def compute(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """Compute metric value."""
        pass
        
    @abstractmethod
    def name(self) -> str:
        """Return metric name."""
        pass


class BaseMetricsTracker:
    """
    Tracks multiple metrics during training or evaluation.
    """
    
    def __init__(self, metrics: Optional[List[BaseMetric]] = None):
        self.metrics: Dict[str, BaseMetric] = {}
        if metrics:
            for metric in metrics:
                self.register(metric)
        self.reset()
        
    def register(self, metric: BaseMetric) -> None:
        """Register a metric tracker."""
        self.metrics[metric.name()] = metric
        
    def reset(self) -> None:
        """Reset all tracked metrics."""
        self._history: Dict[str, List[float]] = {
            name: [] for name in self.metrics.keys()
        }
        
    def update(self, predictions: np.ndarray, targets: np.ndarray) -> None:
        """Update all metrics with new batch results."""
        for name, metric in self.metrics.items():
            value = metric.compute(predictions, targets)
            self._history[name].append(value)
            
    @property
    def results(self) -> Dict[str, float]:
        """Get the latest metric values."""
        return {name: values[-1] if values else 0.0 
                for name, values in self._history.items()}
        
    @property
    def average(self) -> Dict[str, float]:
        """Get average metric values."""
        return {name: np.mean(values) if values else 0.0 
                for name, values in self._history.items()}