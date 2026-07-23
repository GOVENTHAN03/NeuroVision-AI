from typing import Any, Dict, List
import torchmetrics
import torch

class BaseMetricsFactory:
    """
    Factory class to instantiate TorchMetrics collections for various tasks.
    """
    
    @staticmethod
    def get_classification_metrics(num_classes: int, task: str = "multiclass") -> torchmetrics.MetricCollection:
        """
        Get standard classification metrics.
        """
        metrics = torchmetrics.MetricCollection({
            "accuracy": torchmetrics.Accuracy(task=task, num_classes=num_classes),
            "f1": torchmetrics.F1Score(task=task, num_classes=num_classes),
            "auroc": torchmetrics.AUROC(task=task, num_classes=num_classes),
            "precision": torchmetrics.Precision(task=task, num_classes=num_classes),
            "recall": torchmetrics.Recall(task=task, num_classes=num_classes)
        })
        return metrics

    @staticmethod
    def get_segmentation_metrics(num_classes: int) -> torchmetrics.MetricCollection:
        """
        Get standard segmentation metrics like Dice.
        Note: For standard PyTorch metrics, we often use Dice, IoU etc. 
        """
        # Torchmetrics segmentation typically uses JaccardIndex (IoU) and Dice
        metrics = torchmetrics.MetricCollection({
            "dice": torchmetrics.Dice(num_classes=num_classes, average='macro'),
            "iou": torchmetrics.JaccardIndex(task="multiclass", num_classes=num_classes)
        })
        return metrics
