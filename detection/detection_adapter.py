from typing import Any, Dict, List, Optional, Union
import torch
import torch.nn as nn
import logging
import numpy as np

logger = logging.getLogger(__name__)

class DetectionAdapter(nn.Module):
    """
    Adapter for Object Detection models (e.g. YOLO, RT-DETR).
    Wraps the underlying detection framework (like Ultralytics) to standardize 
    inputs and outputs for the Medical AI pipeline.
    """
    
    def __init__(
        self,
        model_name: str = "yolov8n.pt", # placeholder for yolo/rt-detr variants
        num_classes: int = 1,
        pretrained: bool = True,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        logger.info(f"Initializing DetectionAdapter: {model_name}")
        
        try:
            # We import ultralytics dynamically to avoid strict dependencies if only classification is used
            from ultralytics import YOLO, RTDETR
            
            if "rtdetr" in model_name.lower():
                self.model = RTDETR(model_name)
            else:
                # Default to YOLO
                self.model = YOLO(model_name)
                
            # If we need a specific number of classes and are training from scratch or fine-tuning,
            # Ultralytics handles this via yaml configs or dynamic head adjustments during training.
            
        except ImportError:
            logger.error("Ultralytics package is required for DetectionAdapter. Run: pip install ultralytics")
            raise
        except Exception as e:
            logger.error(f"Failed to load detection model {model_name}: {str(e)}")
            raise

    def forward(self, x: torch.Tensor) -> Any:
        """
        Forward pass for training. 
        Ultralytics models typically handle their own loss computation internally when targets are provided.
        For PyTorch Lightning integration, we usually need a custom step, but here we just wrap the model.
        """
        return self.model(x)

    @torch.no_grad()
    def predict(
        self, 
        image: Union[str, np.ndarray, torch.Tensor],
        conf: Optional[float] = None,
        iou: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Run inference and return standardized bounding boxes.
        
        Returns:
            List of dictionaries containing boxes (xyxy), confidences, and class IDs.
        """
        conf_thresh = conf if conf is not None else self.conf_threshold
        iou_thresh = iou if iou is not None else self.iou_threshold
        
        results = self.model(image, conf=conf_thresh, iou=iou_thresh, verbose=False)
        
        parsed_results = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                parsed_results.append({"boxes": [], "confidences": [], "class_ids": []})
                continue
                
            parsed_results.append({
                "boxes": boxes.xyxy.cpu().numpy().tolist(),      # [x1, y1, x2, y2]
                "confidences": boxes.conf.cpu().numpy().tolist(),
                "class_ids": boxes.cls.cpu().numpy().astype(int).tolist()
            })
            
        return parsed_results
