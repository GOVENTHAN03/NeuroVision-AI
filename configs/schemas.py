from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class DatasetConfig:
    name: str = "custom"
    data_dir: str = "/data"
    batch_size: int = 16
    num_workers: int = 4
    pin_memory: bool = True
    input_size: List[int] = field(default_factory=lambda: [224, 224])
    modality: str = "xray"

@dataclass
class ModelConfig:
    architecture: str = "resnet50"
    pretrained: bool = True
    in_channels: int = 1
    num_classes: int = 2
    dropout: float = 0.1
    kwargs: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TrainingConfig:
    max_epochs: int = 100
    accelerator: str = "gpu"
    devices: int = 1
    precision: str = "16-mixed"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    optimizer: str = "adamw"
    loss_function: str = "cross_entropy"

@dataclass
class AppConfig:
    project_name: str = "UniversalMedicalAI"
    seed: int = 42
    output_dir: str = "./outputs"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
