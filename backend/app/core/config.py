"""
Application configuration via pydantic-settings.
Reads from .env file or environment variables — no hardcoded secrets or paths.
"""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """Central configuration for the NeuroVision AI backend."""

    # Application
    APP_NAME: str = "NeuroVision AI"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Security
    SECRET_KEY: str = "dev-secret-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Database
    DATABASE_URL: str = "sqlite:///./neurovision.db"

    # File Storage
    UPLOAD_DIR: str = "./uploads"
    MAX_UPLOAD_SIZE_MB: int = 50

    # AI Model Configuration
    MODEL_WEIGHTS_DIR: str = "./weights/saved_models"
    ACTIVE_CLASSIFIER: str = "efficientnet_b0"
    DEVICE: str = "cpu"

    # Confidence Thresholds (server-side enforcement)
    CONFIDENCE_HIGH: float = 0.95
    CONFIDENCE_MEDIUM: float = 0.80
    CONFIDENCE_LOW: float = 0.70

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True

    @property
    def upload_path(self) -> Path:
        p = Path(self.UPLOAD_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def weights_path(self) -> Path:
        return Path(self.MODEL_WEIGHTS_DIR)

    def get_confidence_tier(self, score: float) -> str:
        """
        Determine confidence tier from a probability score.
        Enforced server-side — a tampered frontend cannot bypass this.
        """
        if score >= self.CONFIDENCE_HIGH:
            return "high"
        elif score >= self.CONFIDENCE_MEDIUM:
            return "medium"
        elif score >= self.CONFIDENCE_LOW:
            return "low"
        else:
            return "inconclusive"


settings = Settings()
