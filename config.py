"""
Production Configuration for AI Engineering Platform
"""

import os
from typing import Dict, Any, List, Optional
from pydantic import BaseSettings, Field, validator, AnyUrl
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    # Application Settings
    APP_NAME: str = "AI Engineering Platform"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "production"
    
    # API Settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    
    # Database
    DATABASE_URL: str = Field(..., env="DATABASE_URL")
    DATABASE_POOL_SIZE: int = 20
    DATABASE_MAX_OVERFLOW: int = 10
    
    # Redis
    REDIS_URL: str = Field("redis://localhost:6379/0", env="REDIS_URL")
    
    # MLFlow Tracking
    MLFLOW_TRACKING_URI: str = Field("http://localhost:5000", env="MLFLOW_TRACKING_URI")
    
    # Weights & Biases
    WANDB_API_KEY: Optional[str] = Field(None, env="WANDB_API_KEY")
    WANDB_PROJECT: str = "ai-engineering-platform"
    
    # Hugging Face
    HUGGINGFACE_HUB_TOKEN: Optional[str] = Field(None, env="HUGGINGFACE_HUB_TOKEN")
    
    # OpenAI
    OPENAI_API_KEY: Optional[str] = Field(None, env="OPENAI_API_KEY")
    
    # Security
    SECRET_KEY: str = Field(..., env="SECRET_KEY")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8000"]
    
    # Model Registry
    MODEL_REGISTRY_PATH: str = "./models"
    
    # Monitoring
    PROMETHEUS_MULTIPROC_DIR: str = "./prometheus_data"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global settings instance
settings = Settings()

# Feature Flags
FEATURE_FLAGS = {
    "enable_tensorflow_serving": True,
    "enable_pytorch_serving": True,
    "enable_huggingface_inference": True,
    "enable_langchain_agents": True,
    "enable_model_monitoring": True,
    "enable_experiment_tracking": True,
    "enable_auto_ml": False,
    "enable_distributed_training": False,
}

# Model Configuration
MODEL_CONFIGS = {
    "tensorflow": {
        "default_batch_size": 32,
        "supported_precisions": ["float32", "float16"],
        "gpu_memory_fraction": 0.8,
    },
    "pytorch": {
        "default_batch_size": 16,
        "supported_precisions": ["float32", "float16", "bfloat16"],
        "device": "auto",
    },
    "huggingface": {
        "default_max_length": 512,
        "supported_tasks": ["text-classification", "question-answering", "text-generation"],
    },
    "langchain": {
        "default_temperature": 0.7,
        "max_tokens": 1000,
    }
}

# API Rate Limits
RATE_LIMITS = {
    "tensorflow_inference": {"requests": 100, "per_second": 10},
    "pytorch_inference": {"requests": 100, "per_second": 10},
    "huggingface_inference": {"requests": 50, "per_second": 5},
    "langchain_processing": {"requests": 30, "per_second": 3},
}