"""
Database models and session management for AI Engineering Platform
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, JSON, Boolean, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import uuid

from config import settings

# Database engine and session
engine = create_engine(
    settings.DATABASE_URL,
    pool_size=settings.DATABASE_POOL_SIZE,
    max_overflow=settings.DATABASE_MAX_OVERFLOW,
    pool_timeout=30,
    pool_recycle=1800
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class ModelVersion(Base):
    """Model version tracking"""
    __tablename__ = "model_versions"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    version = Column(String, nullable=False)
    framework = Column(String, nullable=False)  # tensorflow, pytorch, etc.
    
    # Model metadata
    architecture = Column(JSON)
    parameters = Column(Integer)
    input_shape = Column(JSON)
    output_shape = Column(JSON)
    
    # Training info
    dataset = Column(String)
    metrics = Column(JSON)  # {accuracy: 0.95, loss: 0.05}
    hyperparameters = Column(JSON)
    
    # Deployment info
    path = Column(String)  # Model file path
    is_production = Column(Boolean, default=False)
    is_archived = Column(Boolean, default=False)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "framework": self.framework,
            "architecture": self.architecture,
            "parameters": self.parameters,
            "metrics": self.metrics,
            "is_production": self.is_production,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }

class TrainingJob(Base):
    """Training job tracking"""
    __tablename__ = "training_jobs"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    model_version_id = Column(String, nullable=False)
    status = Column(String, default="pending")  # pending, running, completed, failed
    
    # Job configuration
    config = Column(JSON)
    dataset = Column(String)
    framework = Column(String)
    
    # Resources
    gpu_usage = Column(Float)
    memory_usage = Column(Float)
    duration = Column(Float)  # in seconds
    
    # Results
    metrics = Column(JSON)
    logs = Column(Text)
    error = Column(Text)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    
    def to_dict(self):
        return {
            "id": self.id,
            "model_version_id": self.model_version_id,
            "status": self.status,
            "framework": self.framework,
            "duration": self.duration,
            "metrics": self.metrics,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None
        }

class InferenceRequest(Base):
    """Inference request tracking"""
    __tablename__ = "inference_requests"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    model_version_id = Column(String, nullable=False)
    
    # Request details
    input_data = Column(JSON)
    output_data = Column(JSON)
    
    # Performance metrics
    latency = Column(Float)  # in seconds
    success = Column(Boolean)
    error_message = Column(Text)
    
    # Client info
    client_ip = Column(String)
    user_agent = Column(String)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            "id": self.id,
            "model_version_id": self.model_version_id,
            "latency": self.latency,
            "success": self.success,
            "created_at": self.created_at.isoformat()
        }

class Experiment(Base):
    """ML experiment tracking"""
    __tablename__ = "experiments"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    description = Column(Text)
    
    # Experiment configuration
    framework = Column(String)
    hyperparameters = Column(JSON)
    dataset = Column(String)
    
    # Results
    metrics = Column(JSON)
    artifacts = Column(JSON)  # paths to model files, plots, etc.
    
    # Versioning
    parent_experiment_id = Column(String)
    is_baseline = Column(Boolean, default=False)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "framework": self.framework,
            "metrics": self.metrics,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }