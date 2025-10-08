#!/usr/bin/env python3
"""
AI Engineering Platform - Production Grade
Enterprise-ready ML framework orchestration and serving platform
"""

import asyncio
import json
import logging
import time
from datetime import datetime
from typing import Dict, Any, List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request
from starlette.status import HTTP_429_TOO_MANY_REQUESTS

import prometheus_client
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from prometheus_fastapi_instrumentator import Instrumentator

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

from config import settings, FEATURE_FLAGS, RATE_LIMITS
from middleware.rate_limiter import RateLimiter
from middleware.auth import get_current_user
from middleware.request_logging import RequestLoggingMiddleware
from middleware.rate_limiting import RateLimitingMiddleware
from services.monitoring import MonitoringService
from services.model_registry import ModelRegistry
from services.cache import RedisCache
from database import get_db, Base, engine, SessionLocal

# Import enhanced framework services
from services.tensorflow_service import TensorFlowService
from services.pytorch_service import PyTorchService
from services.huggingface_service import HuggingFaceService
from services.langchain_service import LangChainService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Enterprise AI/ML Platform for TensorFlow, PyTorch, Hugging Face, and LangChain",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json"
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RateLimitingMiddleware)

# Initialize services
monitoring = MonitoringService()
model_registry = ModelRegistry()
cache = RedisCache()

# Initialize framework services
tf_service = TensorFlowService(model_registry, monitoring) if FEATURE_FLAGS.get("enable_tensorflow_serving", True) else None
pytorch_service = PyTorchService(model_registry, monitoring) if FEATURE_FLAGS.get("enable_pytorch_serving", True) else None
hf_service = HuggingFaceService(model_registry, monitoring) if FEATURE_FLAGS.get("enable_huggingface_inference", True) else None
lc_service = LangChainService(model_registry, monitoring) if FEATURE_FLAGS.get("enable_langchain_agents", True) else None

# Create database tables
Base.metadata.create_all(bind=engine)

# Setup Prometheus metrics
REQUEST_COUNT = Counter('request_count', 'App Request Count', ['method', 'endpoint', 'http_status'])
REQUEST_LATENCY = Histogram('request_latency_seconds', 'Request latency', ['endpoint'])
ACTIVE_CONNECTIONS = Gauge('active_websocket_connections', 'Active WebSocket Connections')

# Initialize monitoring
Instrumentator().instrument(app).expose(app)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Prometheus metrics
REQUEST_COUNT = Counter('http_requests_total', 'Total HTTP Requests', ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Histogram('http_request_latency_seconds', 'HTTP request latency', ['endpoint'])

@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = datetime.now()
    response = await call_next(request)
    process_time = (datetime.now() - start_time).total_seconds()
    
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()
    
    REQUEST_LATENCY.labels(endpoint=request.url.path).observe(process_time)
    
    return response

@app.get("/metrics")
async def metrics():
    return generate_latest()

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/api/features")
async def get_feature_flags():
    return {"features": FEATURE_FLAGS}

@app.get("/api/models")
async def list_models():
    return await model_registry.list_models()

# WebSocket endpoint for real-time AI processing
@app.websocket("/api/ws/ai")
async def websocket_ai_endpoint(websocket: WebSocket):
    await websocket.accept()
    rate_limiter = RateLimiter(RATE_LIMITS)
    
    try:
        while True:
            data = await websocket.receive_json()
            
            # Rate limiting
            if not await rate_limiter.check_limit(websocket.client.host, data.get('action', 'default')):
                await websocket.send_json({
                    "error": "Rate limit exceeded",
                    "retry_after": rate_limiter.get_retry_after()
                })
                continue
            
            action = data.get('action')
            payload = data.get('payload', {})
            
            try:
                if action == 'tensorflow_train':
                    result = await tf_service.train_model_async(payload)
                elif action == 'tensorflow_predict':
                    result = await tf_service.predict_async(payload)
                elif action == 'pytorch_train':
                    result = await pytorch_service.train_model_async(payload)
                elif action == 'pytorch_predict':
                    result = await pytorch_service.predict_async(payload)
                elif action == 'huggingface_analyze':
                    result = await hf_service.analyze_text(payload)
                elif action == 'huggingface_generate':
                    result = await hf_service.generate_text(payload)
                elif action == 'langchain_process':
                    result = await lc_service.process_chain(payload)
                else:
                    result = {"error": "Unknown action"}
                
                await websocket.send_json(result)
                
            except Exception as e:
                logger.error(f"Error processing action {action}: {str(e)}")
                await websocket.send_json({
                    "error": str(e),
                    "action": action
                })
                
    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")

# REST API endpoints
@app.post("/api/tensorflow/train")
async def tensorflow_train_endpoint(request: Request, db: Session = Depends(get_db)):
    """Train a TensorFlow model"""
    if not tf_service:
        raise HTTPException(status_code=501, detail="TensorFlow service not enabled")
    
    data = await request.json()
    result = await tf_service.train_model(data, db)
    return JSONResponse(content=result)

@app.post("/api/tensorflow/predict")
async def tensorflow_predict_endpoint(request: Request, db: Session = Depends(get_db)):
    """Predict with TensorFlow model"""
    if not tf_service:
        raise HTTPException(status_code=501, detail="TensorFlow service not enabled")
    
    data = await request.json()
    result = await tf_service.predict(data, db)
    return JSONResponse(content=result)

@app.post("/api/pytorch/train")
async def pytorch_train_endpoint(request: Request, db: Session = Depends(get_db)):
    """Train a PyTorch model"""
    if not pytorch_service:
        raise HTTPException(status_code=501, detail="PyTorch service not enabled")
    
    data = await request.json()
    result = await pytorch_service.train_model(data, db)
    return JSONResponse(content=result)

@app.post("/api/pytorch/predict")
async def pytorch_predict_endpoint(request: Request, db: Session = Depends(get_db)):
    """Predict with PyTorch model"""
    if not pytorch_service:
        raise HTTPException(status_code=501, detail="PyTorch service not enabled")
    
    data = await request.json()
    result = await pytorch_service.predict(data, db)
    return JSONResponse(content=result)

@app.post("/api/huggingface/analyze")
async def huggingface_analyze_endpoint(request: Request):
    """Analyze text with Hugging Face"""
    if not hf_service:
        raise HTTPException(status_code=501, detail="Hugging Face service not enabled")
    
    data = await request.json()
    result = await hf_service.analyze_text(data)
    return JSONResponse(content=result)

@app.post("/api/huggingface/generate")
async def huggingface_generate_endpoint(request: Request):
    """Generate text with Hugging Face"""
    if not hf_service:
        raise HTTPException(status_code=501, detail="Hugging Face service not enabled")
    
    data = await request.json()
    result = await hf_service.generate_text(data)
    return JSONResponse(content=result)

@app.post("/api/langchain/process")
async def langchain_process_endpoint(request: Request):
    """Process with LangChain"""
    if not lc_service:
        raise HTTPException(status_code=501, detail="LangChain service not enabled")
    
    data = await request.json()
    result = await lc_service.process_chain(data)
    return JSONResponse(content=result)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        workers=settings.API_WORKERS,
        log_level="info"
    )