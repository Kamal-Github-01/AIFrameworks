import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Dict, Any, Optional

from prometheus_client import Counter, Histogram, Gauge

logger = logging.getLogger(__name__)

class MonitoringService:
    """Centralized monitoring for training, inference, and platform health."""

    def __init__(self):
        # In-memory job tracking
        self.training_jobs: Dict[str, Dict[str, Any]] = {}

        # Prometheus metrics
        self.training_started = Counter(
            "training_jobs_started_total", "Total training jobs started", ["framework"]
        )
        self.training_completed = Counter(
            "training_jobs_completed_total", "Total training jobs completed", ["framework", "status"]
        )
        self.inference_requests = Counter(
            "inference_requests_total", "Total inference requests", ["framework", "model_name"]
        )
        self.errors_total = Counter(
            "errors_total", "Total errors by component", ["component", "type"]
        )
        self.training_epoch_duration = Histogram(
            "training_epoch_duration_seconds", "Training epoch duration", ["framework"]
        )
        self.inference_latency = Histogram(
            "inference_latency_seconds", "Inference latency", ["framework", "model_name"]
        )
        self.active_training = Gauge(
            "active_training_jobs", "Number of active training jobs", ["framework"]
        )

    def start_training_job(self, framework: str, config: Optional[Dict[str, Any]] = None) -> str:
        training_id = uuid.uuid4().hex
        self.training_started.labels(framework=framework).inc()
        self.active_training.labels(framework=framework).inc()

        self.training_jobs[training_id] = {
            "id": training_id,
            "framework": framework,
            "status": "running",
            "config": config or {},
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "progress": {
                "current_epoch": 0,
                "total_epochs": 0,
                "metrics": {},
            },
            "history": {},
        }
        logger.info(f"Training job started: {framework} id={training_id}")
        return training_id

    def update_training_progress(
        self,
        training_id: str,
        current_epoch: int,
        total_epochs: int,
        metrics: Dict[str, Any],
        framework: Optional[str] = None,
    ) -> None:
        job = self.training_jobs.get(training_id)
        if not job:
            logger.warning(f"update_training_progress: unknown job {training_id}")
            return
        job["updated_at"] = datetime.utcnow().isoformat()
        job["progress"]["current_epoch"] = current_epoch
        job["progress"]["total_epochs"] = total_epochs
        job["progress"]["metrics"] = metrics
        if framework:
            self.training_epoch_duration.labels(framework=framework).observe(
                float(metrics.get("epoch_duration", 0.0))
            )

    def complete_training_job(self, training_id: str, history: Dict[str, Any], status: str = "success") -> None:
        job = self.training_jobs.get(training_id)
        if not job:
            logger.warning(f"complete_training_job: unknown job {training_id}")
            return
        job["status"] = status
        job["history"] = history
        job["updated_at"] = datetime.utcnow().isoformat()
        self.training_completed.labels(framework=job["framework"], status=status).inc()
        self.active_training.labels(framework=job["framework"]).dec()
        logger.info(f"Training job completed: id={training_id} status={status}")

    def log_prediction(self, framework: str, model_name: str, latency_seconds: float, result: Any) -> None:
        self.inference_requests.labels(framework=framework, model_name=model_name).inc()
        self.inference_latency.labels(framework=framework, model_name=model_name).observe(latency_seconds)
        logger.info(
            f"Inference: framework={framework} model={model_name} latency={latency_seconds:.4f}s"
        )

    def log_text_analysis(self, task: str, model_name: str, num_texts: int, results: Any) -> None:
        # Treat text analysis as inference for metrics purposes
        self.inference_requests.labels(framework="huggingface", model_name=model_name).inc(num_texts)
        logger.info(
            f"Text analysis: task={task} model={model_name} count={num_texts}"
        )

    def log_error(self, component: str, error_type: str, message: str) -> None:
        self.errors_total.labels(component=component, type=error_type).inc()
        logger.error(f"{component} error ({error_type}): {message}")

    def get_platform_metrics(self) -> Dict[str, Any]:
        return {
            "active_training_jobs": sum(g._value.get() for g in self.active_training._metrics.values()),
            "total_training_started": sum(c._value.get() for c in self.training_started._metrics.values()),
            "total_training_completed": sum(c._value.get() for c in self.training_completed._metrics.values()),
            "total_inference_requests": sum(c._value.get() for c in self.inference_requests._metrics.values()),
            "total_errors": sum(c._value.get() for c in self.errors_total._metrics.values()),
        }

    def get_job(self, training_id: str) -> Optional[Dict[str, Any]]:
        return self.training_jobs.get(training_id)

    def get_job_history(self, training_id: str) -> Optional[Dict[str, Any]]:
        job = self.training_jobs.get(training_id)
        return job.get("history") if job else None

    def cleanup_old_jobs(self, older_than_hours: int = 24) -> int:
        cutoff = datetime.utcnow() - timedelta(hours=older_than_hours)
        to_delete = [jid for jid, job in self.training_jobs.items() if datetime.fromisoformat(job["updated_at"]) < cutoff]
        for jid in to_delete:
            del self.training_jobs[jid]
        return len(to_delete)