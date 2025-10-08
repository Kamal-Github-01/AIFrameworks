import json
import os
import threading
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

REGISTRY_DIR = os.path.join("models")
REGISTRY_FILE = os.path.join(REGISTRY_DIR, "registry.json")

class ModelRegistry:
    """Lightweight JSON-backed model registry for local development."""

    def __init__(self):
        os.makedirs(REGISTRY_DIR, exist_ok=True)
        self._lock = threading.Lock()
        if not os.path.exists(REGISTRY_FILE):
            with open(REGISTRY_FILE, "w") as f:
                json.dump({"models": []}, f)

    async def register_model(self, model_info: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            registry = self._read()
            model_id = f"model_{len(registry['models']) + 1}"
            entry = {
                "id": model_id,
                "created_at": datetime.utcnow().isoformat(),
                **model_info,
            }
            registry["models"].append(entry)
            self._write(registry)
            logger.info(f"Registered model: {entry}")
            return entry

    async def list_models(self) -> List[Dict[str, Any]]:
        return self._read()["models"]

    async def get_model(self, model_id: Optional[str] = None, training_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        models = self._read()["models"]
        for m in models:
            if model_id and m["id"] == model_id:
                return m
            if training_id and m.get("training_id") == training_id:
                return m
        return None

    async def update_metrics(self, training_id: str, metrics: Dict[str, Any]) -> bool:
        with self._lock:
            registry = self._read()
            updated = False
            for m in registry["models"]:
                if m.get("training_id") == training_id:
                    m["metrics"] = metrics
                    updated = True
                    break
            if updated:
                self._write(registry)
            return updated

    def _read(self) -> Dict[str, Any]:
        with open(REGISTRY_FILE, "r") as f:
            return json.load(f)

    def _write(self, data: Dict[str, Any]) -> None:
        with open(REGISTRY_FILE, "w") as f:
            json.dump(data, f, indent=2)