import json
import logging
from typing import Any, Optional

import redis

from config import settings

logger = logging.getLogger(__name__)

class RedisCache:
    def __init__(self, url: Optional[str] = None):
        self.url = url or getattr(settings, "REDIS_URL", "redis://localhost:6379/0")
        try:
            self.client = redis.Redis.from_url(self.url, decode_responses=True)
            self.client.ping()
            logger.info(f"Connected to Redis at {self.url}")
        except Exception as e:
            logger.warning(f"Redis unavailable: {e}")
            self.client = None

    def set(self, key: str, value: Any, expire_seconds: Optional[int] = None) -> bool:
        if not self.client:
            return False
        data = json.dumps(value)
        return bool(self.client.set(key, data, ex=expire_seconds))

    def get(self, key: str) -> Optional[Any]:
        if not self.client:
            return None
        data = self.client.get(key)
        return json.loads(data) if data else None

    def delete(self, key: str) -> int:
        if not self.client:
            return 0
        return int(self.client.delete(key))

    def exists(self, key: str) -> bool:
        if not self.client:
            return False
        return bool(self.client.exists(key))