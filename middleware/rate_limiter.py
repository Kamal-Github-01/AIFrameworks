import time
from typing import Dict, Tuple

class RateLimiter:
    """Token bucket rate limiter keyed by (client, action)."""

    def __init__(self, rate_limits: Dict[str, Dict[str, int]]):
        self.rate_limits = rate_limits
        self.buckets: Dict[Tuple[str, str], Dict[str, float]] = {}

    async def check_limit(self, client_id: str, action: str) -> bool:
        conf = self.rate_limits.get(action) or self.rate_limits.get("default") or {"rpm": 60, "burst": 10}
        now = time.time()
        key = (client_id, action)
        bucket = self.buckets.get(key, {"tokens": conf["burst"], "last": now})
        # refill tokens based on rpm
        rate_per_sec = conf["rpm"] / 60.0
        elapsed = now - bucket["last"]
        bucket["tokens"] = min(conf["burst"], bucket["tokens"] + elapsed * rate_per_sec)
        bucket["last"] = now
        if bucket["tokens"] >= 1.0:
            bucket["tokens"] -= 1.0
            self.buckets[key] = bucket
            return True
        self.buckets[key] = bucket
        return False

    def get_retry_after(self) -> float:
        return 1.0  # simple hint in seconds