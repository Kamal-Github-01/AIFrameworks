from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from config import RATE_LIMITS
from .rate_limiter import RateLimiter

class RateLimitingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self.limiter = RateLimiter(RATE_LIMITS)

    async def dispatch(self, request: Request, call_next):
        client = request.client.host if request.client else "unknown"
        action = "http"  # coarse global limit; websocket has its own
        allowed = await self.limiter.check_limit(client, action)
        if not allowed:
            return JSONResponse({"error": "Rate limit exceeded"}, status_code=429)
        return await call_next(request)