import time
from typing import Dict

class RateLimiter:
    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
        self.user_requests: Dict[str, list] = {}

    def is_allowed(self, user_id: str) -> bool:
        """
        Simple sliding window rate limiter.
        In production, this should use Redis.
        """
        now = time.time()
        if user_id not in self.user_requests:
            self.user_requests[user_id] = []
        
        # Filter requests in the last 60 seconds
        self.user_requests[user_id] = [req for req in self.user_requests[user_id] if now - req < 60]
        
        if len(self.user_requests[user_id]) >= self.requests_per_minute:
            return False
        
        self.user_requests[user_id].append(now)
        return True

limiter = RateLimiter()
