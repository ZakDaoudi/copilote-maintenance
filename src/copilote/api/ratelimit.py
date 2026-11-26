"""Limiteur de débit en mémoire : protège le budget Azure OpenAI d'un usage abusif.

Deux plafonds : par adresse IP sur une fenêtre glissante, et global par jour. Suffisant pour
une instance unique (en multi-instances, il faudrait un stockage partagé type Redis).
"""

import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime


class RateLimiter:
    def __init__(self, per_ip: int, window_s: int, daily: int):
        self.per_ip = per_ip
        self.window_s = window_s
        self.daily = daily
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._day = ""
        self._day_count = 0
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        """Renvoie (autorisé, secondes avant nouvel essai)."""
        now = time.monotonic()
        today = datetime.now(UTC).date().isoformat()
        with self._lock:
            if today != self._day:
                self._day, self._day_count = today, 0
            if self._day_count >= self.daily:
                return False, 3600
            hits = self._hits[key]
            while hits and now - hits[0] > self.window_s:
                hits.popleft()
            if len(hits) >= self.per_ip:
                return False, int(self.window_s - (now - hits[0])) + 1
            hits.append(now)
            self._day_count += 1
            return True, 0
