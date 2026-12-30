"""POST /api/chat  {"question": "...", "history": [{"question": "...", "answer": "..."}]}  ->  {"answer": "...", "sources": [...], "mode": "..."}"""
import json
import logging
import sys
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.answer import answer_question  # noqa: E402
from rag.memory import clean_history  # noqa: E402

logger = logging.getLogger(__name__)

MAX_QUESTION_LENGTH = 200
MAX_BODY_BYTES = 8000   # a question plus the last two turns
REQUESTS_PER_MINUTE = 10
# Kept in memory, so each server copy counts separately. The Vercel Firewall rule is the main limit.
_recent: dict[str, deque] = defaultdict(deque)


def too_many_requests(visitor: str) -> bool:
    now = time.monotonic()
    if len(_recent) > 5000:
        _recent.clear()
    times = _recent[visitor]
    while times and now - times[0] > 60:
        times.popleft()
    if len(times) >= REQUESTS_PER_MINUTE:
        return True
    times.append(now)
    return False


class handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(405, {"error": "Please send a POST request."})

    def do_POST(self):
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            return self._send(403, {"error": "This chat only works on Divyam's site."})

        visitor = (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()
        if too_many_requests(visitor):
            return self._send(429, {"error": "That's a lot of questions! Please wait a minute and try again."})

        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            question = body["question"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self._send(400, {"error": "Please type a question."})
        question = " ".join(question.split())
        if len(question) > MAX_QUESTION_LENGTH:
            return self._send(400, {"error": f"Please keep questions under {MAX_QUESTION_LENGTH} characters."})

        try:
            history = clean_history(body.get("history"), MAX_QUESTION_LENGTH)
            self._send(200, answer_question(question, history))
        except Exception:
            logger.exception("Chat failed")
            self._send(500, {"error": "Something went wrong on my side. Please try again, or email Divyam."})
