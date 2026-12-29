"""Run the site and the chat API together on your computer: http://localhost:8000

Put your key in a file called .env in the project folder (Git ignores it):
    GROQ_API_KEY=...
"""
import logging
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "api")]


def load_env() -> None:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.partition("=")
            if separator and not name.strip().startswith("#"):
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def make_handler():
    from chat import handler as chat

    class Handler(SimpleHTTPRequestHandler):
        _send = chat._send

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT), **kwargs)

        def do_GET(self):
            # Never serve hidden files such as .env or .git
            if any(part.startswith(".") for part in self.translate_path(self.path)[len(str(ROOT)):]
                   .replace("\\", "/").split("/")):
                return self.send_error(404)
            super().do_GET()

        def do_POST(self):
            chat.do_POST(self) if self.path == "/api/chat" else self.send_error(404)

    return Handler


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    load_env()
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"Open http://localhost:{port}   (Ctrl+C to stop)")
    print("LLM answers:", "on" if os.environ.get("GROQ_API_KEY") else "off, no GROQ_API_KEY, showing sections instead")
    ThreadingHTTPServer(("127.0.0.1", port), make_handler()).serve_forever()
