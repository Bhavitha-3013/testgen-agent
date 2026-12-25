"""TestPilot in your browser, on your own computer.

    python web.py                  # opens http://127.0.0.1:8765
    python web.py --port 9000      # if 8765 is taken

The landing page opens with a box for your code; the full app is at /app/. It uses the key in your
.env file and your Docker, exactly like cli.py. Only this computer can open the page.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import importlib.util
import io
import json
import os
import shutil
import sys
import threading
import webbrowser
import zipfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from harness import env
from harness.providers import FREE_PROVIDERS, PROVIDERS
from harness.sandbox import DockerRunner
from harness.webjobs import (DEMO_REPO, InputError, Job, check_code, check_module_name,
                             save_project)

MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".woff2": "font/woff2",
        ".webp": "image/webp"}


def static_files(folder: str, prefix: str) -> dict[str, Path]:
    """URL -> file, for the known file types in `folder`. Nothing outside this list is served."""
    root = env.PROJECT_ROOT / folder
    return {prefix + p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.suffix in MIME}


# The landing page (site/) is the front door; the app (webui/) lives under /app/.
STATIC = {**static_files("site", "/"), **static_files("webui", "/app/")}
STATIC["/"], STATIC["/app/"] = STATIC["/index.html"], STATIC["/app/index.html"]
EXAMPLE = env.PROJECT_ROOT / "examples" / "shipping" / "shipping.py"
MAX_BODY = 40_000_000
TOKEN_LIMITS = {"small": 30_000, "normal": 90_000, "large": 180_000}  # Groq's free day is 200,000


class App:
    """What the server remembers: its settings and the latest run (one at a time)."""

    def __init__(self, provider: str = "groq", sandbox: str = "docker",
                 runs_dir: Path | None = None, cli: list[str] | None = None) -> None:
        self.provider, self.sandbox, self.cli = provider, sandbox, cli
        self.runs_dir = (runs_dir or env.PROJECT_ROOT / "runs" / "web").resolve()
        self.job: Job | None = None
        self._lock = threading.Lock()

    def setup(self) -> dict:
        """Is everything ready? Read fresh each time, so "Check again" sees a new key at once."""
        path, values = env.read_env_file()
        key_var, key_url = env.KEY_VARS.get(self.provider, ("", ""))
        has_key = not key_var or bool(os.environ.get(key_var, "").strip() or values.get(key_var))
        return {
            "provider": self.provider, "free": self.provider in FREE_PROVIDERS,
            "key_ok": has_key, "key_var": key_var, "key_url": key_url,
            "env_exists": path is not None,
            # Notepad likes to add .txt, and Windows hides it
            "env_txt": path is None and (env.PROJECT_ROOT / ".env.txt").is_file(),
            "project_folder": str(env.PROJECT_ROOT),
            "packages_ok": all(importlib.util.find_spec(m) for m in ("openai", "pytest")),
            "sandbox": self.sandbox,
            "docker_ok": self.sandbox == "local" or DockerRunner.available(),
        }

    def start(self, body: dict) -> Job:
        with self._lock:
            if self.job and self.job.state == "running":
                raise InputError("A run is already going. Wait for it to finish, or stop it first.")
            folder = self._new_folder()
            try:
                self.job = self._start(body, folder)
            except Exception:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            return self.job

    def _new_folder(self) -> Path:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        n = 1
        while True:
            folder = self.runs_dir / (stamp if n == 1 else f"{stamp}-{n}")
            try:
                folder.mkdir(parents=True)
                return folder
            except FileExistsError:
                n += 1

    def _start(self, body: dict, folder: Path) -> Job:
        mode, repo = body.get("mode"), folder / "project"
        if mode == "demo":
            shutil.copytree(DEMO_REPO, repo, ignore=shutil.ignore_patterns("tests", "__pycache__"))
            return Job(folder, repo, ["--provider", "demo", "--sandbox", self.sandbox],
                       "shipping.py", True, self.cli)
        if mode == "paste":
            code = str(body.get("code", "")).replace("\r\n", "\n")
            title = check_module_name(str(body.get("name", "")))
            check_code(code)
            files = {title: code.encode("utf-8")}
        elif mode == "folder":
            title = str(body.get("name") or "folder")[:100]
            try:
                files = {str(f["path"]): base64.b64decode(f["data"], validate=True) for f in body["files"]}
            except (KeyError, TypeError, binascii.Error):
                raise InputError("The folder couldn't be read. Choose it again.") from None
        else:
            raise InputError("Paste code or choose a folder first.")
        save_project(files, repo)
        limit = TOKEN_LIMITS.get(body.get("size"), TOKEN_LIMITS["normal"])
        return Job(folder, repo, ["--provider", self.provider, "--sandbox", self.sandbox,
                                  "--max-tokens", str(limit)], title, False, self.cli)

    def tests_zip(self) -> bytes | None:
        job = self.job
        if not job or not job.result or not job.result["tests"]:
            return None
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for t in job.result["tests"]:
                z.writestr(t["file"], t["content"])
        return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version = "TestPilot"

    @property
    def app(self) -> App:
        return self.server.app

    def log_message(self, *args) -> None:
        pass  # the page polls every second; don't fill the PowerShell window

    def _allowed(self) -> bool:
        """Other websites open in the same browser must not be able to use this server."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin is None or origin in {f"http://{h}" for h in hosts})

    def _send(self, status: int, body: bytes, kind: str, **headers: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def _page(self, path: Path, status: int = 200) -> None:
        body = path.read_bytes()
        if path.name == "index.html":
            # tells the landing page that the agent is here, so it shows its code box
            body = body.replace(b'<html lang="en">', b'<html lang="en" data-live>', 1)
        self._send(status, body, MIME[path.suffix])

    def _json(self, data, status: int = 200) -> None:
        self._send(status, json.dumps(data).encode("utf-8"), "application/json")

    def do_GET(self) -> None:
        if not self._allowed():
            return self._json({"error": "not allowed"}, 403)
        url = urlsplit(self.path)
        if url.path in STATIC:
            return self._page(STATIC[url.path])
        if url.path == "/app":
            return self._send(302, b"", "text/plain", Location="/app/")
        if url.path == "/example.py":
            return self._send(200, EXAMPLE.read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/api/setup":
            return self._json(self.app.setup())
        if url.path == "/api/job":
            since = parse_qs(url.query).get("since", ["0"])[0]
            job = self.app.job
            return self._json(job.snapshot(int(since) if since.isdecimal() else 0) if job else None)
        if url.path == "/api/source":
            return self._json(self.app.job.sources if self.app.job else [])
        if url.path == "/api/tests.zip" and (data := self.app.tests_zip()):
            return self._send(200, data, "application/zip",
                              Content_Disposition='attachment; filename="testpilot-tests.zip"')
        if url.path.startswith("/api/"):
            return self._json({"error": "not found"}, 404)
        self._page(STATIC["/404.html"], 404)

    def do_POST(self) -> None:
        # A JSON content type can't be sent by another site without the browser asking us first.
        if not self._allowed() or self.headers.get("Content-Type") != "application/json":
            return self._json({"error": "not allowed"}, 403)
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > MAX_BODY:
            self.close_connection = True
            return self._json({"error": "This folder is too big. Choose the folder that holds just "
                                        "your code."}, 413)
        try:
            body = json.loads(self.rfile.read(int(length)) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._json({"error": "The request couldn't be read."}, 400)
        try:
            if self.path == "/api/run":
                answer, status = self.app.start(body).snapshot(), 200
            elif self.path == "/api/stop":
                if self.app.job:
                    self.app.job.stop()
                answer, status = {"ok": True}, 200
            else:
                answer, status = {"error": "not found"}, 404
        except InputError as exc:
            answer, status = {"error": str(exc)}, 400
        except OSError as exc:
            message = f"The run couldn't {'stop' if self.path == '/api/stop' else 'start'}: {exc}"
            print(message, file=sys.stderr, flush=True)
            answer, status = {"error": message}, 500
        # Outside the try: a browser that has left also raises OSError, and that isn't a failed run.
        self._json(answer, status)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let two copies share one port and split the requests.
    allow_reuse_address = os.name != "nt"

    def __init__(self, port: int, app: App) -> None:
        self.app = app
        super().__init__(("127.0.0.1", port), Handler)  # 127.0.0.1: not reachable from the network

    def handle_error(self, request, client_address) -> None:
        # The page was refreshed or closed before its answer was ready. Runs carry on without it.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Open TestPilot as a page in your browser.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--provider", choices=[x for x in PROVIDERS if x not in ("scripted", "demo")], default="groq")
    p.add_argument("--sandbox", choices=("docker", "local"), default="docker",
                   help="local runs AI-written tests directly on your computer, with no protection")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = p.parse_args(argv)
    url = f"http://127.0.0.1:{args.port}"
    try:
        server = Server(args.port, App(args.provider, args.sandbox))
    except OSError:
        print(f"Port {args.port} is already in use. If TestPilot is already running, open {url}\n"
              f"If not, start it on another port: python web.py --port {args.port + 1}", file=sys.stderr)
        return 1
    print(f"TestPilot is running at {url}\nKeep this window open. Press Ctrl+C here to stop it.",
          flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if server.app.job:
            server.app.job.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
