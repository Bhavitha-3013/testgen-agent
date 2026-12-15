"""Where tests actually run.

DockerRunner (the default when Docker is available) runs pytest in a throwaway
container:
  - the repo is mounted READ-ONLY, so test code can't change source files
  - no network (`--network none`)
  - memory / CPU / process limits, and a hard timeout
  - runs as a non-root user
Reports are written to a separate temporary folder that is mounted read-write.

LocalRunner runs the same pytest command on your machine, with no isolation.
It's a fallback for when Docker isn't installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from harness.results import TestReport, parse_reports

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE = "testpilot-sandbox:1"
DOCKERFILE_DIR = PROJECT_ROOT / "sandbox"
DEFAULT_TIMEOUT = 120
MAX_OUTPUT_CHARS = 4_000

COVERAGERC = """\
[run]
relative_files = True
omit =
    tests/*
    */tests/*
    test_*.py
    */test_*.py
    conftest.py
    */conftest.py
    setup.py

[json]
show_contexts = True
"""


class SandboxError(Exception):
    """The sandbox itself could not run (not a test failure)."""


def _tail(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else "...\n" + text[-limit:]


def pytest_args(test_paths: list[str], out: str, contexts: bool = False) -> list[str]:
    """pytest arguments shared by both runners. `out` is the report folder.

    contexts=True records which test covered each line (used to judge each test's value).
    """
    return [
        *test_paths, "-q", "--tb=short", "--no-header", "-p", "no:cacheprovider",
        "--rootdir=.", "-o", "addopts=",  # ignore the repo's own pytest options (they may add conflicting flags)
        "--json-report", f"--json-report-file={out}/report.json",
        "--json-report-omit", "log", "streams", "warnings", "keywords",
        "--cov=.", f"--cov-config={out}/.coveragerc",
        f"--cov-report=json:{out}/coverage.json", "--cov-report=",
        *(["--cov-context=test"] if contexts else []),
    ]


class Runner:
    name = "base"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self.extra_omit: list[str] = []  # source files to leave out of coverage

    def run(self, repo_root: Path, test_path: str | list[str], contexts: bool = False) -> TestReport:
        paths = [test_path] if isinstance(test_path, str) else list(test_path)
        with tempfile.TemporaryDirectory(prefix="testpilot-") as tmp:
            out_dir = Path(tmp)
            omit = "".join(f"    {p}\n" for p in self.extra_omit)
            (out_dir / ".coveragerc").write_text(COVERAGERC.replace("    setup.py\n", "    setup.py\n" + omit),
                                                 encoding="utf-8")
            if os.name != "nt":
                os.chmod(out_dir, 0o777)  # container user must be able to write reports
            args = pytest_args(paths, self._out_path(out_dir), contexts)
            exit_code, output, timed_out = self._execute(Path(repo_root), args, out_dir)
            return parse_reports(out_dir, exit_code, _tail(output), timed_out, self.name)

    def _out_path(self, out_dir: Path) -> str:
        return out_dir.as_posix()

    def _execute(self, repo_root: Path, args: list[str], out_dir: Path) -> tuple[int, str, bool]:
        raise NotImplementedError


class LocalRunner(Runner):
    """Runs pytest directly on this machine. No isolation."""

    name = "local (no sandbox)"

    def _execute(self, repo_root, args, out_dir):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo_root), str(repo_root / "src"),
                                                          env.get("PYTHONPATH")]))
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
                   COVERAGE_FILE=str(out_dir / ".coverage"))
        cmd = [sys.executable, "-m", "pytest", *args]
        try:
            proc = subprocess.run(cmd, cwd=repo_root, env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            return -1, str(exc.stdout or ""), True
        return proc.returncode, proc.stdout + proc.stderr, False


class DockerRunner(Runner):
    """Runs pytest inside a locked-down Docker container."""

    name = "docker"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT, image: str = IMAGE,
                 memory: str = "512m", cpus: str = "1") -> None:
        super().__init__(timeout)
        self.image, self.memory, self.cpus = image, memory, cpus
        self._image_ready = False

    @staticmethod
    def available() -> bool:
        if not shutil.which("docker"):
            return False
        try:
            return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False

    def ensure_image(self, log=print) -> None:
        if self._image_ready:
            return
        exists = subprocess.run(["docker", "image", "inspect", self.image],
                                capture_output=True).returncode == 0
        if not exists:
            log(f"Building sandbox image {self.image} (first run only, takes a minute)...")
            proc = subprocess.run(["docker", "build", "-t", self.image, str(DOCKERFILE_DIR)],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                raise SandboxError("docker build failed:\n" + _tail(proc.stdout + proc.stderr))
        self._image_ready = True

    def _out_path(self, out_dir: Path) -> str:
        return "/out"

    def command(self, repo_root: Path, args: list[str], out_dir: Path, name: str) -> list[str]:
        return [
            "docker", "run", "--rm", "--name", name,
            "--network", "none",
            "--memory", self.memory, "--cpus", self.cpus, "--pids-limit", "256",
            "--read-only", "--tmpfs", "/tmp:rw,size=64m",
            "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
            "--mount", f"type=bind,source={repo_root.resolve()},target=/repo,readonly",
            "--mount", f"type=bind,source={out_dir.resolve()},target=/out",
            "-e", "PYTHONPATH=/repo:/repo/src", "-e", "COVERAGE_FILE=/out/.coverage",
            "-e", "HOME=/tmp",
            "-w", "/repo",
            self.image,
            "python", "-m", "pytest", *args,
        ]

    def _execute(self, repo_root, args, out_dir):
        self.ensure_image()
        name = f"testpilot-{uuid.uuid4().hex[:12]}"
        cmd = self.command(repo_root, args, out_dir, name)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "kill", name], capture_output=True)
            return -1, str(exc.stdout or ""), True
        output = proc.stdout + proc.stderr
        if proc.returncode == 125:  # docker itself failed, not pytest
            raise SandboxError("docker run failed:\n" + _tail(output))
        return proc.returncode, output, False


def make_runner(kind: str = "auto", timeout: int = DEFAULT_TIMEOUT, warn=print) -> Runner:
    """kind: 'docker', 'local', or 'auto' (Docker if it's running, else local with a warning)."""
    if kind == "local":
        return LocalRunner(timeout)
    if kind == "docker" or DockerRunner.available():
        if kind == "docker" and not DockerRunner.available():
            raise SandboxError("Docker is not running. Start Docker Desktop, or use --sandbox local.")
        return DockerRunner(timeout)
    warn("WARNING: Docker is not running, so tests run on your machine with no sandbox. "
         "Start Docker Desktop to run them safely.")
    return LocalRunner(timeout)
