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

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from harness.results import TestReport, parse_reports

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE = "testpilot-sandbox:3"  # bump when the Dockerfile changes, so it gets rebuilt
DOCKERFILE_DIR = PROJECT_ROOT / "sandbox"
DEFAULT_TIMEOUT = 120     # whole pytest run
PER_TEST_TIMEOUT = 10     # one test (pytest-timeout); stops sleeps / endless loops early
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
    noxfile.py
    docs/*
    doc/*
    examples/*
    benchmarks/*
    scripts/*

[json]
show_contexts = True
"""


MUTATION_TIMEOUT = 2400  # Docker Desktop on Windows can be slow


def mutmut_config(repo_root: Path, modules: list[str]) -> str:
    """A [mutmut] section that mutates only `modules`.

    mutmut copies whole source folders, so we point it at each module's top folder and list
    every other .py file in those folders under do_not_mutate.
    """
    roots = sorted({m.split("/")[0] if m.split("/")[0] != "src" else "/".join(m.split("/")[:2])
                    for m in modules})
    others = []
    for root in roots:
        base = repo_root / root
        if base.is_dir():
            others += [p.relative_to(repo_root).as_posix() for p in sorted(base.rglob("*.py"))
                       if p.relative_to(repo_root).as_posix() not in modules]
    lines = ["", "[mutmut]", "source_paths ="] + [f"    {r}" for r in roots]
    if others:
        lines += ["do_not_mutate ="] + [f"    {o}" for o in others]
    # `-o pythonpath=`: a repo's pytest config may add its src/ folder to sys.path (semver's
    # .pytest.ini has `pythonpath = src tests`); tests then import the original code instead of
    # mutmut's mutated copy, and no mutant is ever tested.
    lines += ["pytest_add_cli_args =", "    -p", "    no:cacheprovider", "    -o", "    addopts=",
              "    -o", "    pythonpath=",
              "pytest_add_cli_args_test_selection =", "    tests/", ""]
    return "\n".join(lines)


def parse_mutation_output(output: str) -> dict | None:
    """Pull the JSON stats that `mutmut export-cicd-stats` saved (we cat it at the end)."""
    start = output.rfind("{\n")
    if start == -1:
        return None
    try:
        stats = json.loads(output[start:output.rfind("}") + 1])
    except json.JSONDecodeError:
        return None
    # mutants mutmut actually reached a verdict on; if it's 0, mutmut didn't really run
    checked = sum(stats.get(k, 0) for k in ("killed", "survived", "no_tests", "timeout", "suspicious",
                                            "segfault"))
    stats["checked"] = checked
    stats["score"] = round(100.0 * stats.get("killed", 0) / checked, 1) if checked else None
    return stats


SURVIVOR_MARK = "=====TESTPILOT-SURVIVOR====="


def parse_survivors(output: str) -> list[dict]:
    """[{"name": ..., "status": "survived"|"no tests", "diff": ...}] from mutmut show blocks."""
    out = []
    for block in output.split(SURVIVOR_MARK)[1:]:
        lines = block.strip().splitlines()
        if not lines or not lines[0].startswith("# "):
            continue
        name, _, status = lines[0][2:].partition(": ")
        diff = []
        for line in lines[1:]:
            if line.startswith("{") or line.startswith("Saved CI/CD"):
                break  # the stats JSON that follows the last block
            diff.append(line)
        out.append({"name": name.strip(), "status": status.strip(), "diff": "\n".join(diff).strip()})
    return out


def mutation_on_passing_tests(runner: "Runner", repo_root: Path, modules: list[str],
                              survivors: int = 0, log=print) -> dict:
    """mutmut needs a suite with no failures, so failing tests are left out (in a copy)."""
    from harness.quality import remove_tests, split_nodeid  # avoid an import cycle

    report = runner.run(repo_root, ".")
    if not report.failures:
        return runner.mutation_test(repo_root, modules, survivors=survivors)
    with tempfile.TemporaryDirectory(prefix="testpilot-mut-") as tmp:
        copy = Path(tmp) / "repo"
        shutil.copytree(repo_root, copy)
        failing: dict[str, set[str]] = {}
        for f in report.failures:
            file, test = split_nodeid(f.test)
            failing.setdefault(file, set()).add(test)
        for file, tests in failing.items():
            path = copy / file
            if not path.exists():
                continue
            if "" in tests:
                path.unlink()
            else:
                remove_tests(path, tests)
        log(f"  (left out {sum(len(t) for t in failing.values())} failing tests for mutation testing)")
        return runner.mutation_test(copy, modules, survivors=survivors)


class SandboxError(Exception):
    """The sandbox itself could not run (not a test failure)."""


def _tail(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else "...\n" + text[-limit:]


def pytest_args(test_paths: list[str], out: str, contexts: bool = False,
                src_layout: bool = False, per_test_timeout: bool = True) -> list[str]:
    """pytest arguments shared by both runners. `out` is the report folder.

    contexts=True records which test covered each line (used to judge each test's value).
    """
    return [
        *test_paths, "-q", "--tb=short", "--no-header", "-p", "no:cacheprovider",
        "--rootdir=.", "-o", "addopts=",  # ignore the repo's own pytest options (they may add conflicting flags)
        # one test file that fails to import must not stop every other test from running
        "--continue-on-collection-errors",
        "--json-report", f"--json-report-file={out}/report.json",
        "--json-report-omit", "log", "streams", "warnings", "keywords",
        "--cov=.",
        # coverage only lists never-imported files inside packages; src/ itself isn't one,
        # so without this a src/ layout repo with no tests looks like it has no code at all
        *(["--cov=src"] if src_layout else []),
        f"--cov-config={out}/.coveragerc",
        f"--cov-report=json:{out}/coverage.json", "--cov-report=",
        *(["--cov-context=test"] if contexts else []),
        *([f"--timeout={PER_TEST_TIMEOUT}"] if per_test_timeout else []),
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
            args = pytest_args(paths, self._out_path(out_dir), contexts,
                               src_layout=(Path(repo_root) / "src").is_dir(),
                               per_test_timeout=self.has_timeout_plugin)
            exit_code, output, timed_out = self._execute(Path(repo_root), args, out_dir)
            return parse_reports(out_dir, exit_code, _tail(output), timed_out, self.name)

    def _out_path(self, out_dir: Path) -> str:
        return out_dir.as_posix()

    def mutation_test(self, repo_root: Path, modules: list[str],
                      timeout: int = MUTATION_TIMEOUT, survivors: int = 0) -> dict | None:
        """Run mutmut on `modules` against the repo's tests/ folder. Returns its stats + score.

        survivors > 0 also returns up to that many mutants no test caught, as diffs, under
        stats["survivors"] (survived first, then mutants in code no test runs).
        """
        raise SandboxError("mutation testing needs Docker (mutmut doesn't run natively on Windows)")

    def _execute(self, repo_root: Path, args: list[str], out_dir: Path) -> tuple[int, str, bool]:
        raise NotImplementedError


class LocalRunner(Runner):
    """Runs pytest directly on this machine. No isolation."""

    name = "local (no sandbox)"
    has_timeout_plugin = importlib.util.find_spec("pytest_timeout") is not None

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


JOB_LABEL = "testpilot.job"


def job_label_args() -> list[str]:
    """The local web page sets TESTPILOT_JOB, so its Stop button can find this run's containers."""
    job = os.environ.get("TESTPILOT_JOB")
    return ["--label", f"{JOB_LABEL}={job}"] if job else []


class DockerRunner(Runner):
    """Runs pytest inside a locked-down Docker container."""

    name = "docker"
    has_timeout_plugin = True  # installed in the image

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
            "docker", "run", "--rm", "--name", name, *job_label_args(),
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

    def mutation_test(self, repo_root, modules, timeout=MUTATION_TIMEOUT, survivors=0):
        """mutmut needs to write files, so it works on a copy of the repo inside the container."""
        self.ensure_image()
        name = f"testpilot-mut-{uuid.uuid4().hex[:12]}"
        show = ""
        if survivors:
            # print each uncaught mutant's diff between markers, BEFORE the stats JSON
            show = (f'&& (mutmut results 2>/dev/null | grep ": survived" ; '
                    f'mutmut results 2>/dev/null | grep ": no tests") | head -n {int(survivors)} '
                    f'| cut -d: -f1 | while read m; do echo "{SURVIVOR_MARK}"; mutmut show "$m"; done ')
        script = ('cp -r /repo /work/r && cd /work/r && printf "%s" "$MUTMUT_CFG" >> setup.cfg '
                  '&& (mutmut run --max-children 2 > /work/run.log 2>&1; tail -c 2000 /work/run.log) '
                  + show +
                  '&& mutmut export-cicd-stats > /dev/null && echo && cat mutants/mutmut-cicd-stats.json')
        cmd = [
            "docker", "run", "--rm", "--name", name, *job_label_args(), "--network", "none",
            "--memory", "1g", "--cpus", "2", "--pids-limit", "512",
            "--read-only", "--tmpfs", "/tmp:rw,size=128m", "--tmpfs", "/work:rw,exec,size=512m,mode=1777",
            "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
            "--mount", f"type=bind,source={Path(repo_root).resolve()},target=/repo,readonly",
            "-e", "HOME=/tmp", "-e", f"MUTMUT_CFG={mutmut_config(Path(repo_root), modules)}",
            "-w", "/work", self.image, "sh", "-c", script,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            raise SandboxError(f"mutation testing timed out after {timeout}s") from None
        stats = parse_mutation_output(proc.stdout)
        if stats is not None:
            stats["survivors"] = parse_survivors(proc.stdout)
        if stats is None or stats["score"] is None:
            raise SandboxError("mutmut didn't test any mutants (often a test that changes "
                               "sys.path or imports a copy of the code):\n" +
                               _tail(proc.stdout + proc.stderr, 2000))
        return stats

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
