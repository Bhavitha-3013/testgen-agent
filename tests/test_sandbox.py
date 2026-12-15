"""Docker sandbox. The real-container tests are skipped when Docker isn't running."""

from pathlib import Path

import pytest

from harness.sandbox import DockerRunner, LocalRunner, make_runner

docker_only = pytest.mark.skipif(not DockerRunner.available(), reason="Docker is not running")


def test_docker_command_is_locked_down(tmp_path):
    cmd = DockerRunner().command(tmp_path, ["tests"], tmp_path, "testpilot-x")
    joined = " ".join(cmd)
    assert "--network none" in joined
    assert f"source={tmp_path.resolve()},target=/repo,readonly" in joined
    assert "--read-only" in cmd and "--memory" in cmd and "--pids-limit" in cmd
    assert "--cap-drop ALL" in joined


def test_local_runner_when_asked():
    assert isinstance(make_runner("local"), LocalRunner)


@docker_only
def test_docker_runs_tests_with_no_network_and_read_only_source(repo):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_sandbox_rules.py").write_text(
        "import pathlib, socket, pytest\n"
        "from calculator import add\n"
        "def test_add(): assert add(2, 2) == 4\n"
        "def test_cannot_edit_source():\n"
        "    with pytest.raises(OSError): pathlib.Path('calculator.py').write_text('x')\n"
        "def test_no_network():\n"
        "    with pytest.raises(OSError): socket.create_connection(('pypi.org', 443), timeout=3)\n")
    before = (repo / "calculator.py").read_text()
    report = DockerRunner(timeout=120).run(repo, "tests")
    assert report.ok, report.for_agent()
    assert report.passed == 3 and report.sandbox == "docker"
    assert report.coverage_percent is not None
    assert (repo / "calculator.py").read_text() == before


@docker_only
def test_docker_timeout(repo):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_slow.py").write_text("import time\ndef test_slow(): time.sleep(60)\n")
    assert DockerRunner(timeout=10).run(repo, "tests").timed_out


def test_mutation_stats_without_verdicts_have_no_score():
    from harness.sandbox import parse_mutation_output
    out = 'log...\n{\n    "killed": 0,\n    "survived": 0,\n    "no_tests": 0,\n    "total": 32\n}'
    assert parse_mutation_output(out)["score"] is None
    out = '{\n    "killed": 9,\n    "survived": 4,\n    "no_tests": 19,\n    "total": 32,\n    "skipped": 0\n}'
    stats = parse_mutation_output(out)
    assert stats["score"] == 28.1 and stats["checked"] == 32
