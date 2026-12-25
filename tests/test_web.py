"""The local web page: input checks, progress, and a real run through the HTTP server."""

import base64
import http.client
import io
import json
import os
import socket
import struct
import sys
import threading
import time
import zipfile

import pytest

import web
from harness import env, webjobs
from harness.webjobs import (InputError, Progress, check_code, check_module_name, clean_path,
                             save_project)


# ---- input checks
def test_module_name_gets_py_and_defaults():
    assert check_module_name(" cart ") == "cart.py"
    assert check_module_name("") == "my_code.py"


@pytest.mark.parametrize("name, message", [
    ("shopping cart.py", "letters, numbers"), ("../x.py", "letters, numbers"), ("2nd.py", "letters, numbers"),
    ("con.py", "letters, numbers"), ("test_cart.py", "looks like a test"), ("calendar.py", "my_calendar.py"),
])
def test_bad_module_names_are_explained(name, message):
    with pytest.raises(InputError, match=message):
        check_module_name(name)


@pytest.mark.parametrize("code, message", [
    ("  \n", "Paste some"), ("def f(:\n  pass", r"line 1"), ("x = 1\n", "no function"),
])
def test_bad_code_is_explained(code, message):
    with pytest.raises(InputError, match=message):
        check_code(code)


def test_paths_stay_inside_and_private_files_are_left_out():
    assert clean_path("pkg\\cart.py") == "pkg/cart.py"
    assert clean_path("data/prices.json") == "data/prices.json"
    for private in (".env", ".git/config", "venv/lib/x.py", "pkg/__pycache__/a.pyc", "server.pem"):
        assert clean_path(private) is None
    for bad in ("../x.py", "a/../../x.py", "/etc/x.py", "C:/x.py", "..\\x.py", ".git/../../x.py", "nul.py", ""):
        with pytest.raises(InputError):
            clean_path(bad)


def test_project_must_have_testable_code(tmp_path):
    with pytest.raises(InputError, match="no Python"):
        save_project({"a.txt": b"x"}, tmp_path / "a")
    with pytest.raises(InputError, match="only has tests"):
        save_project({"tests/test_a.py": b"x = 1"}, tmp_path / "b")
    with pytest.raises(InputError, match="needs numpy"):
        save_project({"a.py": b"import numpy\n"}, tmp_path / "c")


# ---- progress
def test_progress_follows_the_cli_output():
    p = Progress()
    p.feed("Drafting a one-shot test file for 1 module(s)...")
    p.feed("  llm: 900 in / 100 out tokens, $0.0000 (₹0.00), stop=stop")
    assert p.stage == "draft" and p.tokens == 1000
    p.feed("  ... pacing for the free tier's 8,000 tokens/minute: waiting 42s")
    assert 40 <= p.as_dict()["waiting_seconds"] <= 42
    p.feed("Baseline: 3 passed, coverage 50%")
    p.feed("Found 4 functions with untested lines in 1 modules.")
    p.feed("=== cart.py (1/2): total, Cart.add")
    state = p.as_dict()
    assert (state["stage"], state["waiting_seconds"], state["functions_started"]) == ("gaps", 0, 2)
    assert state["doing"] == "Writing tests for total, Cart.add in cart.py"
    assert state["current"] == {"file": "cart.py", "functions": ["total", "Cart.add"]}
    assert state["events"][-1] == {"stage": "gaps", "text": state["doing"]}
    p.feed("Checking which tests to keep (must pass AND add coverage)...")
    assert p.stage == "clean"


@pytest.mark.parametrize("line, message", [
    ("  draft a.py: skipped (AuthenticationError: Error code: 401 - {'error': ...})", "key was refused"),
    ("Run error: 1 steps; no test files written; tests never run. error: DailyLimitReached: "
     "The free daily limit for groq model 'x' is used up.", "Try again tomorrow"),
    ("Error: Docker is not running. Start Docker Desktop, or use --sandbox local.", "Docker Desktop"),
    ("Stopping: reached the budget (90,000 tokens).", "token budget"),
])
def test_errors_become_plain_advice(line, message):
    p = Progress()
    p.feed(line)
    p.feed(line)
    assert len(p.notes) == 1 and message in p.notes[0]


# ---- the server
@pytest.fixture
def serve(tmp_path):
    servers = []

    def make(cli=None):
        server = web.Server(0, web.App(sandbox="local", runs_dir=tmp_path / "runs", cli=cli))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)

        def call(method, path, body=None, **headers):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
            if body is not None:
                headers = {"Content-Type": "application/json", **headers}
            conn.request(method, path, None if body is None else json.dumps(body), headers)
            response = conn.getresponse()
            data = response.read()
            conn.close()
            is_json = response.getheader("Content-Type") == "application/json"
            return response.status, json.loads(data) if is_json else data
        return call
    yield make
    for server in servers:
        if server.app.job:
            server.app.job.stop()
        server.shutdown()
        server.server_close()


def wait_for(call, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        job = call("GET", "/api/job")[1]
        if job["state"] != "running":
            return job
        time.sleep(0.1)
    raise AssertionError("the run didn't finish")


def fake_cli(tmp_path, code):
    path = tmp_path / "fake_cli.py"
    path.write_text(code, encoding="utf-8")
    return [sys.executable, str(path)]


def test_demo_runs_end_to_end(serve, monkeypatch):
    monkeypatch.setattr(webjobs, "DEMO_DELAY", "0")
    call = serve()
    assert b"Run Test Agent" in call("GET", "/app/")[1]
    assert call("GET", "/api/job") == (200, None)
    assert call("POST", "/api/run", {"mode": "demo"})[0] == 200
    job = wait_for(call)
    result = job["result"]
    assert job["state"] == "done" and result["checked"] and result["kept"] == 9
    assert result["coverage_before"] == 0 and result["coverage_after"] == 100
    assert result["coverage"]["shipping.py"]["missing"] == []
    assert {r["test"].split("::")[1] for r in result["removed"]} == {
        "test_medium_parcel_price_is_rounded", "test_express_parcel"}
    assert [s["file"] for s in call("GET", "/api/source")[1]] == ["shipping.py"]
    assert [t["file"] for t in result["tests"]] == ["tests/test_shipping.py", "tests/test_shipping_draft.py"]
    status, data = call("GET", "/api/tests.zip")
    assert zipfile.ZipFile(io.BytesIO(data)).namelist() == ["tests/test_shipping.py", "tests/test_shipping_draft.py"]


def test_folder_is_copied_without_private_files_and_only_new_tests_are_shown(serve, tmp_path):
    cli = fake_cli(tmp_path, "import sys, pathlib\n"
                             "tests = pathlib.Path(sys.argv[1]) / 'tests'\n"
                             "(tests / 'test_new.py').write_text('def test_n(): assert 1 + 1 == 2')\n")
    call = serve(cli)
    files = {"cart.py": b"def f(): return 1", "tests/test_old.py": b"def test_o(): pass", ".env": b"KEY=secret"}
    body = {"mode": "folder", "name": "shop",
            "files": [{"path": p, "data": base64.b64encode(d).decode()} for p, d in files.items()]}
    assert call("POST", "/api/run", body)[0] == 200
    job = wait_for(call)
    assert [t["file"] for t in job["result"]["tests"]] == ["tests/test_new.py"]
    assert job["result"]["had_tests"]
    names = {p.name for p in (tmp_path / "runs").rglob("*") if p.is_file()}
    assert "cart.py" in names and ".env" not in names


def test_stop_and_one_run_at_a_time(serve, tmp_path):
    call = serve(fake_cli(tmp_path, "import time\nprint('Baseline: x', flush=True)\ntime.sleep(60)\n"))
    run = {"mode": "paste", "name": "cart.py", "code": "def f():\n    return 1\n"}
    assert call("POST", "/api/run", run)[0] == 200
    status, data = call("POST", "/api/run", run)
    assert status == 400 and "already going" in data["error"]
    assert call("POST", "/api/stop", {})[0] == 200
    assert wait_for(call, 15)["state"] == "stopped"


def test_failed_run_explains_itself(serve, tmp_path):
    call = serve(fake_cli(tmp_path, "print('Error: No API key for --provider groq.')\nraise SystemExit(2)\n"))
    call("POST", "/api/run", {"mode": "paste", "code": "def f():\n    return 1\n"})
    job = wait_for(call)
    assert job["state"] == "empty" and "no API key yet" in job["result"]["notes"][0]


def test_bad_input_starts_nothing(serve, tmp_path):
    call = serve()
    status, data = call("POST", "/api/run", {"mode": "paste", "code": "def f(:"})
    assert status == 400 and "line 1" in data["error"]
    assert call("GET", "/api/job")[1] is None
    assert not any((tmp_path / "runs").iterdir())


def test_landing_page_is_the_front_door_and_knows_the_agent_is_running(serve):
    call = serve()
    status, page = call("GET", "/")
    assert status == 200 and b"<html lang=\"en\" data-live>" in page and b'id="try-code"' in page
    assert b"data-live>" not in (env.PROJECT_ROOT / "site" / "index.html").read_bytes()  # static copy
    for path in ("/style.css", "/try.js", "/img/web-app.webp", "/app/app.js", "/app/highlight.js",
                 "/app/fonts/inter.woff2", "/example.py"):
        assert call("GET", path)[0] == 200, path
    assert call("GET", "/app")[0] == 302
    status, page = call("GET", "/nope")
    assert status == 404 and b"<html" in page


def test_other_websites_are_refused(serve):
    call = serve()
    assert call("GET", "/api/job", Host="evil.example")[0] == 403
    assert call("POST", "/api/run", {"mode": "demo"}, Origin="https://evil.example")[0] == 403
    assert call("POST", "/api/run", {"mode": "demo"}, **{"Content-Type": "text/plain"})[0] == 403
    assert call("GET", "/../.env")[0] == 404


def test_setup_sees_a_new_key_without_a_restart(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(env, "PROJECT_ROOT", tmp_path)
    app = web.App(sandbox="local")
    (tmp_path / ".env.txt").write_text("GROQ_API_KEY=abc")
    setup = app.setup()
    assert not setup["key_ok"] and setup["env_txt"]
    (tmp_path / ".env").write_text("GROQ_API_KEY=abc")
    setup = app.setup()
    assert setup["key_ok"] and "abc" not in json.dumps(setup)
    assert "GROQ_API_KEY" not in os.environ  # cli.py reads .env itself, so a changed key is used


@pytest.mark.parametrize("path", ["/api/run", "/api/stop"])
def test_browser_leaving_before_the_answer_is_not_an_error(tmp_path, monkeypatch, capfd, path):
    """Refreshing or closing the page while a run starts or stops: no traceback, no false failure."""
    asked, left, answered = threading.Event(), threading.Event(), threading.Event()

    class SlowJob:
        def snapshot(self):
            return {}

        def stop(self):
            asked.set()
            left.wait(5)
            time.sleep(0.2)  # let the closed connection arrive

    def slow_start(body):
        SlowJob().stop()
        return SlowJob()

    app = web.App(runs_dir=tmp_path / "runs", sandbox="local")
    app.job = SlowJob()
    monkeypatch.setattr(app, "start", slow_start)
    server = web.Server(0, app)
    done = server.shutdown_request
    monkeypatch.setattr(server, "shutdown_request", lambda request: (done(request), answered.set()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        with socket.create_connection(("127.0.0.1", port)) as browser:
            browser.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n"
                            "Content-Length: 2\r\n\r\n{}".encode())
            assert asked.wait(5)
            browser.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii" if os.name != "nt" else "hh", 1, 0))
        left.set()
        assert answered.wait(5)
        assert capfd.readouterr().err == ""
    finally:
        server.shutdown()
        server.server_close()


def test_a_run_that_cannot_start_says_why_on_the_page_and_in_the_window(serve, monkeypatch, capfd):
    call = serve()

    def broken(*args, **kwargs):
        raise PermissionError("Access is denied")

    monkeypatch.setattr(webjobs.subprocess, "Popen", broken)
    status, body = call("POST", "/api/run", {"mode": "demo"})
    assert status == 500 and "Access is denied" in body["error"]
    assert "Access is denied" in capfd.readouterr().err
