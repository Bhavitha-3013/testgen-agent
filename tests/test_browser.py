"""The online version: pytest in the same Python, the stand-in for `openai`, and the website build."""

import base64
import io
import json
import re
import subprocess
import sys
import zipfile

import pytest

from harness import browser, env
from harness.webjobs import Progress

sys.path.insert(0, str(env.PROJECT_ROOT / "scripts"))
import build_site  # noqa: E402

# BrowserRunner calls pytest inside its own process, so these runs get a process of their own.
SCRIPT = """
import json, sys
from harness import browser, webjobs
browser.DEMO_DELAY = "0"
events = []
def post(body):
    raise AssertionError("no AI call expected")
browser.run(sys.argv[1], post, lambda kind, data: events.append([kind, json.loads(data)]), sys.argv[2])
print(json.dumps(events))
"""


def run_online(tmp_path, request, script=SCRIPT):
    done = subprocess.run([sys.executable, "-c", script, json.dumps(request), str(tmp_path / "work")],
                          cwd=env.PROJECT_ROOT, capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_demo_gives_the_same_result_as_the_local_page(tmp_path):
    events = run_online(tmp_path, {"mode": "demo"})
    assert events[0][0] == "started" and events[0][1]["sources"][0]["file"] == "shipping.py"
    kind, done = events[-1]
    result = done["result"]
    assert kind == "done" and result["checked"] and result["kept"] == 9
    assert (result["coverage_before"], result["coverage_after"]) == (0, 100)
    assert {r["test"].split("::")[1] for r in result["removed"]} == {
        "test_medium_parcel_price_is_rounded", "test_express_parcel"}
    names = zipfile.ZipFile(io.BytesIO(base64.b64decode(done["zip"]))).namelist()
    assert names == ["tests/test_shipping.py", "tests/test_shipping_draft.py"]


def test_bad_code_is_refused_in_words_that_fit_the_website(tmp_path):
    [[kind, data]] = run_online(tmp_path, {"mode": "paste", "name": "a.py", "code": "import numpy\ndef f(): pass"})
    assert kind == "refused" and "needs numpy, which the online version doesn't have" in data["error"]


def test_endless_tests_are_stopped_and_changed_files_are_read_again(tmp_path):
    script = """
import json, pathlib, sys
from harness import browser
browser.PER_TEST_TIMEOUT = 0.5
root = pathlib.Path(sys.argv[2]); (root / "tests").mkdir(parents=True)
(root / "m.py").write_text("def f(): return 1")
(root / "tests/test_m.py").write_text('''
import time, m
def test_loop():
    while True: pass
def test_sleep(): time.sleep(60)
def test_ok(): assert m.f() == 1
''')
first = browser.BrowserRunner().run(root, ".")
(root / "m.py").write_text("def f(): return 2")
second = browser.BrowserRunner().run(root, "tests/test_m.py")
print(json.dumps([[f.test.split("::")[1] for f in r.failures] for r in (first, second)]))
"""
    assert run_online(tmp_path, {}, script) == [["test_loop", "test_sleep"], ["test_loop", "test_sleep", "test_ok"]]


# ---- the stand-in for the openai package
def client(answers, waits):
    sent = []

    def post(body):
        sent.append(json.loads(body))
        return json.dumps(answers.pop(0))

    return browser.make_openai(post, waits.append).OpenAI(max_retries=6).chat.completions.create, sent


def ok(message):
    return {"status": 200, "text": json.dumps({"choices": [{"message": message, "finish_reason": "stop"}],
                                               "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})}


def test_busy_answers_are_retried_after_the_wait_the_service_asks_for():
    waits = []
    create, sent = client([{"status": 429, "text": "busy", "retry_after": "7.5"}, {"status": 0, "text": ""},
                           ok({"role": "assistant", "content": "hi", "refusal": None})], waits)
    response = create(model="m", messages=[])
    assert response.choices[0].message.content == "hi" and response.usage.total_tokens == 7
    assert response.choices[0].message.model_dump(exclude_none=True) == {"role": "assistant", "content": "hi"}
    assert waits == [7.5, 2] and sent[0] == {"model": "m", "messages": []}


def test_a_refused_key_and_the_daily_limit_are_not_retried():
    for status, text in ((401, '{"error": "Invalid API Key"}'), (429, '{"error": "tokens per day (TPD)"}')):
        waits = []
        create, _ = client([{"status": status, "text": text}], waits)
        with pytest.raises(browser.APIStatusError) as caught:
            create(model="m", messages=[])
        assert caught.value.status_code == status and waits == []


def test_daily_limit_is_not_also_called_busy():
    progress = Progress()
    progress.feed("  draft a.py: skipped (The free daily limit for groq model 'x' is used up.)")
    progress.feed("APIStatusError: Error code: 429 - tokens per day")
    assert progress.notes == ["The free daily limit is used up. Try again tomorrow."]


# ---- the website
def test_built_website_runs_online_and_has_no_key(tmp_path, monkeypatch):
    monkeypatch.setattr(build_site, "WHEELS", {"https://x/a.whl": ""})
    fake = io.BytesIO()
    import tarfile
    with tarfile.open(fileobj=fake, mode="w:gz") as tar:
        for name in build_site.PYODIDE_FILES:
            tar.addfile(tarfile.TarInfo(f"package/{name}"))
    monkeypatch.setattr(build_site, "download", lambda url, *_: fake.getvalue())
    out = tmp_path / "site"
    build_site.build(out)
    assert '<html lang="en" data-live data-online>' in (out / "index.html").read_text(encoding="utf-8")
    app = (out / "app/index.html").read_text(encoding="utf-8")
    policy = re.search(r'Content-Security-Policy" content="([^"]+)"', app)[1]
    assert "worker-src blob:;" in policy and "'unsafe-eval'" not in policy
    assert app.index("online/online.js") < app.index('"app.js"')
    names = zipfile.ZipFile(out / "app/online/agent.zip").namelist()
    assert "harness/browser.py" in names and not any(".env" in n for n in names)


def test_a_changed_download_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr(build_site, "CACHE", tmp_path)
    (tmp_path / "a.whl").write_bytes(b"something else")
    with pytest.raises(SystemExit, match="not the file"):
        build_site.download("https://x/a.whl", "sha256", "0" * 64)
