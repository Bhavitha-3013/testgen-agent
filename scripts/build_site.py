"""Put the public website together: python scripts/build_site.py [output folder, default _site]

The website is site/ plus the web app (webui/) at app/, and in app/online/ everything the agent
needs to run inside a visitor's browser: Python for the browser (Pyodide), pytest, and this
project's own harness/. Downloads are pinned: a file that isn't exactly the expected one stops the
build. .github/workflows/pages.yml runs this when main changes.

To try the result on your own computer:
    python scripts/build_site.py
    python -m http.server 8080 --bind 127.0.0.1 --directory _site       then open http://127.0.0.1:8080
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "site"

PYODIDE = ("https://registry.npmjs.org/pyodide/-/pyodide-314.0.8.tgz", "ef85aad645ce0be08213301fc6e4403bbd359c070230b8dff0daf0bd6a6ef12e35755317c1798b434e5d601f85e1ee3a01d9c6a34a2aed81d2554a47b286ab2d")
PYODIDE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
WHEELS = {  # pure-Python wheels from PyPI -> sha256
    "https://files.pythonhosted.org/packages/24/25/1de2678b631f5a49215c6c96fff41ba892b0a34df68d6d80292b1b48aa7f/pytest-9.1.1-py3-none-any.whl":
        "37a86b45efb9a47a61a36449063e8e18d0cab3161329fc099eb21783169c4f0c",
    "https://files.pythonhosted.org/packages/40/9e/2b38731e0fc536806f16490e1a12d7f0dc2a1235aa8cc07bcc75416a7daa/pluggy-1.7.0-py3-none-any.whl":
        "7dd7b0d8832ba3cb632c306926ded123429211b83641b35dc5c41ad2d34f9bec",
    "https://files.pythonhosted.org/packages/56/43/4ca9e49d27a1fcf6bece6f6aec0ea46bb9112489b93d4b688fb415457bdb/iniconfig-2.3.1-py3-none-any.whl":
        "9121e2c1fdb355232495be3194c8dfe87ccc2d5dee45947b78e68f499790d7a7",
    "https://files.pythonhosted.org/packages/ba/7b/5504f91c9c2733f693d7759e50ede5d27119d4da7e5836c46d3b5ff81d56/packaging-26.4-py3-none-any.whl":
        "81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2",
    "https://files.pythonhosted.org/packages/1e/69/7571ad1e4f4bc84a53d917d18e4cf0b75c2c71b2ee5baeb44637a91c47f6/pygments-2.21.1-py3-none-any.whl":
        "25abec17e464ad42ce80606a0f2f9d9097c59868e168ec41f28620c1d74f15e6",
    "https://files.pythonhosted.org/packages/81/35/d07400c715bf8a88aa0c1ee9c9eb6050ca7fe5b39981f0eea773feeb0681/pytest_json_report-1.5.0-py3-none-any.whl":
        "9897b68c910b12a2e48dd849f9a284b2c79a732a8a9cb398452ddd23d3c8c325",
    "https://files.pythonhosted.org/packages/3e/43/7e7b2ec865caa92f67b8f0e9231a798d102724ca4c0e1f414316be1c1ef2/pytest_metadata-3.1.1-py3-none-any.whl":
        "c8e0844db684ee1c798cfa38908d20d67d0463ecb6137c72e91f418558dd5f4b",
    "https://files.pythonhosted.org/packages/9d/7a/d968e294073affff457b041c2be9868a40c1c71f4a35fcc1e45e5493067b/pytest_cov-7.1.0-py3-none-any.whl":
        "a0461110b7865f9a271aa1b51e516c9a95de9d696734a2f71e3e78f46e1d4678",
    "https://files.pythonhosted.org/packages/17/f6/f3064179ce394e3013e95d0c04b9c479893b0ae59cba2a3da35e82618065/coverage-7.18.0-py3-none-any.whl":
        "b4f867fe47373534b6caed43cbe3882a0f14766aa272e448a1cfc78595538185",
}
NOTICE = """\
This folder has other people's software, unchanged:
Pyodide (Python for the browser), MPL-2.0: https://github.com/pyodide/pyodide
Each file in wheels/ is a package from https://pypi.org with its own licence inside.
"""


def download(url: str, algorithm: str, expected: str) -> bytes:
    path = CACHE / url.rsplit("/", 1)[1]
    if path.is_file():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
    if hashlib.new(algorithm, data).hexdigest() != expected:
        path.unlink(missing_ok=True)
        raise SystemExit(f"{url} is not the file this project expects. Nothing was published.")
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def agent_zip() -> bytes:
    """The agent's own code, straight from this repo, so the website can't fall behind it."""
    files = [ROOT / "cli.py", ROOT / "examples/shipping/shipping.py", *sorted((ROOT / "harness").rglob("*.py"))]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.writestr(path.relative_to(ROOT).as_posix(), path.read_bytes())
    return buffer.getvalue()


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"{path.name} should have exactly one {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def build(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "site", out)
    shutil.copytree(ROOT / "webui", out / "app")
    shutil.copy(ROOT / "examples/shipping/shipping.py", out / "app" / "example.py")

    # web.py marks its pages the same way: data-live shows the code box. data-online says there is
    # no web.py behind it.
    replace_once(out / "index.html", '<html lang="en">', '<html lang="en" data-live data-online>')
    replace_once(out / "app/index.html", '<html lang="en">', '<html lang="en" data-online>')
    replace_once(out / "app/index.html", '<script src="app.js">', '<script src="online/online.js"></script>\n  <script src="app.js">')
    # Only this site and the two AI services: AI-written tests run here, next to the visitor's key.
    replace_once(out / "app/index.html", '<meta charset="utf-8">',
                 '<meta charset="utf-8">\n  <meta http-equiv="Content-Security-Policy" content="default-src \'self\'; '
                 "script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; worker-src blob:; "
                 "connect-src 'self' https://api.groq.com https://generativelanguage.googleapis.com; "
                 "object-src 'none'; base-uri 'none'; form-action 'none'\">")

    online = out / "app" / "online"
    (online / "pyodide").mkdir()
    (online / "wheels").mkdir()
    with tarfile.open(fileobj=io.BytesIO(download(PYODIDE[0], "sha512", PYODIDE[1]))) as tar:
        for name in PYODIDE_FILES:
            (online / "pyodide" / name).write_bytes(tar.extractfile(f"package/{name}").read())
    for url, sha256 in WHEELS.items():
        (online / "wheels" / url.rsplit("/", 1)[1]).write_bytes(download(url, "sha256", sha256))
    (online / "wheels.json").write_text(json.dumps([url.rsplit("/", 1)[1] for url in WHEELS]), encoding="utf-8")
    (online / "agent.zip").write_bytes(agent_zip())
    (online / "NOTICE.txt").write_text(NOTICE, encoding="utf-8")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "_site").resolve()
    build(target)
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"Built {target} ({size / 1e6:.1f} MB)")
