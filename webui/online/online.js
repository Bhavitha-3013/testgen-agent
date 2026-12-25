"use strict";
// Stands in for web.py on the public website: app.js asks this file instead of a server, and the
// agent runs in a background worker inside this browser tab (worker.js, harness/browser.py).
window.TestPilotOnline = (() => {
  const PROVIDERS = {
    groq: { name: "Groq", url: "https://console.groq.com/keys", starts: "gsk_" },
    gemini: { name: "Google Gemini", url: "https://aistudio.google.com/apikey", starts: "AIza" },
  };
  const BUDGET = { small: 30000, normal: 90000, large: 180000 };
  const base = new URL("./", document.currentScript.src).href;

  // The key stays in this tab: sessionStorage is emptied when the tab closes.
  const saved = () => { try { return JSON.parse(sessionStorage.getItem("testpilot-key")) || {}; } catch { return {}; } };
  const provider = () => (PROVIDERS[saved().provider] ? saved().provider : "gemini");
  function saveKey(name, key) {
    key = key.trim();
    if (!key) throw new Error("Paste your key first.");
    if (!/^[\x21-\x7e]+$/.test(key)) throw new Error("This doesn't look like a key. Copy it again, with no spaces.");
    const other = Object.keys(PROVIDERS).find((p) => p !== name && key.startsWith(PROVIDERS[p].starts));
    sessionStorage.setItem("testpilot-key", JSON.stringify({ provider: other || name, key }));
  }
  const forgetKey = () => sessionStorage.removeItem("testpilot-key");

  let worker = null, job = null, sources = [], tests = [], zip = "";

  const loading = "Loading Python into your browser";
  const firstProgress = () => ({ stage: "draft", doing: loading, events: [{ stage: "draft", text: loading }],
    current: null, tokens: 0, waiting_seconds: 0, functions_total: 0, functions_started: 0 });

  function end(state, result) {
    worker?.terminate();
    worker = null;
    Object.assign(job, { state, result, finished: Date.now() });
  }
  // a run that ended early: whatever tests were written so far are kept
  const unfinished = (...notes) => ({ tests, notes, checked: false, kept: 0, removed: [], coverage: {}, final: null });

  function start(body) {
    if (job?.state === "running") return Promise.reject(new Error("A run is already going. Wait for it to finish, or stop it first."));
    const name = provider(), demo = body.mode === "demo";
    const mine = job = { id: String(Date.now()), title: "", demo, state: "running", started: Date.now(), finished: null,
      progress: firstProgress(), waitingUntil: null, result: null, log: [] };
    sources = []; tests = []; zip = "";
    // From a blob: address, so the worker keeps this page's Content-Security-Policy (see worker.js).
    const address = URL.createObjectURL(new Blob([`import(${JSON.stringify(base + "worker.js")}).catch((e) => postMessage({ type: "crashed", error: String(e) }));`], { type: "text/javascript" }));
    worker = new Worker(address, { type: "module" });
    // No key goes into a demo run: it never calls an AI.
    const request = { mode: body.mode, code: body.code, name: body.name, files: body.files, provider: name,
      max_tokens: BUDGET[body.size] || BUDGET.normal, key: demo ? "" : saved().key };
    return new Promise((resolve, reject) => {
      const crashed = (detail) => {
        if (job !== mine || mine.state !== "running") return;
        console.error("TestPilot worker:", detail);
        mine.log.push(`Error: ${detail}`);
        const loaded = sources.length > 0;
        end(tests.length ? "done" : "empty", unfinished(loaded
          ? "Python stopped unexpectedly in your browser. Very deep recursion or very large data can cause this."
          : "Python couldn't be loaded into your browser. Check your internet connection, or try a current version of Chrome, Edge, Firefox or Safari."));
        if (!loaded) { job = null; reject(new Error(mine.result.notes[0])); }
      };
      worker.onerror = (event) => { event.preventDefault(); crashed(event.message || "the worker couldn't start"); };
      worker.onmessage = ({ data }) => {
        if (job !== mine || mine.state !== "running") return;
        if (data.type === "ready") worker.postMessage(request);
        else if (data.type === "refused") { end("empty", null); job = null; reject(new Error(data.error)); }
        else if (data.type === "started") { mine.title = data.title; sources = data.sources; resolve(snapshot(0)); }
        else if (data.type === "tests") ({ tests, zip } = data);
        else if (data.type === "line") {
          mine.log.push(data.text);
          mine.progress = data.progress;
          mine.progress.events = [{ stage: "draft", text: loading }, ...data.progress.events];
          mine.waitingUntil = data.waiting_until;
        } else if (data.type === "done") {
          ({ zip } = data);
          tests = data.result.tests;
          end(tests.length ? "done" : "empty", data.result);
        } else if (data.type === "crashed") crashed(data.error);
      };
    }).finally(() => URL.revokeObjectURL(address));
  }

  const snapshot = (since) => job && {
    id: job.id, title: job.title, demo: job.demo, state: job.state, result: job.result,
    seconds: Math.round(((job.finished || Date.now()) - job.started) / 1000),
    progress: { ...job.progress, waiting_seconds: job.waitingUntil ? Math.max(0, Math.round(job.waitingUntil - Date.now() / 1000)) : 0 },
    log: job.log.slice(since), log_total: job.log.length,
  };

  // the same addresses and answers as web.py
  async function api(path, body) {
    const url = new URL(path, location.origin);
    if (url.pathname === "/api/setup") {
      return { provider: provider(), free: true, key_ok: Boolean(saved().key), packages_ok: true, docker_ok: true };
    }
    if (url.pathname === "/api/job") return snapshot(Number(url.searchParams.get("since")) || 0);
    if (url.pathname === "/api/source") return sources;
    if (url.pathname === "/api/run") return start(body);
    if (url.pathname === "/api/stop") {
      if (job?.state === "running") end("stopped", unfinished());
      return { ok: true };
    }
    throw new Error("not found");
  }

  function download() {
    const bytes = Uint8Array.from(atob(zip), (c) => c.charCodeAt(0));
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([bytes], { type: "application/zip" }));
    link.download = "testpilot-tests.zip";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  }

  // The landing page leaves the code here before it opens the app.
  function handedOver() {
    try {
      const run = JSON.parse(sessionStorage.getItem("testpilot-run"));
      sessionStorage.removeItem("testpilot-run");
      return run;
    } catch { return null; }
  }

  addEventListener("beforeunload", (e) => { if (job?.state === "running") e.preventDefault(); });
  return { PROVIDERS, api, saveKey, forgetKey, download, handedOver };
})();
