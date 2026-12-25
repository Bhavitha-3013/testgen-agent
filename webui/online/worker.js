// The online page's background worker: Python (Pyodide), the agent and the tests all run here.
// online.js starts it from a blob: address, so it keeps the page's Content-Security-Policy and can
// only connect to this site and the two AI services. The tests are AI-written code: without that
// rule, one could send the visitor's key somewhere else.
import { loadPyodide } from "./pyodide/pyodide.mjs";

const here = new URL("./", import.meta.url).href;
const say = self.postMessage.bind(self);
// taken now, before any test runs, so a test can't swap them for its own
const Request = XMLHttpRequest, { open, send, setRequestHeader, getResponseHeader } = XMLHttpRequest.prototype;
const call = Reflect.apply;

const ADDRESS = {
  groq: "https://api.groq.com/openai/v1/chat/completions",
  gemini: "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
};

// The agent is ordinary, non-async Python, so it needs the answer before it can go on.
// A worker may wait for a request like this; the page itself stays responsive.
const makePost = (provider, key) => (body) => {
  const request = new Request();
  try {
    call(open, request, ["POST", ADDRESS[provider], false]);
    request.timeout = 180000;
    call(setRequestHeader, request, ["Content-Type", "application/json"]);
    call(setRequestHeader, request, ["Authorization", `Bearer ${key}`]);
    call(send, request, [body]);
  } catch {
    return JSON.stringify({ status: 0, text: "" });
  }
  // only some headers are readable from another site; the text of a 429 also says how long to wait
  const wait = call(getResponseHeader, request, ["retry-after"])
    || /(?:try again in|retry in) ([\d.]+)s/.exec(request.responseText)?.[1];
  return JSON.stringify({ status: request.status, text: request.responseText, retry_after: wait || null });
};

// Python's own sleep keeps the processor busy here. Free-tier pauses last up to a minute, so rest instead.
let bell = null;
try { bell = new Int32Array(new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }).buffer); } catch { /* not supported */ }
const sleep = (seconds) => {
  if (bell) return void Atomics.wait(bell, 0, 0, seconds * 1000);
  const end = performance.now() + seconds * 1000;
  while (performance.now() < end) { /* wait */ }
};

async function load() {
  const get = async (name) => {
    const response = await fetch(here + name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    return response.arrayBuffer();
  };
  const [python, wheels, agent] = await Promise.all([
    loadPyodide({ indexURL: here + "pyodide/" }),
    get("wheels.json").then((b) => Promise.all(JSON.parse(new TextDecoder().decode(b)).map((w) => get("wheels/" + w)))),
    get("agent.zip"),
  ]);
  const packages = python.runPython("import site; site.getsitepackages()[0]");
  for (const wheel of wheels) python.unpackArchive(wheel, "zip", { extractDir: packages });
  python.unpackArchive(agent, "zip", { extractDir: "/testpilot" });
  return python;
}

self.addEventListener("message", async ({ data }) => {
  const { key, ...request } = data;
  try {
    const python = await load();
    python.globals.set("page_sleep", sleep);
    python.runPython(`
import importlib, sys, time
importlib.invalidate_caches()
time.sleep = lambda seconds: page_sleep(float(seconds))  # before harness is imported
sys.path.insert(0, "/testpilot")
from harness.browser import run
`);
    const run = python.globals.get("run");
    run(JSON.stringify(request), makePost(request.provider, key), (type, json) => say({ type, ...JSON.parse(json) }));
  } catch (error) {
    say({ type: "crashed", error: String(error) });
  }
}, { once: true });
say({ type: "ready" });
