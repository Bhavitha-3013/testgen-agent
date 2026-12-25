"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;  // never innerHTML: the text comes from an AI
  if (cls) node.className = cls;
  return node;
};

const EXAMPLE = `def shipping_cost(weight_kg, express=False):
    """Price in rupees for sending a parcel."""
    if weight_kg <= 0:
        raise ValueError("weight must be positive")
    if weight_kg <= 1:
        cost = 50
    elif weight_kg <= 5:
        cost = 50 + (weight_kg - 1) * 20
    else:
        cost = 130 + (weight_kg - 5) * 15
    return cost * 2 if express else cost


def format_price(rupees):
    """1234.5 -> 'Rs 1,234.50'"""
    if rupees < 0:
        return "-" + format_price(-rupees)
    return f"Rs {rupees:,.2f}"
`;

// Same folders cli.py ignores. Names starting with "." (.env, .git, .venv) are left out too.
const SKIP = new Set(["venv", "env", "__pycache__", "node_modules", "build", "dist", "htmlcov"]);
const MAX_BYTES = 20e6, MAX_FILES = 2000;

let mode = "paste", folder = null, setup = null;
let jobId = null, logCount = 0, timer = null, stopping = false;

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    $("lost").hidden = false;
    throw new Error("TestPilot isn't answering.");
  }
  $("lost").hidden = true;
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Something went wrong.");
  return data;
}

// ---- setup check
async function checkSetup() {
  $("recheck").disabled = true;
  $("recheck").textContent = "Checking...";
  try { setup = await api("/api/setup"); } catch { return; } finally {
    $("recheck").disabled = false;
    $("recheck").textContent = "Check again";
  }
  const steps = [];
  const step = (title, text, commands) => {
    const li = el("li");
    li.append(el("strong", title), document.createTextNode(" " + text));
    if (commands) li.append(el("pre", commands));
    steps.push(li);
    return li;
  };
  if (!setup.packages_ok) {
    step("Install the Python packages.", "Press Ctrl+C in the PowerShell window, then run:",
      "python -m pip install -r requirements.txt\npython web.py");
  }
  if (!setup.docker_ok) {
    step("Start Docker Desktop.", "Open it from the Start menu and wait until it says \"Engine running\". "
      + "The tests run inside it, so AI-written code can't touch your files.");
  }
  if (!setup.key_ok) {
    let text = `Create a ${setup.free ? "free " : ""}key, then open the .env file and paste it right after ${setup.key_var}= and save the file.`;
    if (setup.env_txt) text += " Your file is called .env.txt right now, so the first command fixes its name.";
    const first = setup.env_txt ? "ren .env.txt .env\n" : setup.env_exists ? "" : "copy .env.example .env\n";
    const li = step("Add your API key.", text, `cd "${setup.project_folder}"\n${first}notepad .env`);
    const link = el("a", "Get a key");
    link.href = setup.key_url; link.target = "_blank"; link.rel = "noopener";
    li.append(link);
  }
  $("setup-steps").replaceChildren(...steps);
  $("setup").hidden = steps.length === 0;
  $("go").disabled = steps.length > 0;
  $("demo").disabled = !setup.docker_ok || !setup.packages_ok;
  $("privacy").textContent = setup.provider === "ollama"
    ? "Your code stays on this computer."
    : `Your Python code is sent to ${setup.provider[0].toUpperCase() + setup.provider.slice(1)} so the AI can write the tests. Don't use code that must stay private.`;
}

// ---- input
function showTab(next, focus) {
  mode = next;
  for (const name of ["paste", "folder"]) {
    const on = name === next;
    $("tab-" + name).setAttribute("aria-selected", String(on));
    $("tab-" + name).tabIndex = on ? 0 : -1;
    $("panel-" + name).hidden = !on;
  }
  if (focus) $("tab-" + next).focus();
  showError("");
}

function showError(text) {
  $("error").textContent = text;
  $("error").hidden = !text;
}

function pickFolder(fileList) {
  const all = [...fileList];
  if (!all.length) return;
  const name = all[0].webkitRelativePath.split("/")[0];
  const files = all.map((file) => ({ file, path: file.webkitRelativePath.split("/").slice(1).join("/") }))
    .filter(({ path }) => path.split("/").every((p) => !p.startsWith(".") && !SKIP.has(p)));
  const python = files.filter(({ path }) => path.endsWith(".py")).length;
  const bytes = files.reduce((sum, { file }) => sum + file.size, 0);
  folder = null;
  if (!python) {
    $("picked").textContent = `${name}: there are no Python files in this folder.`;
  } else if (bytes > MAX_BYTES || files.length > MAX_FILES) {
    $("picked").textContent = `${name} is too big (the limit is 20 MB or 2,000 files). Choose the folder that holds just your code.`;
  } else {
    folder = { name, files };
    $("picked").textContent = `${name}: ${python} Python file${python === 1 ? "" : "s"}`;
  }
  showError("");
}

const toBase64 = (file) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(",") + 1));
  reader.onerror = () => reject(new Error(`${file.name} couldn't be read. Choose the folder again.`));
  reader.readAsDataURL(file);
});

async function start(kind) {
  showError("");
  const body = { mode: kind, size: $("size").value };
  $("go").disabled = $("demo").disabled = true;
  try {
    if (kind === "paste") {
      Object.assign(body, { code: $("code").value, name: $("name").value });
    } else if (kind === "folder") {
      if (!folder) throw new Error("Choose a folder with Python files first.");
      body.name = folder.name;
      body.files = await Promise.all(folder.files.map(async ({ file, path }) =>
        ({ path, data: file.size ? await toBase64(file) : "" })));
    }
    follow(await api("/api/run", body));
  } catch (error) {
    showError(error.message);
  } finally {
    $("go").disabled = $("setup").hidden === false;
    $("demo").disabled = !(setup && setup.docker_ok && setup.packages_ok);
  }
}

// ---- a run
const clock = (s) => {
  const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, two = (n) => String(n).padStart(2, "0");
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
};
const duration = (s) => (s < 60 ? `${s} seconds` : `${Math.round(s / 60)} minute${Math.round(s / 60) === 1 ? "" : "s"}`);
const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };

function show(view) {
  for (const id of ["input", "run", "result"]) $(id).hidden = id !== view;
  $("details").hidden = view === "input";
}

function follow(job) {
  if (job.id !== jobId) {
    jobId = job.id;
    logCount = 0;
    stopping = false;
    $("log").textContent = "";
  }
  addLog(job);
  if (job.state !== "running") return finish(job);
  show("run");
  const p = job.progress;
  setText($("run-title"), `Writing tests for ${job.title}`);
  setText($("clock"), clock(job.seconds));
  document.title = `${clock(job.seconds)} Running - TestPilot`;
  setText($("doing"), stopping ? "Stopping..." : p.doing);
  $("stop").disabled = stopping;
  $("wait").hidden = !p.waiting_seconds || stopping;
  $("wait").textContent = `Pausing for ${p.waiting_seconds}s. The free AI plan limits how much it can do each minute, so this is normal.`;
  const now = p.stages.findIndex((s) => s.id === p.stage);
  $("stages").replaceChildren(...p.stages.map((s, i) => {
    const li = el("li", s.label, i < now ? "done" : i === now ? "now" : "");
    if (i === now) li.setAttribute("aria-current", "step");
    return li;
  }));
  const counts = [];
  if (p.functions_started) counts.push(`Function ${p.functions_started} of ${p.functions_total}`);
  if (p.tokens) counts.push(`${p.tokens.toLocaleString("en")} tokens used`);
  setText($("counts"), counts.join(", "));
  clearTimeout(timer);
  timer = setTimeout(poll, 1000);
}

function addLog(job) {
  if (!job.log.length) return;
  const box = $("log");
  const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.append(job.log.join("\n") + "\n");
  logCount += job.log.length;
  if (atEnd) box.scrollTop = box.scrollHeight;
}

async function poll() {
  try {
    const job = await api(`/api/job?since=${logCount}`);
    if (!job) return location.reload();              // TestPilot was restarted
    if (job.id !== jobId) return location.reload();  // another tab started a new run
    follow(job);
  } catch {
    timer = setTimeout(poll, 3000);
  }
}

function finish(job) {
  const r = job.result, count = r.kept;
  show("result");
  const title = {
    done: `${count} test${count === 1 ? "" : "s"} ready for ${job.title}`,
    empty: `No tests for ${job.title}`,
    stopped: `Stopped: ${job.title}`,
  }[job.state];
  if (job.state === "done" && !r.checked) $("result-title").textContent = `Tests for ${job.title}, not fully checked`;
  else $("result-title").textContent = title;
  document.title = `${title} - TestPilot`;
  let sub = `Took ${duration(job.seconds)}.`;
  if (r.final) sub = `Final check: ${r.final.replace(/, coverage.*/, "")}. ` + sub;
  if (job.state === "stopped") {
    sub = r.tests.length ? "These tests were written before you stopped. They weren't checked, so some may fail."
      : "No tests had been written yet.";
  }
  if (job.demo) sub += " This was the demo: it only tests divide().";
  $("result-sub").textContent = sub;
  $("notes").replaceChildren(...r.notes.map((n) => el("li", n)));
  $("notes").hidden = !r.notes.length;

  const after = r.coverage_after;
  $("coverage").hidden = !r.tests.length || after === null || after === undefined;
  if (!$("coverage").hidden) {
    for (const [id, value] of [["before", r.coverage_before], ["after", after]]) {
      $("bar-" + id).style.width = `${value}%`;
      $("num-" + id).textContent = `${Math.round(value)}%`;
    }
  }

  const nodes = r.tests.map(({ file, content }) => {
    const card = el("article", undefined, "card file");
    const head = el("div", undefined, "row between");
    const copy = el("button", "Copy", "btn quiet");
    copy.type = "button";
    copy.setAttribute("aria-label", `Copy ${file}`);
    copy.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(content); copy.textContent = "Copied"; }
      catch { copy.textContent = "Couldn't copy"; }
      setTimeout(() => { copy.textContent = "Copy"; }, 2000);
    });
    const code = el("pre", content);
    code.tabIndex = 0;
    head.append(el("h2", file), copy);
    card.append(head, code);
    return card;
  });
  if (nodes.length) {
    const link = el("a", "Download tests (.zip)", "btn primary download");
    link.href = "/api/tests.zip";
    const where = el("p", "To use them, unzip into your project folder, next to your code, and run python -m pytest there. They are also saved in ", "help");
    where.append(el("code", r.folder));
    where.style.marginBottom = "20px";
    nodes.unshift(link, where);
  }
  $("tests").replaceChildren(...nodes);

  $("removed").hidden = !r.removed.length;
  $("removed").querySelector("summary").textContent =
    `${r.removed.length} test${r.removed.length === 1 ? " was" : "s were"} thrown away`;
  $("removed").querySelector("ul").replaceChildren(...r.removed.map(({ test, why }) => {
    const li = el("li");
    li.append(el("code", test), document.createTextNode(`: ${why}`));
    return li;
  }));
  $("result-title").focus({ preventScroll: true });
}

// ---- wiring
$("tab-paste").addEventListener("click", () => showTab("paste"));
$("tab-folder").addEventListener("click", () => showTab("folder"));
document.querySelector(".tabs").addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") showTab(mode === "paste" ? "folder" : "paste", true);
});
$("example").addEventListener("click", () => {
  $("code").value = EXAMPLE;
  $("name").value = "shipping.py";
  showError("");
});
$("pick").addEventListener("click", () => $("folder").click());
$("folder").addEventListener("change", (e) => { pickFolder(e.target.files); });
$("input").addEventListener("submit", (e) => { e.preventDefault(); if (!$("go").disabled) start(mode); });
$("demo").addEventListener("click", () => start("demo"));
$("recheck").addEventListener("click", checkSetup);
$("stop").addEventListener("click", async () => {
  stopping = true;
  $("stop").disabled = true;
  $("doing").textContent = "Stopping...";
  try { await api("/api/stop", {}); } catch { stopping = false; }
});
$("again").addEventListener("click", () => {
  show("input");
  document.title = "TestPilot";
  checkSetup();
  scrollTo(0, 0);
});

(async () => {
  checkSetup();
  try {
    const job = await api("/api/job");
    if (job) follow(job);  // the page was refreshed or reopened
  } catch { /* the "lost contact" message is showing */ }
})();
