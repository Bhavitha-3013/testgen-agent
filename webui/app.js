"use strict";
const $ = (id) => document.getElementById(id);

const icon = (name) => {
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg"), use = document.createElementNS(ns, "use");
  svg.setAttribute("class", "i");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
};

// Same folders cli.py ignores. Names starting with "." (.env, .git, .venv) are left out too.
const SKIP = new Set(["venv", "env", "__pycache__", "node_modules", "build", "dist", "htmlcov"]);
const MAX_BYTES = 20e6, MAX_FILES = 2000;

let mode = "paste", folder = null, setup = null;
let jobId = null, logCount = 0, timer = null, stopping = false;

// On the public website there is no web.py: online/online.js answers instead and runs the agent here.
const online = window.TestPilotOnline;

async function api(path, body) {
  if (online) return online.api(path, body);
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
    $("recheck").textContent = "Check Again";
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
  if (!setup.key_ok && !online) {
    let text = `Create a ${setup.free ? "free " : ""}key, then open the .env file and paste it right after ${setup.key_var}= and save the file.`;
    if (setup.env_txt) text += " Your file is called .env.txt right now, so the first command fixes its name.";
    const first = setup.env_txt ? "ren .env.txt .env\n" : setup.env_exists ? "" : "copy .env.example .env\n";
    const li = step("Add your API key.", text, `cd "${setup.project_folder}"\n${first}notepad .env`);
    const link = el("a", "Get a key");
    link.href = setup.key_url; link.target = "_blank"; link.rel = "noopener";
    li.append(link);
  }
  if (online) showKeySetup(steps);
  const provider = online ? online.PROVIDERS[setup.provider].name : setup.provider[0].toUpperCase() + setup.provider.slice(1);
  const chip = (ok, name, yes, no) => {
    const li = el("li", undefined, ok ? "pill good" : "pill bad");
    li.append(icon(name), ok ? yes : no);
    return li;
  };
  $("ready").replaceChildren(
    chip(setup.docker_ok, "box", online ? "Runs in this tab" : setup.sandbox === "local" ? "No sandbox" : "Docker ready", "Docker offline"),
    chip(setup.key_ok, "zap", `${provider} ready`, online ? "No AI key yet" : `${provider} key missing`));
  if (!online) $("setup-steps").replaceChildren(...steps);
  $("setup").hidden = online || !steps.length || document.body.dataset.view !== "input";
  $("go").disabled = steps.length > 0;
  $("demo").disabled = !setup.docker_ok || !setup.packages_ok;
  $("privacy").textContent = online
    ? `Your code goes from this browser to ${setup.key_ok ? provider : "the AI service you choose"}, not to TestPilot. Avoid proprietary source code. Demo mode uses prepared responses and no AI.`
    : setup.provider === "ollama"
    ? "Code stays on this computer. Demo mode executes locally using prepared responses."
    : `Code is transmitted to ${provider} for test generation; avoid proprietary source code. Demo mode executes locally using prepared responses.`;
}

// The website's own key step: the visitor brings a free key, and it stays in this tab.
function showKeySetup(steps) {
  $("forget").hidden = !setup.key_ok;
  $("key-form").hidden = setup.key_ok || document.body.dataset.view !== "input";
  if (!setup.key_ok) steps.push($("key-form"));
}
function drawKeyLink() {
  const { name, url } = online.PROVIDERS[$("key-provider").value];
  $("key-link").href = url;
  $("key-link").textContent = `Get a free ${name} key`;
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
  $("name-box").hidden = $("paste-foot").hidden = next !== "paste";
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
  $("tree").replaceChildren();
  if (!python) {
    $("picked").textContent = `${name}: there are no Python files in this folder.`;
  } else if (bytes > MAX_BYTES || files.length > MAX_FILES) {
    $("picked").textContent = `${name} is too big (the limit is 20 MB or 2,000 files). Choose the folder that holds just your code.`;
  } else {
    folder = { name, files };
    $("picked").textContent = `${name}: ${python} Python file${python === 1 ? "" : "s"}`;
    const shown = files.filter(({ path }) => path.endsWith(".py"));
    $("tree").append(...shown.slice(0, 200).map(({ path }) => el("li", path)));
    if (shown.length > 200) $("tree").append(el("li", `and ${shown.length - 200} more`));
    $("pick").textContent = "Choose Another Folder";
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
  const body = { mode: kind, size: document.querySelector("[name=size]:checked").value };
  $("go").disabled = $("demo").disabled = true;
  $("starting").hidden = !online;
  try {
    if (kind === "paste") {
      Object.assign(body, { code: $("code").value, name: $("name").value });
    } else if (kind === "folder") {
      if (!folder) throw new Error("Choose a folder with Python files first.");
      body.name = folder.name;
      body.files = await Promise.all(folder.files.map(async ({ file, path }) =>
        ({ path, data: file.size ? await toBase64(file) : "" })));
    }
    await follow(await api("/api/run", body));
  } catch (error) {
    showError(error.message);
  } finally {
    $("starting").hidden = true;
    $("go").disabled = $("setup-steps").children.length > 0 || Boolean(online && !setup?.key_ok);
    $("demo").disabled = !(setup && setup.docker_ok && setup.packages_ok);
  }
}

// ---- the code on the left while a run is on screen
let sources = [], shownFile = null, marks = {};

function drawFiles(coverage) {
  $("files").replaceChildren(...sources.map(({ file }) => {
    const button = el("button");
    button.append(icon("file"), file);
    button.type = "button";
    button.dataset.file = file;
    const c = coverage[file];
    if (c) button.append(el("b", `${Math.round(c.percent)}%`, c.percent < 80 ? "low" : ""));
    button.addEventListener("click", () => showFile(file));
    return button;
  }));
}
function showFile(file) {
  const source = sources.find((s) => s.file === file);
  if (!source) return;
  if (shownFile !== file) {
    shownFile = file;
    $("viewer").replaceChildren(...colourLines(source.content.replace(/\n$/, "")).map((parts, i) => {
      const line = el("div", undefined, "ln"), text = el("span");
      text.append(...parts);
      line.append(el("i", i + 1), text);
      return line;
    }));
    $("viewer").scrollTop = 0;
  }
  for (const b of $("files").children) b.setAttribute("aria-pressed", String(b.dataset.file === file));
  const mark = marks[file] || {};
  [...$("viewer").children].forEach((line, i) => { line.className = "ln " + (mark[i + 1] || ""); });
}
// Lines of the functions being tested now ("add" or "Cart.add").
function functionLines(code, names) {
  const lines = code.split("\n"), out = {};
  for (const name of names) {
    let from = 0, to = lines.length;
    for (const part of name.split(".")) {
      const start = lines.findIndex((l, i) => i >= from && i < to && new RegExp(`^\\s*(async\\s+def|def|class)\\s+${part}\\b`).test(l));
      if (start < 0) { from = to; break; }
      const indent = lines[start].search(/\S/);
      let end = start + 1;
      while (end < to && (!lines[end].trim() || lines[end].search(/\S/) > indent || /^\s*\)/.test(lines[end]))) end++;
      while (!lines[end - 1].trim()) end--;
      [from, to] = [start, end];
    }
    for (let i = from; i < to; i++) out[i + 1] = "on";
  }
  return out;
}
let markedFor = "";
function markCurrent(current) {
  const key = JSON.stringify(current);
  if (key === markedFor || !sources.length) return;
  markedFor = key;
  marks = {};
  if (!current) return showFile(shownFile);
  const source = sources.find((s) => s.file === current.file);
  if (!source) return;
  marks[current.file] = functionLines(source.content, current.functions);
  showFile(current.file);
  const first = $("viewer").querySelector(".on");
  if (first) $("viewer").scrollTop = first.offsetTop - $("viewer").offsetTop - 80;
}

// ---- a run
const clock = (s) => {
  const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, two = (n) => String(n).padStart(2, "0");
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
};
const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };

function show(view) {
  const input = view === "input";
  document.body.dataset.view = view;
  for (const id of ["input", "run", "result"]) $(id).hidden = id !== view;
  if (online) $("key-form").hidden = !input || setup?.key_ok;
  $("setup").hidden = Boolean(online) || !input || !$("setup-steps").children.length;
  $("details").hidden = $("viewer").hidden = $("files").hidden = input;
  $("details").open = false;
  $("input-bar").hidden = !input;
  $("key").hidden = true;
  $("line").hidden = $("line-title").hidden = view === "result";
  $("line").classList.toggle("live", view === "run");
  $("patience").hidden = view !== "run";
  if (input) {
    showTab(mode);
    drawLine();
  } else {
    $("panel-paste").hidden = $("panel-folder").hidden = $("paste-foot").hidden = true;
  }
}

function drawLine(progress) {
  const items = [...$("line").children];
  const now = items.findIndex((li) => progress && li.dataset.stage === progress.stage);
  items.forEach((li, i) => {
    li.className = !progress ? "" : i < now ? "done" : i === now ? "now" : "";
    if (i === now) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    const events = progress ? progress.events.filter((e) => e.stage === li.dataset.stage).slice(i === now ? -4 : -1) : [];
    const texts = events.map((e) => e.text);
    if (i === now && !texts.length) texts.push(progress.doing);
    li.querySelector("p").hidden = texts.length > 0;
    const list = li.querySelector("ul");
    if (list.dataset.key !== texts.join("\n")) {
      list.dataset.key = texts.join("\n");
      list.replaceChildren(...texts.map((t) => el("li", t)));
    }
  });
}

async function follow(job) {
  if (job.id !== jobId) {
    jobId = job.id;
    logCount = 0;
    stopping = false;
    $("log").textContent = "";
    marks = {}; markedFor = ""; shownFile = null;
    sources = await api("/api/source");
    drawFiles({});
    if (sources.length) showFile(sources[0].file);
  }
  addLog(job);
  if (job.state !== "running") return finish(job);
  if (document.body.dataset.view !== "run") show("run");
  const p = job.progress;
  setText($("run-title"), `Testing ${job.title}`);
  setText($("clock"), clock(job.seconds));
  setText($("functions"), p.functions_total ? `${p.functions_started} of ${p.functions_total}` : "0");
  setText($("tokens"), p.tokens.toLocaleString("en"));
  document.title = `${clock(job.seconds)} Running - TestPilot`;
  $("stop").disabled = stopping;
  setText($("stop-label"), stopping ? "Stopping..." : "Stop");
  $("wait").hidden = !p.waiting_seconds || stopping;
  setText($("wait-text"), `Rate limit reached. Resuming in ${p.waiting_seconds}s. This is expected on a free API tier.`);
  drawLine(p);
  markCurrent(p.current);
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
    await follow(job);
  } catch {
    timer = setTimeout(poll, 3000);
  }
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function finish(job) {
  const r = job.result, count = r.kept, files = r.tests.length;
  const passed = Number((r.final || "").match(/^(\d+) passed/)?.[1] || 0);
  const failed = /\d+ (failed|errors?)/.test(r.final || "");
  show("result");
  $("again").hidden = false;

  const good = job.state === "done" && r.checked && !failed;
  $("verdict").className = `pill ${good ? "good" : "warn"}`;
  $("verdict").replaceChildren(icon(good ? "ok" : "alert"), good ? `All ${plural(passed, "check")} passed`
    : job.state === "stopped" ? "Stopped" : files ? "Not fully verified" : "No tests generated");
  const title = files ? `Tests for ${job.title}` : `No tests for ${job.title}`;
  $("result-title").textContent = title;
  document.title = `${title} - TestPilot`;

  const it = files === 1 ? "it" : "them";
  let sub = "";
  if (job.state === "stopped") {
    sub = files ? "These tests were written before you stopped, so some of them may fail." : "You stopped before any test was written.";
  } else if (files) {
    sub = `Output: ${files === 1 ? "one pytest file" : `${files} pytest files`}. Commit ${it} with your code and run ${it} after each change to catch regressions.`;
  }
  if (job.demo && job.state === "done") sub += " Demo mode: the test code was prepared in advance; execution, coverage and pruning are real.";
  $("result-sub").textContent = sub;
  $("notes").replaceChildren(...r.notes.map((n) => el("li", n)));
  $("notes").hidden = !r.notes.length;
  $("download").hidden = !files;

  // coverage: the figure here, and the colours in the code on the left
  const hasCoverage = files > 0 && typeof r.coverage_after === "number";
  marks = {};
  if (hasCoverage) {
    for (const [file, c] of Object.entries(r.coverage)) {
      marks[file] = {};
      for (const n of c.executed) marks[file][n] = "hit";
      for (const n of c.missing) marks[file][n] = "miss";
    }
  }
  $("key").hidden = !hasCoverage;
  drawFiles(hasCoverage ? r.coverage : {});
  if (sources.length) {
    showFile(shownFile || sources[0].file);
    $("viewer").scrollTop = 0;
  }

  const figure = (label, value, extra) => {
    const box = el("div"), dd = el("dd", value);
    if (extra) dd.append(extra);
    box.append(el("dt", label), dd);
    return box;
  };
  const figures = [];
  if (hasCoverage) {
    const before = Math.round(r.coverage_before), after = Math.round(r.coverage_after);
    const box = figure("Line coverage", `${after}%`, el("small", `from ${before}%`));
    const meter = el("div", undefined, "meter"), bar = el("i");
    bar.style.width = `${after}%`;
    meter.append(bar);
    box.append(meter);
    box.className = "wide";
    figures.push(box);
  }
  if (r.checked) figures.push(figure("Tests", count), figure("Checks", passed));
  figures.push(figure("Elapsed", clock(job.seconds)));
  if (job.progress.tokens) figures.push(figure("Tokens", job.progress.tokens.toLocaleString("en")));
  $("figures").replaceChildren(...figures);
  $("checks").hidden = !r.checked || passed <= count;
  $("checks").textContent = r.had_tests ? "Checks includes the tests this folder already had."
    : `${plural(count, "test")} ran as ${passed} checks because parametrized tests run once per set of values.`;

  $("tests").replaceChildren(...r.tests.map(testCard));
  if (files) {
    const how = el("p", "To run locally, unzip the download into your project folder and run ", "dim");
    how.append(el("code", "python -m pytest"), ".");
    if (!online) how.append(" Also saved in ", el("code", r.folder), ".");
    $("tests").append(how);
  }
  $("removed").replaceChildren(...r.removed.map(({ test, why }) => {
    const li = el("li");
    const reason = why === "still failing at the end" ? "Failed when it was run"
      : why === "no assertions" ? "Ran the code but checked nothing" : why[0].toUpperCase() + why.slice(1);
    li.append(el("code", test.split("::").pop()), el("span", reason));
    return li;
  }));
  $("view-tests").hidden = !files;
  $("view-tests").replaceChildren(icon("file"), files === 1 ? "Test File" : "Test Files", el("b", files));
  $("view-removed").hidden = !r.removed.length;
  $("view-removed").replaceChildren(icon("trash"), "Pruned", el("b", r.removed.length));
  showView(files ? "tests" : r.removed.length ? "removed" : "details");
  document.querySelector(".work").scrollTop = 0;
  $("result-title").focus({ preventScroll: true });
}

function showView(name, focus) {
  for (const id of ["tests", "removed", "details"]) {
    const on = id === name;
    $(id).hidden = !on;
    $("view-" + id).setAttribute("aria-selected", String(on));
    $("view-" + id).tabIndex = on ? 0 : -1;
  }
  $("details").open = true;
  if (focus) $("view-" + name).focus();
}

// One test file, with line numbers. Long lines wrap, so nothing is hidden off the side.
function testCard({ file, content }) {
  const card = el("article", undefined, "file"), head = el("header"), copy = el("button", undefined, "btn quiet"), label = el("span", "Copy"), name = el("h2");
  copy.append(icon("copy"), label);
  name.append(icon("file"), file);
  copy.type = "button";
  copy.setAttribute("aria-label", `Copy ${file}`);
  copy.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(content); label.textContent = "Copied"; }
    catch { label.textContent = "Couldn't copy"; }
    setTimeout(() => { label.textContent = "Copy"; }, 2000);
  });
  const code = el("div", undefined, "listing");
  code.append(...colourLines(content.trimEnd()).map((parts, i) => {
    const line = el("div"), text = el("span");
    const indent = content.split("\n", i + 1)[i].search(/\S|$/);
    text.style.paddingLeft = `${indent + 2}ch`;   // wrapped lines start a little further in
    text.style.textIndent = `-${indent + 2}ch`;
    text.append(...parts);
    line.append(el("i", i + 1), text);
    return line;
  }));
  head.append(name, copy);
  card.append(head, code);
  return card;
}

// ---- the editor
function drawEditor() {
  const code = $("code").value, count = code ? code.split("\n").length : 0;
  colour($("paint"), code + "\n");  // the extra line keeps the last one from being cut off
  $("numbers").textContent = Array.from({ length: Math.max(count, 1) }, (_, i) => i + 1).join("\n");
  const functions = (code.match(/^\s*(async\s+)?def\s/gm) || []).length;
  $("size-info").textContent = count ? `${count} line${count === 1 ? "" : "s"}, ${functions} function${functions === 1 ? "" : "s"}` : "";
}
function setCode(code, name) {
  $("code").value = code;
  $("name").value = name;
  drawEditor();
  showError("");
}
async function loadExample() {
  const response = await fetch(online ? "example.py" : "/example.py");
  if (response.ok) setCode((await response.text()).trimEnd(), "shipping.py");
}

// ---- wiring
$("tab-paste").addEventListener("click", () => showTab("paste"));
$("tab-folder").addEventListener("click", () => showTab("folder"));
document.querySelector(".tabs").addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") showTab(mode === "paste" ? "folder" : "paste", true);
});
$("code").addEventListener("input", drawEditor);
$("example").addEventListener("click", loadExample);
$("clear").addEventListener("click", () => { setCode("", "my_code.py"); $("code").focus(); });
$("pick").addEventListener("click", () => $("folder").click());
$("folder").addEventListener("change", (e) => { pickFolder(e.target.files); });
$("input").addEventListener("submit", (e) => { e.preventDefault(); if (!$("go").disabled) start(mode); });
$("demo").addEventListener("click", () => start("demo"));
$("recheck").addEventListener("click", checkSetup);
$("stop").addEventListener("click", async () => {
  stopping = true;
  $("stop").disabled = true;
  $("stop-label").textContent = "Stopping...";
  try { await api("/api/stop", {}); } catch { stopping = false; }
});
for (const id of ["tests", "removed", "details"]) $("view-" + id).addEventListener("click", () => showView(id));
$("views").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  const ids = ["tests", "removed", "details"].filter((id) => !$("view-" + id).hidden);
  const at = ids.findIndex((id) => !$(id).hidden);
  showView(ids[(at + (e.key === "ArrowRight" ? 1 : ids.length - 1)) % ids.length], true);
});
$("again").addEventListener("click", () => {
  show("input");
  document.title = "TestPilot";
  checkSetup();
  document.querySelector(".work").scrollTop = 0;
  scrollTo(0, 0);
});

if (online) {
  $("key-provider").addEventListener("change", drawKeyLink);
  drawKeyLink();
  $("key-form").addEventListener("submit", (e) => {
    e.preventDefault();
    try {
      online.saveKey($("key-provider").value, $("key-value").value);
    } catch (error) {
      $("key-error").textContent = error.message;
      $("key-error").hidden = false;
      return;
    }
    $("key-value").value = "";
    $("key-error").hidden = true;
    checkSetup();
    $("go").focus();
  });
  $("forget").addEventListener("click", () => { online.forgetKey(); checkSetup(); });
  $("download").addEventListener("click", (e) => { e.preventDefault(); online.download(); });
}

(async () => {
  drawEditor();
  if (location.hash === "#folder") showTab("folder");
  const ready = checkSetup();
  const handed = online?.handedOver();  // started from the landing page
  if (handed) {
    if (handed.mode === "paste") setCode(handed.code, handed.name); else await loadExample();
    await ready;
    if (handed.mode === "demo" || setup.key_ok) start(handed.mode); else $("key-value").focus();
    return;
  }
  try {
    const job = await api("/api/job");
    if (!$("code").value) await loadExample();
    if (job) await follow(job);  // the page was refreshed or reopened
  } catch { /* the "lost contact" message is showing */ }
})();
