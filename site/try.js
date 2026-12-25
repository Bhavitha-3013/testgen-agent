"use strict";
// The code box in the hero. It works when web.py serves this page (it adds data-live to <html>) and on
// the published website (data-online too), where the app runs the agent inside the visitor's browser.
// Opened as a file or hosted as a static site, the page shows how to start the web app instead.
(() => {
  const $ = (id) => document.getElementById(id);
  if (!document.documentElement.hasAttribute("data-live")) {
    if (location.protocol === "file:") {  // opened on the owner's own computer
      $("local-link").href = "http://127.0.0.1:8765/";
      $("local-link").textContent = "Then open it here";
    }
    return;
  }
  const online = document.documentElement.hasAttribute("data-online");
  const code = $("try-code"), name = $("try-name");
  let colour = null;  // from the app's highlight.js, once it has loaded
  const paint = () => {
    if (colour) colour($("try-paint"), code.value + "\n");
    else $("try-paint").textContent = code.value + "\n";
  };
  const fail = (text, link) => {
    $("try-error").replaceChildren(text);
    $("try-error").hidden = !text;
    if (!link) return;
    const a = document.createElement("a");
    a.href = "app/";
    a.textContent = link;
    $("try-error").append(" ", a);
  };
  const busy = (on) => {
    $("try-go").disabled = $("try-demo").disabled = on;
    $("try-go").querySelector("span").textContent = on ? "Starting..." : "Run Test Agent";
  };

  const script = document.createElement("script");
  script.src = "app/highlight.js";
  script.onload = () => { colour = window.colourCode; paint(); };
  document.body.append(script);

  const json = async (path, body) => {
    const response = await fetch(path, body && {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }).catch(() => { throw new Error("TestPilot isn't answering. Check that the PowerShell window is still open."); });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Something went wrong.");
    return data;
  };
  const provider = (setup) => setup.provider[0].toUpperCase() + setup.provider.slice(1);

  async function run(mode) {
    fail("");
    if (mode === "paste" && !code.value.trim()) {
      fail("Paste some Python code first.");
      return code.focus();
    }
    if (online) {  // the app picks this up and starts the run, or asks for a key first
      try {
        sessionStorage.setItem("testpilot-run", JSON.stringify({ mode, code: code.value, name: name.value }));
      } catch {
        return fail("Your browser didn't let this page pass the code on.", "Open the app and paste it there");
      }
      location.href = "app/";
      return;
    }
    busy(true);
    try {
      const job = await json("/api/job");
      if (job && job.state === "running") return fail(`A run is already in progress for ${job.title}.`, "View it");
      const setup = await json("/api/setup");
      const missing = !setup.packages_ok ? "Some Python packages are missing." : !setup.docker_ok ? "Docker is offline."
        : mode === "paste" && !setup.key_ok ? `The ${provider(setup)} API key is missing.` : "";
      if (missing) return fail(missing, "Show setup steps");
      await json("/api/run", { mode, code: code.value, name: name.value, size: "normal" });
      location.href = "/app/";  // the app picks up the run that just started
    } catch (error) {
      fail(error.message);
    } finally {
      busy(false);
    }
  }

  code.addEventListener("input", paint);
  $("try").addEventListener("submit", (e) => { e.preventDefault(); if (!$("try-go").disabled) run("paste"); });
  $("try-demo").addEventListener("click", () => run("demo"));
  $("try-clear").addEventListener("click", () => { code.value = ""; name.value = "my_code.py"; paint(); fail(""); code.focus(); });

  (async () => {
    if (!online) json("/api/setup").then((setup) => {
      $("try-privacy").textContent = setup.provider === "ollama" ? "Code stays on this computer." : `Code is sent to ${provider(setup)}.`;
    }).catch(() => {});
    if (!code.value) {
      const response = await fetch(online ? "app/example.py" : "/example.py").catch(() => null);
      if (response && response.ok && !code.value) {
        code.value = (await response.text()).trimEnd();
        name.value = "shipping.py";
      }
    }
    paint();
  })();
})();
