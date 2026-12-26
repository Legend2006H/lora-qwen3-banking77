import { renderReport } from "./report.js";

const $ = (id) => document.getElementById(id);
const input = $("message");
const pages = ["playground", "intents", "evaluation"];
const icons = {
  Cards: "credit-card",
  Transfers: "arrow-left-right",
  Payments: "wallet",
  Security: "lock-keyhole",
  Cash: "banknote",
  Account: "user-round",
  Exchange: "globe",
  "Top ups": "arrows-up-from-line",
};
let examples = {};
let activeRequest = null;
let ready = false;
let copyTimer;
let reportLoaded = false;

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "/assets/icons.svg#" + name);
  svg.append(use);
  return svg;
}

function notice(title, text = "", mode = "idle") {
  $("output").dataset.state = mode;
  $("response").hidden = true;
  $("notice").hidden = false;
  $("notice-title").textContent = title;
  $("notice-text").textContent = text;
  $("retry").hidden = mode !== "error";
  $("json").disabled = true;
  $("explanation").hidden = true;
  $("explain").setAttribute("aria-expanded", "false");
  document
    .querySelector(".orbit")
    .replaceChildren(
      icon(mode === "error" ? "circle-alert" : mode === "busy" ? "loader-circle" : "scan-line"),
    );
}

function controls() {
  const busy = Boolean(activeRequest);
  $("count").textContent = input.value.length + " / " + input.maxLength;
  $("clear").disabled = !input.value || busy;
  $("submit").disabled = busy || !ready || !input.value.trim();
  $("random").disabled = busy || !Object.keys(examples).length;
  input.readOnly = busy;
  $("cta").textContent = busy ? "Classifying…" : "Classify intent";
  $("composer").setAttribute("aria-busy", String(busy));
  document.querySelectorAll("button.example").forEach((el) => (el.disabled = busy));
}

function switchView() {
  const hash = location.hash.slice(1);
  const current = pages.includes(hash) ? hash : "playground";
  for (const page of pages) {
    $(page).hidden = page !== current;
    const link = document.querySelector('nav a[href="#' + page + '"]');
    if (page === current) {
      link.setAttribute("aria-current", "page");
      document.title = link.textContent.trim() + " · Banking77";
    } else link.removeAttribute("aria-current");
  }
  if (current === "evaluation" && !reportLoaded) {
    reportLoaded = true;
    renderReport($("report")).catch(() => {
      reportLoaded = false;
      $("report").textContent = "The evaluation report is unavailable. ";
      const retry = document.createElement("button");
      retry.className = "subtle";
      retry.textContent = "Retry";
      retry.onclick = switchView;
      $("report").append(retry);
    });
  }
  window.scrollTo(0, 0);
}

function setMode(json) {
  $("pretty").hidden = json;
  $("source").hidden = !json;
  $("json").setAttribute("aria-pressed", String(json));
}

function showPrediction(data, elapsed) {
  const entry = Object.hasOwn(examples, data.intent) ? examples[data.intent] : null;
  const [group, name] = entry || [
    data.valid ? "Banking" : "Unknown",
    data.valid ? data.intent : "Unrecognized intent",
  ];
  $("notice").hidden = true;
  $("output").dataset.state = "result";
  $("response").hidden = false;
  $("category").replaceChildren(
    icon(icons[group] || "circle-alert"),
    document.createTextNode(group),
  );
  $("label").textContent = name;
  $("intent").textContent = data.intent || "(empty response)";
  $("copy").disabled = !data.intent;
  $("valid").replaceChildren(
    icon(data.valid ? "circle-check" : "circle-alert"),
    document.createTextNode(data.valid ? "Valid label" : "Invalid label"),
  );
  $("valid").classList.toggle("invalid", !data.valid);
  $("elapsed").textContent =
    elapsed < 1000 ? Math.round(elapsed) + " ms" : (elapsed / 1000).toFixed(2) + " s";
  $("data").textContent = JSON.stringify(data, null, 2);
  $("json").disabled = false;
}

async function classify() {
  if (activeRequest || !input.value.trim() || !ready) return;
  activeRequest = new AbortController();
  const timer = setTimeout(() => activeRequest?.abort(), 60000);
  notice("Classifying message", "Waiting for the local model…", "busy");
  controls();
  try {
    const start = performance.now();
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: input.value.trim() }),
      signal: activeRequest.signal,
    });
    const data = await response.json();
    if (!response.ok) {
      if (response.status === 503) await checkHealth();
      if (ready)
        notice(
          response.status === 429 ? "Model busy" : "Unable to classify",
          typeof data.detail === "string" ? data.detail : "Check the message and try again.",
          "error",
        );
      return;
    }
    showPrediction(data, performance.now() - start);
  } catch (error) {
    const timedOut = error.name === "AbortError";
    if (!timedOut) setStatus(false);
    notice(
      timedOut ? "Request timed out" : "Connection lost",
      timedOut ? "Try a shorter message." : "Check that the local server is running.",
      "error",
    );
  } finally {
    clearTimeout(timer);
    activeRequest = null;
    controls();
  }
}

function setStatus(online) {
  ready = online;
  $("status").dataset.state = online ? "online" : "offline";
  $("status").textContent = online ? "Model online" : "Model offline";
  controls();
}

async function checkHealth() {
  try {
    const res = await fetch("/health", { cache: "no-store", signal: AbortSignal.timeout(10000) });
    const health = await res.json();
    setStatus(res.ok && health.status === "ok");
    if (!ready) notice("Model unavailable", health.detail || "Check your local setup.", "error");
  } catch {
    setStatus(false);
    notice("Server unavailable", "Check that the local server is running.", "error");
  }
}

function resetResult() {
  controls();
  if (ready) notice("Ready to classify", "Run the classifier to see the predicted intent.");
}

function tryExample(id) {
  if (activeRequest || !Object.hasOwn(examples, id)) return;
  if (location.hash !== "#playground") location.hash = "playground";
  input.value = examples[id][2];
  resetResult();
  if (ready) classify();
  if (window.innerWidth < 760) $("composer").scrollIntoView({ block: "start" });
  else window.scrollTo(0, 0);
}

function exampleButton(id, compact = false) {
  const [category, title, query] = examples[id];
  const button = document.createElement("button");
  button.className = "example";
  button.dataset.group = category;
  const top = document.createElement("span");
  top.className = "example-top";
  top.append(icon(icons[category]), document.createTextNode(title), icon("arrow-up-right"));
  const text = document.createElement("span");
  text.className = "query";
  text.textContent = query;
  button.append(top, text);
  if (!compact) {
    const raw = document.createElement("code");
    raw.textContent = id;
    button.append(raw);
  }
  button.onclick = () => tryExample(id);
  return button;
}

function filterLibrary() {
  const query = $("search").value.toLowerCase().trim().replaceAll("_", " ");
  const group = $("group").value;
  const matches = Object.keys(examples).filter((id) => {
    const [category, title, example] = examples[id];
    const terms = [id, category, title, example].join(" ").toLowerCase().replaceAll("_", " ");
    return (!group || category === group) && terms.includes(query);
  });
  $("found").textContent = matches.length
    ? matches.length + (matches.length === 1 ? " intent" : " intents")
    : "No matching intents. Try another search.";
  $("reset").hidden = matches.length !== 0;
  $("library").replaceChildren(...matches.map((id) => exampleButton(id)));
  controls();
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    $("toast").textContent = "Copied to clipboard";
  } catch {
    $("toast").textContent = "Clipboard blocked. Select the text to copy it.";
  }
  clearTimeout(copyTimer);
  $("toast").hidden = false;
  copyTimer = setTimeout(() => ($("toast").hidden = true), 2200);
}

$("composer").onsubmit = (event) => {
  event.preventDefault();
  classify();
};
input.oninput = resetResult;
input.onkeydown = (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    classify();
  }
};
if (/Mac|iPhone|iPad/.test(navigator.platform)) $("shortcut").textContent = "⌘ ↵";
$("clear").onclick = () => {
  input.value = "";
  resetResult();
  input.focus();
};
$("random").onclick = () => {
  const pool = Object.keys(examples).filter((id) => examples[id][2] !== input.value);
  tryExample(pool[Math.floor(Math.random() * pool.length)]);
};
$("json").onclick = () => setMode($("source").hidden);
$("copy").onclick = () => copy($("intent").textContent);
$("copy-json").onclick = () => copy($("data").textContent);
$("explain").onclick = () => {
  $("explanation").hidden = !$("explanation").hidden;
  $("explain").setAttribute("aria-expanded", String(!$("explanation").hidden));
};
document.addEventListener("click", (event) => {
  if (!event.target.closest("#explain, #explanation")) {
    $("explanation").hidden = true;
    $("explain").setAttribute("aria-expanded", "false");
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("explanation").hidden) $("explain").click();
});
$("retry").onclick = async () => {
  $("retry").disabled = true;
  if (!ready) await checkHealth();
  $("retry").disabled = false;
  if (ready) {
    resetResult();
    classify();
  }
};
$("search").oninput = filterLibrary;
$("group").onchange = filterLibrary;
$("reset").onclick = () => {
  $("group").value = "";
  $("search").value = "";
  filterLibrary();
  $("search").focus();
};
$("theme").onclick = () => {
  const root = document.documentElement;
  const theme = root.dataset.theme === "light" ? "dark" : "light";
  root.dataset.theme = theme;
  try {
    localStorage.setItem("banking77-theme", theme);
  } catch {
    /* Memory only. */
  }
};
window.addEventListener("hashchange", switchView);
switchView();
controls();

async function loadExamples() {
  try {
    const response = await fetch("/assets/examples.json");
    if (!response.ok) throw new Error();
    examples = await response.json();
    for (const category of Object.keys(icons).sort())
      $("group").add(new Option(category, category));
    const featured = [
      "pending_transfer",
      "transaction_charged_twice",
      "passcode_forgotten",
      "cash_withdrawal_charge",
    ];
    $("examples").replaceChildren(...featured.map((id) => exampleButton(id, true)));
    filterLibrary();
  } catch {
    $("examples").textContent = $("found").textContent = "Examples unavailable. Reload to retry.";
  }
}

await Promise.all([loadExamples(), checkHealth()]);
if (ready) {
  resetResult();
  // Only run the built-in example automatically. Never submit a restored user draft.
  if (!$("playground").hidden && input.value === input.defaultValue) classify();
}
