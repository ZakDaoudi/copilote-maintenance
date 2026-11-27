"use strict";
// Interface de démonstration. Tout texte venant de l'API (dont celui du modèle de langage)
// est inséré avec textContent (jamais interprété comme du HTML) : aucune injection possible.

const KEY_SENSORS = ["s4", "s11", "s7", "s12"];
const RISK = {
  vert: { icon: "✓", label: "Vert — normal" },
  jaune: { icon: "!", label: "Jaune — surveillance" },
  orange: { icon: "▲", label: "Orange — planifier" },
  rouge: { icon: "✕", label: "Rouge — immobiliser" },
};
const fmt = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 2 });
const fmt1 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1 });
const $ = (id) => document.getElementById(id);
let current = null; // { sensors, diag }

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (res.status === 429) {
    const wait = res.headers.get("Retry-After");
    throw new Error(`Trop de requêtes : réessayez dans ${wait || "quelques"} secondes.`);
  }
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail; } catch { /* corps non JSON */ }
    throw new Error(typeof detail === "string" && detail ? detail : `Erreur ${res.status}`);
  }
  return res.json();
}

function setStatus(node, text, isError = false) {
  node.textContent = text;
  node.classList.toggle("error", isError);
}

// ---------------------------------------------------------------- moteurs
async function loadEngines() {
  const select = $("engine");
  try {
    const engines = await api("/demo/engines");
    select.replaceChildren(...engines.map((e) =>
      el("option", { value: String(e.unit),
        text: `Moteur ${e.unit} — ${e.n_cycles} vols observés — panne réelle ${e.true_rul} vols plus tard` })));
    select.value = "31";
  } catch (err) {
    select.replaceChildren(el("option", { text: "Indisponible" }));
    setStatus($("diag-status"), err.message, true);
  }
}

// ---------------------------------------------------------------- graphiques
const W = 320, H = 150, M = { l: 52, r: 10, t: 8, b: 22 };
const NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}

function drawChart(cycles, s, finding) {
  const lo = s.healthy_mean - 2 * s.healthy_std, hi = s.healthy_mean + 2 * s.healthy_std;
  let min = Math.min(lo, ...s.values), max = Math.max(hi, ...s.values);
  const pad = (max - min) * 0.08 || 1; min -= pad; max += pad;
  const x0 = cycles[0], x1 = cycles[cycles.length - 1] === x0 ? x0 + 1 : cycles[cycles.length - 1];
  const x = (c) => M.l + ((c - x0) / (x1 - x0)) * (W - M.l - M.r);
  const y = (v) => M.t + (1 - (v - min) / (max - min)) * (H - M.t - M.b);

  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `${s.label} : ${s.values.length} cycles, dernière valeur ${fmt.format(s.values.at(-1))}` });
  root.append(svg("rect", { class: "band", x: M.l, width: W - M.l - M.r, y: y(hi), height: Math.max(1, y(lo) - y(hi)) }));
  for (const v of [min + pad, (min + max) / 2, max - pad]) {
    root.append(svg("line", { class: "grid", x1: M.l, x2: W - M.r, y1: y(v), y2: y(v) }));
    const t = svg("text", { class: "axis-text", x: M.l - 6, y: y(v) + 3, "text-anchor": "end" });
    t.textContent = fmt.format(v);
    root.append(t);
  }
  for (const c of [x0, Math.round((x0 + x1) / 2), x1]) {
    const t = svg("text", { class: "axis-text", x: x(c), y: H - 6, "text-anchor": "middle" });
    t.textContent = String(c);
    root.append(t);
  }
  const d = s.values.map((v, i) => `${i ? "L" : "M"}${x(cycles[i]).toFixed(1)},${y(v).toFixed(1)}`).join("");
  root.append(svg("path", { class: "line", d }));
  root.append(svg("circle", { class: "dot", r: 4, cx: x(cycles.at(-1)), cy: y(s.values.at(-1)) }));

  // Survol : réticule + info-bulle sur le cycle le plus proche.
  const cross = svg("line", { class: "cross", y1: M.t, y2: H - M.b, visibility: "hidden" });
  const hoverDot = svg("circle", { class: "dot", r: 4, visibility: "hidden" });
  const hit = svg("rect", { x: M.l, y: 0, width: W - M.l - M.r, height: H, fill: "transparent" });
  root.append(cross, hoverDot, hit);

  const z = finding ? `z = ${finding.z > 0 ? "+" : ""}${fmt1.format(finding.z)} · ${finding.status}` : "";
  const box = el("figure", { class: "chart" },
    el("figcaption", { class: "chart-title" }, el("span", { text: s.label }), el("span", { class: "z", text: z })),
    root);
  const tip = el("div", { class: "tooltip", hidden: "" });
  box.append(tip);

  const move = (evt) => {
    const pt = root.getBoundingClientRect();
    const sx = ((evt.clientX - pt.left) / pt.width) * W;
    const c = x0 + ((sx - M.l) / (W - M.l - M.r)) * (x1 - x0);
    let i = 0;
    while (i < cycles.length - 1 && Math.abs(cycles[i + 1] - c) <= Math.abs(cycles[i] - c)) i++;
    const cx = x(cycles[i]), cy = y(s.values[i]);
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
    hoverDot.setAttribute("cx", cx); hoverDot.setAttribute("cy", cy); hoverDot.setAttribute("visibility", "visible");
    tip.textContent = `Cycle ${cycles[i]} · ${fmt.format(s.values[i])}`;
    tip.style.left = `${(cx / W) * pt.width + (pt.left - box.getBoundingClientRect().left)}px`;
    tip.style.top = `${(cy / H) * pt.height + (pt.top - box.getBoundingClientRect().top)}px`;
    tip.hidden = false;
  };
  const leave = () => { cross.setAttribute("visibility", "hidden"); hoverDot.setAttribute("visibility", "hidden"); tip.hidden = true; };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerdown", move);
  hit.addEventListener("pointerleave", leave);
  return box;
}

function renderCharts() {
  if (!current) return;
  const showAll = $("all-sensors").checked;
  const findings = Object.fromEntries((current.diag.sensor_findings || []).map((f) => [f.sensor, f]));
  const list = current.sensors.sensors.filter((s) => showAll || KEY_SENSORS.includes(s.sensor));
  $("charts").replaceChildren(...list.map((s) => drawChart(current.sensors.cycles, s, findings[s.sensor])));
}

// ---------------------------------------------------------------- diagnostic
function sourceItem(s) {
  const li = el("li", { text: `[${s.ref}] ${s.source.split("/").pop()} › ${s.section}` });
  if (s.fictional) li.append(el("span", { class: "tag", text: "manuel fictif" }));
  return li;
}

// Résumé en langage courant, pour un lecteur non spécialiste.
const RUL_CAP = 125; // le modèle est entraîné avec une cible plafonnée à 125 cycles
function plainSummary(pred, truth, riskLabel) {
  if (pred == null) return "Diagnostic impossible : les données de ce moteur ne sont pas exploitables.";
  let text = `En clair : selon l'IA, ce moteur peut encore effectuer environ ${Math.round(pred)} vols avant la panne.`;
  if (truth != null) {
    const gap = Math.abs(pred - truth);
    if (truth > RUL_CAP && pred >= RUL_CAP - 15) {
      text += ` En réalité il lui en restait ${truth} : au-delà d'environ ${RUL_CAP} vols, l'IA se contente de signaler un moteur en bonne santé, ce qui est le bon message.`;
    } else {
      const quality = gap <= 10 ? "très proche de la réalité" : gap <= 25 ? "assez proche de la réalité" : "éloignée de la réalité";
      text += ` En réalité il lui en restait ${truth} : l'estimation est ${quality} (écart de ${Math.round(gap)} vols).`;
    }
  }
  if (riskLabel) text += ` Niveau d'alerte : ${riskLabel.toLowerCase()}.`;
  return text;
}

function renderDiagnosis(diag, sensors, unit) {
  const pred = diag.rul_cycles, truth = diag.true_rul;
  $("t-pred").textContent = pred == null ? "–" : fmt1.format(pred);
  $("t-true").textContent = truth == null ? "–" : String(truth);
  $("t-err").textContent = pred == null ? "–" : `${pred - truth > 0 ? "+" : ""}${fmt1.format(pred - truth)}`;
  const level = diag.risk?.level;
  const risk = $("t-risk");
  risk.dataset.level = level || "";
  risk.replaceChildren(el("span", { class: "risk-icon", "aria-hidden": "true", text: RISK[level]?.icon || "?" }),
    el("span", { text: RISK[level]?.label || "Indéterminé" }));
  $("risk-reason").textContent = diag.risk?.reason || "";
  $("plain").textContent = plainSummary(pred, truth, RISK[level]?.label);

  const report = diag.report;
  $("r-summary").textContent = report.summary;
  $("r-explanation").textContent = report.explanation;
  $("r-actions").replaceChildren(...report.actions.map((a) => {
    const li = el("li", { text: a.action });
    if (a.sources?.length) li.append(el("span", { class: "ref", text: a.sources.map((n) => `[${n}]`).join(" ") }));
    return li;
  }));
  $("r-sources").replaceChildren(...(report.sources.length ? report.sources.map(sourceItem)
    : [el("li", { text: "Aucune source citée (rapport généré par les règles)." })]));
  $("r-writer").textContent = `Rapport rédigé par : ${report.generated_by}. Moteur ${unit}, modèle de prédiction : ${diag.model || "–"}.`;

  $("trace").replaceChildren(...diag.trace.map((t) =>
    el("li", {}, `${t.step} — ${t.detail} `, el("span", { class: "ms", text: `(${t.duration_ms} ms)` }))));
  const all = sensors.sensors.map((s) => {
    const f = (diag.sensor_findings || []).find((x) => x.sensor === s.sensor);
    return el("tr", {},
      el("td", { text: s.label }),
      el("td", { class: "num", text: f ? fmt.format(f.recent_mean) : "–" }),
      el("td", { class: "num", text: f ? `${f.z > 0 ? "+" : ""}${fmt1.format(f.z)}` : "–" }),
      el("td", { text: f ? f.status : "–" }));
  });
  $("sensor-table").replaceChildren(...all);

  current = { sensors, diag };
  renderCharts();
  $("result").hidden = false;
}

async function runDiagnosis(evt) {
  evt.preventDefault();
  const unit = $("engine").value;
  const button = $("run");
  button.disabled = true;
  setStatus($("diag-status"), "Diagnostic en cours : qualité des données, prédiction, capteurs, documentation, rapport…");
  try {
    const [sensors, diag] = await Promise.all([
      api(`/demo/engines/${unit}/sensors`),
      api(`/agent/demo/${unit}`, { method: "POST" }),
    ]);
    const total = diag.trace.reduce((acc, t) => acc + t.duration_ms, 0);
    renderDiagnosis(diag, sensors, unit);
    setStatus($("diag-status"), `Diagnostic terminé en ${fmt1.format(total / 1000)} s.`);
  } catch (err) {
    setStatus($("diag-status"), err.message, true);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------- assistant
async function ask(evt) {
  evt?.preventDefault();
  const question = $("question").value.trim();
  if (question.length < 3) return;
  const button = $("ask");
  button.disabled = true;
  setStatus($("ask-status"), "Recherche dans la documentation…");
  try {
    const res = await api("/assistant/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    $("a-text").textContent = res.answer;
    $("a-sources").replaceChildren(...res.sources.map(sourceItem));
    $("a-meta").textContent = `${res.answerable ? "Réponse sourcée" : "Information absente de la documentation"} · ${res.model} · ${fmt1.format(res.latency_ms / 1000)} s`;
    $("answer").classList.toggle("refused", !res.answerable);
    $("answer").hidden = false;
    setStatus($("ask-status"), "");
  } catch (err) {
    setStatus($("ask-status"), err.message, true);
  } finally {
    button.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  loadEngines();
  $("diag-form").addEventListener("submit", runDiagnosis);
  $("ask-form").addEventListener("submit", ask);
  $("all-sensors").addEventListener("change", renderCharts);
  for (const ex of document.querySelectorAll(".example")) {
    ex.addEventListener("click", () => { $("engine").value = ex.dataset.unit; $("diag-form").requestSubmit(); });
  }
  for (const chip of document.querySelectorAll("#suggestions .chip")) {
    chip.addEventListener("click", () => { $("question").value = chip.textContent; ask(); });
  }
});
