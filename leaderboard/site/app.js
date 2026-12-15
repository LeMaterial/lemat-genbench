// LeMat-GenBench board: a static page over data/board.json (built by build_data.py).
// Routes: #/ (leaderboard), #/m/<id>[?f=…&vs=…] (overview and statistics), #/s/<id> (structures), #/compare/<a>/<b>[/<c>…], #/submit, #/about.

import { ELEMENT, cifBlock, crystalView, elementsOf, formulaHtml, sgHtml, sgText } from "./crystal.js";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const app = $("#app");
const isHttpLink = (v) => typeof v === "string" && /^https?:\/\/[^\s/]+\.[^\s]+$/.test(v.trim());

const store = {
  get(key, fallback) {
    try {
      const v = localStorage.getItem(`lgb:${key}`);
      return v == null ? fallback : JSON.parse(v);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`lgb:${key}`, JSON.stringify(value));
    } catch {}
  },
};

// ---------- numbers and labels ----------

const nf = (v, digits = 2) =>
  v == null || !Number.isFinite(v) ? "—" : v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const int = (v) => (v == null ? "—" : Math.round(v).toLocaleString("en-US"));
const gpuTime = (h) => (h >= 1 ? `${nf(h, 1)} GPU-hours` : h * 60 >= 1 ? `${nf(h * 60, 0)} GPU-minutes` : `${nf(h * 3600, 0)} GPU-seconds`);
const signed = (v, digits) => (v > 0 ? "+" : v < 0 ? "−" : "±") + nf(Math.abs(v), digits);
const arrow = (dir) => (dir > 0 ? "↑" : dir < 0 ? "↓" : "");
const directionLabel = (dir) => (dir > 0 ? "Higher is better." : dir < 0 ? "Lower is better." : "Read this metric with the other columns.");
const ordinal = (n) => n + (["th", "st", "nd", "rd"][(n % 100 > 10 && n % 100 < 14) || n % 10 > 3 ? 0 : n % 10]);

const FAMILIES = ["yield", "energy", "distribution", "diversity", "hhi"];
const FAMILY_LABEL = { yield: "Yield", energy: "Energy", distribution: "Distribution", diversity: "Diversity", hhi: "Supply risk" };
const famColor = (f) => `var(--f-${f})`;
const BASELINE_LABEL = { in: "dataset", out: "dataset, out of distribution", nonml: "non-ML" };
const BASELINE_TIP = {
  in: "Baseline: a sample of a known-materials dataset, in distribution with respect to the reference. Not ranked.",
  out: "Baseline: a sample of a known-materials dataset, out of distribution with respect to the reference. Not ranked.",
  nonml: "Baseline: structures from a non-ML generator. Not ranked.",
};
const TRANSFORM = {
  half_point: (a) => `1 at 0, ½ at ${a}`,
  ratio: (a) => `full marks from ${a}`,
  linear: (a) => `1 at 0, 0 at ${a}`,
};

// Model families (not the score families above) and provenance tiers; see design.md.
const KINDS = ["llm", "autoregressive", "diffusion", "flow", "other", "unknown"];
const KIND_LABEL = { llm: "LLM", autoregressive: "Autoregressive", diffusion: "Diffusion", flow: "Flow", other: "Other", unknown: "Not known" };
const KIND_TIP = {
  llm: "Language model trained on crystal text such as CIF files.",
  autoregressive: "Sequence model over other tokens, for example Wyckoff positions or symmetry.",
  diffusion: "Diffusion model, including latent diffusion.",
  flow: "Flow matching or stochastic interpolants.",
  other: "GFlowNets and other generators.",
  unknown: "Not disclosed by the submitter and not found in public sources.",
};
const TIERS = {
  reproduced: ["sampled by LeMat-GenBench", "LeMat-GenBench sampled the model itself, from its public checkpoint or a retrain with the authors' code."],
  open: ["open checkpoint", "The weights are public, so the samples can be regenerated."],
  paper: ["paper, no checkpoint", "A paper describes the model, but no public checkpoint was found, so the samples cannot be regenerated."],
  samples: ["samples only", "No paper and no public checkpoint: only the submitted samples. Hidden unless Samples only is on under Show."],
};
// Protocol v2 runs carry these marks instead of the tiers, shown on the board and on the submit page.
const MARKS = {
  checked: ["⭐", "Checked", "LeMat-GenBench sampled the model itself, or a script or private image came with the structures and a rerun of a few batches matches them."],
  open: ["🔓", "Open checkpoint", "Only structures were submitted, but the weights are public, so the structures can be regenerated."],
  structures: ["🔒", "Structures only", "Only structures were submitted, and the weights are not public. The run is scored and ranked in the same way."],
};
const LINK_ICON = {
  Paper: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h4"/>',
  Code: '<path d="m16 18 6-6-6-6M8 6l-6 6 6 6"/>',
  Checkpoint: '<path d="M21 8 12 3 3 8v8l9 5 9-5z"/><path d="m3 8 9 5 9-5M12 13v8"/>',
  Structures: '<circle cx="6" cy="6" r="2.2"/><circle cx="18" cy="6" r="2.2"/><circle cx="6" cy="18" r="2.2"/><circle cx="18" cy="18" r="2.2"/><circle cx="12" cy="12" r="2.2"/><path d="m7.8 7.8 2.4 2.4M16.2 7.8l-2.4 2.4M7.8 16.2l2.4-2.4M16.2 16.2l-2.4-2.4"/>',
};
const VIEW_ICON = {
  overview: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  discovery: '<circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5 5-2Z"/>',
  energy: '<path d="m13 2-9 12h7l-1 8 10-12h-7l1-8Z"/>',
  distribution: '<path d="M3 3v18h18M7 17v-4h3v4M12 17V7h3v10M17 17v-7h3v7"/>',
  diversity: '<circle cx="6" cy="7" r="3"/><rect x="13" y="4" width="6" height="6" rx=".8"/><path d="m12 13 4.5 7.5h-9L12 13Z"/>',
  hhi: '<path d="M12 21s7-3 7-9V6l-7-3-7 3v6c0 6 7 9 7 9Z"/><path d="M12 8v4m0 4h.01"/>',
  compute: '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx=".5"/><path d="M9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m12 0h3m-18 6h3m12 0h3"/>',
};
const icon = (paths, cls = "link-icon") =>
  `<svg viewBox="0 0 24 24" width="16" height="16" class="${cls}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
const GITHUB_ICON = '<span class="link-icon link-icon-github" aria-hidden="true"></span>';
const LINK_PLATFORM = new Map([
  ["github.com", "github"],
  ["huggingface.co", "hugging-face.svg"],
  ["hf.co", "hugging-face.svg"],
  // https://arxiv.org/static/browse/0.3.4/images/icons/favicon-32x32.png
  ["arxiv.org", "arxiv.png"],
  ["export.arxiv.org", "arxiv.png"],
]);

function linkIcon(url, fallback = "") {
  let destination;
  try {
    destination = new URL(url);
  } catch {
    return fallback;
  }
  if (destination.protocol !== "https:" && destination.protocol !== "http:") return fallback;
  const platform = LINK_PLATFORM.get(destination.hostname.replace(/^www\./, ""));
  if (platform === "github") return GITHUB_ICON;
  return platform ? `<img class="link-icon" src="icons/${platform}" width="16" height="16" alt="">` : fallback;
}

const FLASK = `<svg viewBox="0 0 24 24" class="inline-block size-[1.05em] shrink-0 align-[-0.15em] text-warn-ink" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-label="experimental" role="img"><path d="M9 3h6M10 3v6.2l-5.6 9.4A1.6 1.6 0 0 0 5.8 21h12.4a1.6 1.6 0 0 0 1.4-2.4L14 9.2V3"/><path d="M7.2 15h9.6"/></svg>`;
const EXP_NOTE = "Experimental: shown only with the Experimental switch on; not an agreed benchmark number.";

let D, COL, RUN;

const fmt = (key, v) => minus(nf(v, COL[key]?.digits ?? 2));
const trainingText = (r) => (r.baseline ? BASELINE_LABEL[r.baseline] : r.training.join(" + ") || "not given");
const fullName = (r) => `${r.model} (${trainingText(r)})${r.prerelaxed ? ", pre-relaxed" : ""}`;
const protocolN = (r) => D.protocols[r.protocol] ?? D.standard_n;
const nonstandard = (r) => r.values.n !== protocolN(r);
// A protocol v2 run with fewer attempts than the protocol asks for is shown greyed and not ranked.
const partial = (r) => r.protocol === "v2" && !r.baseline && r.values.n < protocolN(r);
const PROTOCOL_TIP = {
  v1: "Protocol v1\n2,500 structures per run, submitted raw or pre-relaxed: the runs of the current leaderboard.",
  v2: "Protocol v2\n10,000 raw attempts per run, failures counted; the benchmark relaxes every structure.",
};
// The same model's run under another protocol: same training data first, raw before pre-relaxed.
function counterpart(r, protocol) {
  const cost = (o) => 2 * (trainingText(o) !== trainingText(r)) + o.prerelaxed;
  return D.runs.filter((o) => o.protocol === protocol && o.model === r.model).sort((a, b) => cost(a) - cost(b))[0];
}
const kindOf = (r) => r.family ?? "unknown";
const markOf = (r) => (r.protocol !== "v2" || r.baseline ? null : r.sampled_by === "benchmark" ? "checked" : r.checkpoint ? "open" : "structures");
// A run's provenance as [label, meaning]: its mark under protocol v2, its tier under v1.
const provenance = (r) => {
  const k = markOf(r);
  return k ? [`${MARKS[k][0]} ${MARKS[k][1]}`, MARKS[k][2]] : r.tier ? TIERS[r.tier] : null;
};
const rejection = (r) => (r.sampling?.n_drawn ? 1 - r.values.n / r.sampling.n_drawn : null);
const shownCol = (k) => S.exp || !COL[k].experimental;

// A column's tooltip: the plain sentence first, then the direction, then the exact definition.
function colTip(c) {
  const mode =
    S.proto !== "v2"
      ? ""
      : !S.relax
        ? c.relaxed === "raw" ? "" : "Raw: measured on the submitted structures."
        : c.relaxed === "mean"
          ? `Relaxed: the mean of ORB, MACE and UMA, each judging the structures it relaxed.${c.relaxed_provisional ? ` ${PROVISIONAL}` : ""}`
          : c.relaxed === "none" ? "Not measured on the relaxed structures: switch to Raw to see it." : "Measured on the submitted structures in both modes.";
  const detail = [c.def, c.kind === "rate" ? "Percent of all submitted structures." : "", mode, c.experimental ? EXP_NOTE : ""].filter(Boolean).join(" ");
  return `<div class="font-semibold">${c.experimental ? `${FLASK} ` : ""}${esc(c.label)}${c.unit ? ` <span class="font-normal text-muted">${esc(c.unit)}</span>` : ""}</div>
    <div class="mt-1 text-ink">${esc(c.plain)}</div><div class="mt-1 font-semibold text-ink-2">${directionLabel(c.dir)}</div>
    <div class="mt-1.5 border-t border-line pt-1.5 text-[12px] text-muted">${esc(detail)}</div>`;
}

function familyOf(c) {
  const m = c.key.match(/^(grade|points)_(.+)$/);
  if (m) return m[2] === "base" ? "yield" : FAMILY_LABEL[m[2]] ? m[2] : null;
  if (c.key === "score" || c.key === "yield" || c.group === "discovery") return "yield";
  return ["energy", "distribution", "diversity", "hhi"].includes(c.group) ? c.group : null;
}

// ---------- tooltip ----------

const tip = $("#tip");
let tipFor = null;
function showTip(el) {
  const col = COL[el.dataset.tipcol];
  const text = el.dataset.tip ?? "";
  if (!col && !text) return;
  const [head, ...rest] = text.split("\n");
  tip.innerHTML = col ? colTip(col) : `<div class="font-semibold">${esc(head)}</div>${rest.map((l) => `<div class="mt-0.5 text-ink-2">${esc(l)}</div>`).join("")}`;
  tip.classList.remove("hidden");
  const r = el.getBoundingClientRect();
  const t = tip.getBoundingClientRect();
  const x = Math.max(8, Math.min(r.left + r.width / 2 - t.width / 2, innerWidth - t.width - 8));
  const y = r.top - t.height - 8 < 8 ? r.bottom + 8 : r.top - t.height - 8;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
function hideTip() {
  tipFor = null;
  tip.classList.add("hidden");
}
function onTipTarget(e) {
  const el = e.target.closest?.("[data-tip],[data-tipcol]");
  if (el === tipFor) return;
  if (!el) return hideTip();
  tipFor = el;
  showTip(el);
}
document.addEventListener("pointerover", onTipTarget);
document.addEventListener("focusin", onTipTarget);
document.addEventListener("focusout", hideTip);
addEventListener("scroll", hideTip, true);

const tipAttr = (text) => (text ? ` data-tip="${esc(text)}"` : "");

// ---------- theme ----------

$("#theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  try {
    localStorage.setItem("theme", dark ? "light" : "dark");
  } catch {}
});

// ---------- menu (below lg, where the header has no room for its links) ----------

function setMenu(open) {
  $("#nav").toggleAttribute("data-open", open);
  $("#menu").setAttribute("aria-expanded", open);
}
$("#menu").addEventListener("click", () => setMenu(!$("#nav").hasAttribute("data-open")));
document.addEventListener("click", (e) => {
  if (!e.target.closest("body > header") || e.target.closest("header a")) setMenu(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || !$("#nav").hasAttribute("data-open")) return;
  setMenu(false);
  $("#menu").focus();
});

// ---------- shared marks ----------

const chipCls = "cursor-help whitespace-nowrap rounded border px-1.5 py-px text-[11px] font-semibold uppercase tracking-wide";

// What a reader should keep in mind about a run, each with its explanation.
function flags(r) {
  const out = [];
  if (r.baseline) out.push({ text: { in: "dataset", out: "dataset, OOD", nonml: "non-ML" }[r.baseline], tip: BASELINE_TIP[r.baseline], baseline: true });
  if (!markOf(r) && r.tier && r.tier !== "open")
    out.push({
      text: { reproduced: "reproduced", paper: "no checkpoint", samples: "samples only" }[r.tier],
      tip: `Provenance: ${TIERS[r.tier][0]}\n${TIERS[r.tier][1]}`,
      cls: r.tier === "reproduced" ? "border-brand/50 bg-brand-soft text-brand-ink" : "",
    });
  const rej = rejection(r);
  if (rej > 0) out.push({ text: `filtered ${nf(100 * rej, 0)}%`, tip: `Rejection sampling\n${nf(100 * rej, 1)}% of the generated structures were discarded before submission: ${r.sampling.rejection_filter || "filter not described"}.` });
  if (nonstandard(r))
    out.push({ text: `${int(r.values.n)} structures`, tip: `${int(r.values.n)} structures, not ${int(protocolN(r))}\n${partial(r) ? "Fewer attempts than protocol v2 asks for, so the run is shown greyed and not ranked." : "Rates use this smaller count, so the margin of error is wider."}` });
  if (r.prerelaxed) out.push({ text: "pre-relaxed", tip: "Pre-relaxed\nSubmitted after relaxation, under protocol v1. Protocol v2 submissions are raw." });
  return out;
}

const rlChip = (r) =>
  r.post_training === "rl"
    ? `<span class="${chipCls} border-warn-ink/40 bg-warn-bg text-warn-ink"${tipAttr(`RL-tuned\n${r.post_training_note || "Method not disclosed."}\nTuned with a reward, often on the quantities this benchmark measures. Hide them with RL-tuned under Show.`)}>RL</span>`
    : "";

// A v2 run's mark as its emoji, with the name and meaning on hover.
const markIcon = (r, k = markOf(r)) => (k ? `<span class="cursor-help" aria-label="${MARKS[k][1]}"${tipAttr(`${MARKS[k][1]}\n${MARKS[k][2]}`)}>${MARKS[k][0]}</span>` : "");

function markers(r, { paper = true } = {}) {
  const out = [markIcon(r), rlChip(r),...flags(r).map((f) => `<span class="${chipCls} ${f.cls || "border-line-2 text-muted"}"${tipAttr(f.tip)}>${esc(f.text)}</span>`)];
  if (r.paper && paper)
    out.push(`<a href="${esc(r.paper)}" target="_blank" rel="noopener" class="text-muted no-underline hover:text-brand-ink" data-tip="Paper\n${esc(r.paper)}" aria-label="paper">${linkIcon(r.paper, icon(LINK_ICON.Paper))}</a>`);
  return out.filter(Boolean).join(" ");
}

// The same facts as plain text, for the second line of a board row.
const conditions = (r, training) =>
  [
    training ? esc(trainingText(r)) : "",
    ...flags(r).map((f) => `<span class="cursor-help${f.cls ? " text-brand-ink" : ""}"${tipAttr(f.tip)}>${esc(f.baseline ? `baseline · ${f.text}` : f.text)}</span>`),
  ]
    .filter(Boolean)
    .join(" · ");

function pointsSegments(r) {
  const v = r.values;
  return [
    ["yield", v.points_base, "Yield base", "Half of the yield, kept whatever the quality."],
    ...FAMILIES.slice(1).map((f) => [f, v[`points_${f}`], `${FAMILY_LABEL[f]} points`, `Grade ${nf(v[`grade_${f}`], 2)}`]),
    ["lost", v.points_lost, "Lost to quality", "The part of the yield the quality grade did not earn."],
  ];
}

// A stacked bar of where the score comes from; its full length is the yield.
function pointsBar(r, scale, height = "h-2.5") {
  const y = r.values.yield || 0;
  if (!y) return `<div class="${height} w-full rounded-full bg-track" data-tip="No SUN or mSUN structures: yield 0"></div>`;
  const segs = pointsSegments(r)
    .filter(([, v]) => v > 1e-9)
    .map(([f, v, label, note]) => {
      const fill = f === "lost" ? `class="hatch h-full min-w-[2px]"` : `class="h-full min-w-[2px]" style="background:${famColor(f)};flex:${v} 1 0"`;
      const style = f === "lost" ? ` style="flex:${v} 1 0"` : "";
      return `<div ${fill}${style}${tipAttr(`${label}: ${nf(v, 2)} pts\n${note}`)}></div>`;
    })
    .join("");
  return `<div class="flex ${height} gap-[2px] overflow-hidden rounded-full" style="width:${Math.max(2, (100 * y) / scale)}%">${segs}</div>`;
}

function familyLegend() {
  return `<ul class="flex flex-wrap items-center gap-x-4 gap-y-1 text-[13px] text-ink-2">
    ${FAMILIES.map((f) => `<li class="flex items-center gap-1.5"><span class="size-2.5 rounded-sm" style="background:${famColor(f)}"></span>${f === "yield" ? "Yield base" : FAMILY_LABEL[f]}</li>`).join("")}
    <li class="flex items-center gap-1.5"><span class="hatch size-2.5 rounded-sm"></span>Lost to quality</li>
  </ul>`;
}

const SUN_FILL = "background:var(--f-yield)";
const MSUN_FILL = "background:color-mix(in oklab, var(--f-yield) 45%, var(--surface))";

// Where the attempts went: SUN, mSUN, other valid, invalid, as shares of all structures.
function attempts(r) {
  const c = r.counts;
  const n = r.values.n;
  const parts = [
    ["SUN", c.sun || 0, SUN_FILL, "Stable, unique and novel"],
    ["mSUN", c.msun || 0, MSUN_FILL, "Metastable, unique and novel"],
    ["Other valid", Math.max(0, (c.valid || 0) - (c.sun || 0) - (c.msun || 0)), "background:var(--peer)", "Valid but not SUN or mSUN: unstable, duplicated or already known"],
    ["Invalid", Math.max(0, n - (c.valid || 0)), "", "Failed a validity check"],
  ];
  return parts.map(([label, k, style, note]) => ({ label, k, share: (100 * k) / n, style, note }));
}

function attemptsBar(r, height = "h-3") {
  return `<div class="flex ${height} w-full gap-[2px] overflow-hidden rounded-full">${attempts(r)
    .filter((p) => p.k > 0)
    .map((p) => `<div class="${p.style ? "" : "hatch "}h-full min-w-[2px]" style="flex:${p.k} 1 0;${p.style}"${tipAttr(`${p.label}: ${int(p.k)} (${nf(p.share, 1)}%)\n${p.note}`)}></div>`)
    .join("")}</div>`;
}

function attemptsLegend(r, withValues = true) {
  return `<ul class="mt-3 grid grid-cols-2 gap-x-6 gap-y-1.5 text-[13px] sm:grid-cols-4">${attempts(r)
    .map(
      (p) => `<li class="flex items-start gap-2"><span class="${p.style ? "" : "hatch "}mt-1 size-2.5 shrink-0 rounded-sm" style="${p.style}"></span>
      <span><span class="font-semibold">${p.label}</span>${withValues ? `<br><span class="num text-ink-2">${nf(p.share, 1)}%</span> <span class="num text-muted">· ${int(p.k)}</span>` : ""}</span></li>`,
    )
    .join("")}</ul>`;
}

// A row of dots: one per peer, highlighted marks on top. The better end is on the right.
function strip(key, peers, marks, axis = true) {
  const c = COL[key];
  const vals = [...peers, ...marks.map((m) => m.run)].map((r) => r.values[key]).filter((v) => v != null);
  if (!vals.length) return `<div class="text-muted">—</div>`;
  let lo = Math.min(...vals);
  let hi = Math.max(...vals);
  if (hi - lo < 1e-12) [lo, hi] = [lo - 1, hi + 1];
  const pos = (v) => {
    const t = (v - lo) / (hi - lo);
    return 2 + 96 * (c.dir < 0 ? 1 - t : t);
  };
  const dot = (r, cls, style) =>
    r.values[key] == null
      ? ""
      : `<span class="absolute top-1/2 grid size-4 -translate-x-1/2 -translate-y-1/2 place-items-center" style="left:${pos(r.values[key])}%"${tipAttr(`${fullName(r)}\n${c.label}: ${fmt(key, r.values[key])}${c.unit && c.unit !== "0–1" ? ` ${c.unit}` : ""}`)}><span class="${cls}" style="${style}"></span></span>`;
  const left = c.dir < 0 ? hi : lo;
  const right = c.dir < 0 ? lo : hi;
  const unit = c.unit && c.unit !== "%" ? ` ${c.unit}` : c.unit;
  const track = `<div class="relative h-5"${axis ? "" : tipAttr(`${c.label}\nFrom ${fmt(key, left)}${unit} on the left to ${fmt(key, right)}${unit} on the right${c.dir ? ", the better end" : ""}.`)}>
      <div class="absolute inset-x-0 top-1/2 h-px bg-line-2"></div>
      ${peers.map((r) => dot(r, "size-2 rounded-full bg-peer", "")).join("")}
      ${marks.map((m) => dot(m.run, "size-3 rounded-full", `background:${m.color};box-shadow:0 0 0 2px var(--surface)`)).join("")}
    </div>`;
  if (!axis) return track;
  return `<div>
    ${track}
    <div class="num flex justify-between text-[11px] text-muted"><span>${fmt(key, left)}</span><span>${c.dir ? "better →" : ""}</span><span>${fmt(key, right)}</span></div>
  </div>`;
}

const tex = (src, display = false) => `<span class="tex${display ? " block overflow-x-auto py-1" : ""}" data-tex="${esc(src)}"${display ? ' data-display="1"' : ""}></span>`;
function typeset() {
  if (!window.katex) return addEventListener("load", typeset, { once: true });
  for (const el of $$(".tex[data-tex]")) {
    window.katex.render(el.dataset.tex, el, { displayMode: !!el.dataset.display, throwOnError: false });
    el.removeAttribute("data-tex");
  }
}

const card = (inner, cls = "") => `<section class="rounded-2xl border border-line bg-surface p-5 sm:p-6 ${cls}">${inner}</section>`;
const h2 = (text, sub = "") =>
  `<h2 class="font-display text-lg font-semibold">${text}</h2>${sub ? `<p class="mt-1 text-[14px] text-ink-2">${sub}</p>` : ""}`;

function peersOf(runs) {
  const groups = new Set(runs.map((r) => r.group));
  const g = groups.size === 1 ? [...groups][0] : null;
  // The board's switches apply here too; the runs being shown always count.
  const pool = D.runs.filter((r) => !r.baseline && r.protocol === runs[0].protocol && (runs.includes(r) || (passesSwitches(r) && !partial(r))));
  const same = g && D.training_groups.slice(0, 2).includes(g) && pool.filter((r) => r.group === g).length >= 8;
  return {
    runs: pool.filter((r) => !same || r.group === g),
    label: same ? `${g} models` : "ranked models",
  };
}

function rankAmong(r, key, runs) {
  const c = COL[key];
  const v = r.values[key];
  if (v == null || !c.dir) return null;
  const others = runs.filter((o) => o.id !== r.id && o.values[key] != null);
  return { pos: 1 + others.filter((o) => c.dir * (o.values[key] - v) > 0).length, of: others.length + 1 };
}

const hasInterval = (key) => key === "score" || COL[key].kind === "rate";
// 95% half-width of a rate in percent (binomial); with nothing counted, the one-sided Wilson upper bound.
// The score's comes from the build.
function halfWidth(r, key) {
  if (key === "score") return 1.96 * r.se;
  if (COL[key].kind !== "rate" || r.values[key] == null) return null;
  const n = r.values.n;
  const p = r.values[key] / 100;
  return p > 0 ? 196 * Math.sqrt((p * (1 - p)) / n) : (100 * 1.96 ** 2) / (n + 1.96 ** 2);
}
const pm = (r, key, digits) => `${key !== "score" && !(r.values[key] > 0) ? "≤" : "±"} ${nf(halfWidth(r, key), digits)}`;
const ciTip = (r, key) =>
  key === "score"
    ? `Score ${nf(r.values.score, 2)} ± ${nf(halfWidth(r, key), 2)} (95%, quality held fixed)`
    : r.values[key] > 0
      ? `${nf(r.values[key], 2)}% ± ${nf(halfWidth(r, key), 2)} (95%, binomial)`
      : `None counted; the 95% upper bound is ${nf(halfWidth(r, key), 2)}% (Wilson).`;
const withUnit = (r, key) => `${fmt(key, r.values[key])}${COL[key].unit === "%" ? "%" : COL[key].unit && COL[key].unit !== "0–10" ? ` ${COL[key].unit}` : ""}`;

// ---------- leaderboard ----------

const S = {
  group: store.get("group", "MP-20"),
  kind: store.get("kind", "All"),
  view: store.get("view", "overview"),
  baselines: store.get("baselines", true),
  exp: store.get("exp", false),
  rl: store.get("rl", true),
  samples: store.get("samples", false),
  codeAndCheckpoint: store.get("codeAndCheckpoint", false),
  proto: store.get("proto", "v2"),
  relax: store.get("relax", true),
  rank: store.get("rank", "sun_msun"),
  filters: false,
  q: "",
  picked: [],
  sort: null,
};
let boardModelLink = null;
const compactBoard = matchMedia("(width < 40rem)");
const bestFirst = (key) => (key === "model" || COL[key].dir < 0 ? 1 : -1);
// The headline metric of the model and compare pages: SUN + mSUN, or the score under Experimental.
const overallRankKey = () => (S.exp ? "score" : "sun_msun");
// The board's rankings, chosen with Rank by: column, button label, what it rewards.
const RANKINGS = [
  ["sun_msun", "SUN + mSUN", "The share of structures that are stable or metastable, unique and novel. The benchmark's ranking."],
  ["sun", "SUN only", "The strict version: only structures on or below the hull count, metastable ones do not."],
  ["score", "Overall score", "Discovery adjusted by the quality of the whole set: energy, distribution, diversity and supply risk."],
];
const hasRanking = (k) => onBoard().some((r) => !r.baseline && r.values[k] != null);
// Protocol v1 recorded no sampling times, so a ranking it cannot fill falls back to the default.
const boardKey = () => (RANKINGS.some(([k]) => k === S.rank) && hasRanking(S.rank) ? S.rank : "sun_msun");
S.sort = { key: S.rank, dir: -1 };

// The board shows one protocol at a time; pages of a run follow that run's protocol.
const onBoard = () => D.runs.filter((r) => r.protocol === S.proto);
function setProto(protocol, remember = false) {
  if (remember) store.set("proto", protocol);
  if (protocol === S.proto) return;
  S.proto = protocol;
  S.sort = { key: boardKey(), dir: -1 };
  S.picked = S.picked.filter((id) => RUN[id].protocol === protocol);
  syncProto();
}
function syncProto() {
  for (const b of $$("#proto [data-proto]")) {
    const on = b.dataset.proto === S.proto;
    b.setAttribute("aria-pressed", on);
    b.className = `rounded px-1.5 py-0.5 ${on ? "bg-brand-soft text-brand-ink" : "text-muted hover:text-ink"}`;
  }
  syncRelax();
}
// Protocol v2 runs are measured twice, on the relaxed structures (the default) and on the submitted ones;
// the Relaxed | Raw switch picks which one every page shows.
function setRelax(on, remember = false) {
  if (remember) store.set("relax", on);
  S.relax = on;
  for (const r of D.runs) if (r.modes) Object.assign(r, r.modes[on ? "relaxed" : "raw"]);
  syncRelax();
}
function syncRelax() {
  const box = $("#relax");
  box.classList.toggle("hidden", S.proto !== "v2");
  box.classList.toggle("inline-flex", S.proto === "v2");
  for (const b of $$("#relax [data-relax]")) {
    const on = (b.dataset.relax === "relaxed") === S.relax;
    b.setAttribute("aria-pressed", on);
    b.className = `rounded px-1.5 py-0.5 ${on ? "bg-brand-soft text-brand-ink" : "text-muted hover:text-ink"}`;
  }
}
// Each energy model's own value behind a relaxed mean.
const perModel = (r, k) => (r.models?.[k] ? Object.entries(r.models[k]).map(([m, x]) => `${GEOMETRY_LABEL[m]} ${fmt(k, x)}`).join(" · ") : null);
const countLine = (r, k) => `${int(r.counts[k])} of ${int(r.values.n)} structures${r.models?.[k] ? ", averaged over the energy models" : ""}`;

const hasCodeAndCheckpoint = (r) => isHttpLink(r.code) && isHttpLink(r.checkpoint);
function boardExclusion(r) {
  if (!S.samples && r.tier === "samples" && r.protocol !== "v2") return "Samples only is off";
  if (!S.rl && r.post_training === "rl") return "RL-tuned is off";
  if (S.codeAndCheckpoint && !hasCodeAndCheckpoint(r)) return "Code + checkpoint is on";
  return "";
}
const passesSwitches = (r) => !boardExclusion(r);
const boardBaselines = () => (S.codeAndCheckpoint ? [] : onBoard().filter((r) => r.baseline));
const inFilters = (r, skip) => (skip === "group" || S.group === "All" || r.group === S.group) && (skip === "kind" || S.kind === "All" || kindOf(r) === S.kind);
const keep = (r, skip) => inFilters(r, skip) && passesSwitches(r);

function boardValue(run, key) {
  if (key === "grade_distribution") {
    const hasDistances = ["js", "mmd", "fid"].every((metric) => Number.isFinite(run.values[metric]));
    // Older v2 snapshots recorded a partial FID in the notes only.
    const fullFid = run.fid_complete ?? !run.notes?.includes("FID averages ");
    if (!hasDistances || !fullFid) return null;
  }
  return run.values[key];
}

// Rates and the score keep their uncertainty markers. Equal values on other metrics share a rank.
function rankRuns(runs, key) {
  const dir = bestFirst(key);
  const ranked = runs.filter((r) => Number.isFinite(boardValue(r, key))).sort((a, b) => dir * (a.values[key] - b.values[key]));
  const rank = new Map();
  const tie = new Map();
  const interval = hasInterval(key);
  ranked.forEach((r, i) => {
    const above = ranked[i - 1];
    const same = above && above.values[key] === r.values[key];
    rank.set(r.id, !interval && same ? rank.get(above.id) : i + 1);
    if (interval && above && Math.abs(above.values[key] - r.values[key]) < Math.hypot(halfWidth(above, key), halfWidth(r, key))) tie.set(r.id, above);
  });
  return { ranked, rank, tie };
}

// Sort missing values last in either direction.
function compareMetric(a, b, key, dir) {
  const x = boardValue(a, key);
  const y = boardValue(b, key);
  const missingX = !Number.isFinite(x);
  const missingY = !Number.isFinite(y);
  return missingX || missingY ? missingX - missingY : dir * (x - y);
}

// Search changes which rows are shown. Ranks use the filtered cohort before search.
function boardRows(rankKey) {
  const models = onBoard().filter((r) => !r.baseline && keep(r));
  const { ranked, rank, tie } = rankRuns(models.filter((r) => !partial(r)), rankKey);
  const q = S.q.trim().toLowerCase();
  const match = (r) => !q || `${r.model} ${trainingText(r)}`.toLowerCase().includes(q);
  const { key, dir } = S.sort;
  const rankDir = bestFirst(rankKey);
  const cmp = (a, b) => key === "model"
    ? dir * a.model.localeCompare(b.model)
    : compareMetric(a, b, key, dir) || compareMetric(a, b, rankKey, rankDir);
  const rows = [...models, ...(S.baselines ? boardBaselines() : [])].filter(match).sort(cmp);
  const shown = new Set(rows.map((r) => r.id));
  return {
    ranked,
    rows,
    rank,
    tie: key === rankKey && dir === rankDir ? new Map([...tie].filter(([, above]) => shown.has(above.id))) : new Map(),
  };
}

const tieTip = (above, ctx) => `≈ Too close to call with #${ctx.rank.get(above.id)} ${fullName(above)}: the gap is within the margin of error.`;
// Up to five runs are picked for comparison; each keeps one color and letter, in pick order.
const PICK_MAX = 5;
const pickColor = (i) => `var(--c${i + 1})`;
const PICK_INK = ["#fff", "#fff", "#17181c", "#fff", "#17181c"];
const pickBadge = (i, size = "size-5 text-[11px]") =>
  `<span class="inline-grid ${size} shrink-0 place-items-center rounded-full align-middle font-bold" style="background:${pickColor(i)};color:${PICK_INK[i]}">${"ABCDE"[i]}</span>`;

const sortedCls = (key) => (S.sort.key === key ? " sorted" : "");

function headerCell(key, ctx, rowspan = 1) {
  const c = COL[key];
  const f = S.view === "points" && familyOf(c);
  const active = S.sort.key === key;
  const aria = active ? ` aria-sort="${S.sort.dir < 0 ? "descending" : "ascending"}"` : "";
  // Rates are percentages (said in the caption) and scores have no unit; only physical units show.
  const unit = ["eV/atom", "Å", "GB"].includes(c.unit) ? c.unit : "";
  // The caret shows the sort, or on hover the order a first click gives (best first). It hangs in the cell's padding.
  const caret = active ? (S.sort.dir < 0 ? "▾" : "▴") : c.dir < 0 ? "▴" : "▾";
  const direction = arrow(c.dir);
  // A name takes one line, or two when its column is narrow: it can break only at its most balanced space.
  // Short names stay whole, and so do names with a unit, which is their second line.
  const words = c.label.split(" ");
  const halves = words.slice(1).map((_, i) => [words.slice(0, i + 1).join(" "), words.slice(i + 1).join(" ")]);
  const longest = (lines) => Math.max(...lines.map((line) => line.length));
  const lines = unit || c.label.length < 10 || !halves.length ? [c.label] : halves.reduce((a, b) => (longest(b) <= longest(a) ? b : a));
  const name = lines
    .map((line, i) => `<span class="relative inline-block whitespace-nowrap">${i ? "" : `<span aria-hidden="true" class="absolute inset-y-0 right-full mr-px flex items-center text-[11px] ${active ? "" : "invisible text-muted group-hover:visible"}">${caret}</span>${c.experimental ? `${FLASK} ` : ""}`}${esc(line)}${i === lines.length - 1 && direction ? `<span aria-hidden="true" class="text-muted">&nbsp;${direction}</span><span class="sr-only"> ${directionLabel(c.dir)}</span>` : ""}</span>`)
    .join(" ");
  return `<th scope="col"${rowspan > 1 ? ` rowspan="${rowspan}"` : ""} class="border-b border-line-2 px-2 py-1.5 text-right align-bottom sm:py-2.5${sortedCls(key)}${ctx.groupStart.has(key) ? " border-l border-l-line" : ""}"${aria}${f ? ` style="box-shadow:inset 0 3px 0 ${famColor(f)}"` : ""}>
    <button type="button" data-sort="${key}" data-tipcol="${key}" class="group inline-flex flex-col items-end text-right text-[13px] font-semibold leading-tight ${active ? "text-brand-ink" : "text-ink-2 hover:text-ink"}">
      <span>${name}</span>
      ${unit ? `<span class="text-[11px] font-normal text-muted">${unit}</span>` : ""}
    </button></th>`;
}

// The ranking metric is bold. Show an interval only for rates and the score.
const rankValue = (r, key, above) =>
  `<span class="inline-flex items-baseline justify-end gap-1">${above ? `<span class="text-muted">≈</span>` : ""}<strong class="num font-display text-[15px] font-semibold">${fmt(key, r.values[key])}</strong>${Number.isFinite(halfWidth(r, key)) ? `<span class="num w-11 text-left text-[12px] text-muted max-sm:hidden">${pm(r, key, 1)}</span>` : ""}</span>`;

function dataCell(r, key, ctx) {
  const c = COL[key];
  const v = boardValue(r, key);
  const cls = `${sortedCls(key)}${ctx.groupStart.has(key) ? " border-l border-line" : ""}`;
  const ranking = key === ctx.rankKey && Number.isFinite(v);
  const above = ranking && ctx.tie.get(r.id);
  const tip = [
    c.kind === "rate" && v != null ? `${c.label}: ${countLine(r, key)}` : c.kind === "grade" && c.key !== "quality" && v != null ? gradeTip(r, c.key.slice(6)) : "",
    perModel(r, key),
    ranking && Number.isFinite(halfWidth(r, key)) ? ciTip(r, key) : "",
    above ? tieTip(above, ctx) : "",
    ...(CONTEXT[key] ?? []).map((x) => `${COL[x].label}: ${withUnit(r, x)}`),
  ]
    .filter(Boolean)
    .join("\n");
  if (ranking) return `<td class="whitespace-nowrap px-2 py-2 text-right${cls}"${tipAttr(tip)}>${rankValue(r, key, above)}</td>`;
  // A penalty shows the SUN + mSUN left after it and a tab score its total drop, small and grey like the ranking value's interval.
  // The drop from 2,500 is faded under 1%, and its hover gives the repeated discoveries.
  const left = r.values[`${key}_left`], drop = r.values[`${key}_drop`], repeats = r.values[`${key}_repeats`];
  const grey = v == null ? "" : left != null ? nf(left) : drop != null ? `${minus(nf(drop, 0))}%` : "";
  const note = grey ? `<span class="ml-1 inline-block w-11 text-left text-[12px] text-muted max-sm:hidden">${grey}</span>` : "";
  const dim = r.values[`${key}_dim`] ? " opacity-45" : "";
  const hover = repeats != null && v != null ? [tip, `Repeated discoveries: ${int(repeats)}`].filter(Boolean).join("\n") : tip;
  return `<td class="num whitespace-nowrap px-2 py-2 text-right${cls}${dim}"${tipAttr(hover)}>${fmt(key, v)}${(left ?? repeats) != null && v != null ? "%" : ""}${note}</td>`;
}

function gradeTip(r, f) {
  const fam = D.score.families.find((x) => x.id === f);
  if (!fam) return "";
  return [
    `${fam.label} grade ${nf(r.values[`grade_${f}`], 2)}`,
    ...fam.metrics.map((m) => `${COL[m.key].label} ${fmt(m.key, r.values[m.key])} → ${nf(r.metric_grades[m.key], 2)} (weight ${nf(m.weight, 2)})`),
  ].join("\n");
}

function scoreCell(r, ctx) {
  if (!Number.isFinite(r.values.score)) return dataCell(r, "score", ctx);
  const v = r.values;
  const above = ctx.rankKey === "score" && ctx.tie.get(r.id);
  const t = [ciTip(r, "score"), `Yield ${nf(v.yield, 2)} × (½ + ½ × Q ${nf(v.quality, 3)})`, above ? tieTip(above, ctx) : "", EXP_NOTE].filter(Boolean).join("\n");
  const bar = S.view === "points" ? `<div class="ml-auto mt-1 w-40">${pointsBar(r, ctx.yieldMax, "h-2")}</div>` : "";
  return `<td class="whitespace-nowrap px-2 py-2 text-right${sortedCls("score")}"${tipAttr(t)}>${rankValue(r, "score", above)}${bar}</td>`;
}

// From xl up the name box is 16rem in every view: a 25-character name (the submission limit) and the
// RL chip fit on one line. Below xl it shrinks with the table, so the table fits without scrolling.
function modelCell(r, rank, ctx) {
  const line2 = conditions(r, ctx.training && !r.baseline);
  return `<td class="sticky left-0 z-10 border-r border-line px-3 py-2 max-sm:pl-1.5 max-sm:pr-2">
    <div class="flex items-center gap-2.5 max-sm:gap-2">
      <button type="button" data-pick aria-pressed="false" aria-label="Compare ${esc(fullName(r))}" class="num h-5 w-5 shrink-0 text-right text-[13px] text-muted max-sm:w-4">${rank ?? (r.baseline ? "" : "—")}</button>
      <div class="min-w-0 max-sm:w-[6.75rem] sm:max-w-[15rem] xl:w-48 xl:max-w-none xl:shrink-0 2xl:w-64">
        <div class="flex flex-wrap items-center gap-x-1.5 max-sm:gap-x-1 max-sm:text-[13px] max-sm:leading-snug"><a href="#/m/${r.id}" class="wrap-anywhere max-sm:text-[14px] ${r.baseline ? "font-medium text-ink-2" : "font-semibold text-ink"} no-underline hover:text-brand-ink hover:underline">${esc(r.model)}</a>${markIcon(r)}${rlChip(r)}</div>
        ${line2 ? `<div class="text-[12px] leading-snug text-muted max-sm:line-clamp-2">${line2}</div>` : ""}
      </div>
    </div></td>`;
}

function renderBoard() {
  const table = $("#table");
  const scroll = table?.dataset.view === S.view && { top: table.scrollTop, left: table.scrollLeft };
  const ranked = onBoard().filter((r) => !r.baseline);
  const pill = (attr, value, label, tip = "") =>
    `<button type="button" ${attr}="${value}" class="rounded-full border px-3 py-1 text-[14px] font-semibold"${tipAttr(tip)}>${label} <span class="num font-normal text-muted" data-count></span></button>`;
  const toggle = (id, icon, label, tip) =>
    `<label id="${id}-label" class="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-dashed border-line-2 px-3 py-1 text-[14px] font-semibold text-muted hover:border-brand has-[:checked]:border-solid has-[:checked]:border-brand has-[:checked]:bg-brand-soft has-[:checked]:text-brand-ink has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-brand"${tipAttr(tip)}><input type="checkbox" id="${id}" class="sr-only"><svg viewBox="0 0 24 24" class="size-4 shrink-0" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icon}</svg>${label} <span class="num font-normal text-muted" data-count></span></label>`;
  app.innerHTML = `
  <div class="grid gap-x-10 gap-y-6 pt-6 sm:pt-12 lg:grid-cols-[minmax(0,1fr)_25rem] xl:grid-cols-[minmax(0,1fr)_36rem] 2xl:grid-cols-[minmax(0,1fr)_40rem]">
  <div class="min-w-0">
  <section class="pb-5">
    <h1 class="font-display text-4xl font-bold tracking-tight sm:text-5xl">LeMat-<span class="gradient-text">GenBench</span></h1>
    <p class="mt-3 max-w-3xl text-[15px] text-ink-2 sm:text-[16px]">LeMat-GenBench is a unified benchmark for generative models of crystalline materials. Its standardized metrics help researchers compare models and track progress in materials generation.</p>
    ${S.proto === "v1" ? `<p class="mt-3 max-w-3xl text-[14px] text-ink-2"><strong class="font-semibold text-ink">v1</strong>: ${int(D.protocols.v1)} structures per run, raw or pre-relaxed: the runs of the current leaderboard. Not comparable with v2.</p>` : ""}
  </section>

  <section class="mb-5" aria-labelledby="rank-title">
    <h2 id="rank-title" class="font-display text-[15px] font-semibold">Rank by</h2>
    <div role="group" aria-labelledby="rank-title" class="mt-2 inline-flex flex-wrap gap-1 rounded-xl border border-line-2 bg-surface p-1" id="ranks">
      ${RANKINGS.filter(([k]) => hasRanking(k)).map(([k, label]) => `<button type="button" data-rank="${k}">${COL[k].experimental ? `${FLASK} ` : ""}${label}</button>`).join("")}
    </div>
    <p id="rank-desc" class="mt-2 max-w-3xl text-[13px] text-ink-2"></p>
  </section>

  <button type="button" id="filters-btn" aria-controls="filters" class="flex w-full items-center gap-2 rounded-lg border border-line-2 bg-surface px-3 py-2 text-left text-[14px] sm:hidden">${CHEVRON}<span class="font-semibold">Filters</span><span id="filters-sum" class="min-w-0 truncate text-muted"></span></button>
  <div id="filters" class="grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-2 max-sm:mt-3">
    <span class="text-[13px] font-semibold text-muted">Trained on</span>
    <div role="group" aria-label="Training set" class="flex flex-wrap gap-1.5" id="pills">
      ${[...D.training_groups, "All"].map((g) => pill("data-group", g, g)).join("")}
    </div>
    <span class="text-[13px] font-semibold text-muted">Family</span>
    <div role="group" aria-label="Model family" class="flex flex-wrap gap-1.5" id="kinds">
      ${["All", ...KINDS.filter((k) => ranked.some((r) => kindOf(r) === k))].map((k) => pill("data-kind", k, k === "All" ? "All" : KIND_LABEL[k], KIND_TIP[k] ? `${KIND_LABEL[k]}\n${KIND_TIP[k]}` : "")).join("")}
    </div>
    <span class="cursor-help text-[13px] font-semibold text-muted"${tipAttr("Show\nInclude or hide these runs. Ranks count only the rows shown.")}>Show</span>
    <div role="group" aria-label="Show" class="flex flex-wrap gap-1.5">
      ${toggle("show-rl", '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1" fill="currentColor"/>', "RL-tuned", "RL-tuned\nModels tuned with a reward after pretraining. Hide them for a ranking of the others.")}
      ${toggle("show-samples", '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M10 12a2 2 0 1 1 2.5 1.9c-.3.1-.5.4-.5.8v.3"/><path d="M12 18h.01"/>', "Samples only", "")}
      ${toggle("show-baselines", '<path d="M6 20v-8M12 20V6M18 20v-5"/><path d="M3 10h18" stroke-dasharray="2 3"/>', "Baselines", "Baselines\nDataset samples and non-ML generators, sorted with the models for reference and not ranked.")}
      ${toggle("show-code-checkpoint", LINK_ICON.Checkpoint, "Code + checkpoint", "Code + checkpoint\nShow only models with links to both their public code and model weights.")}
    </div>
  </div>
  </div>
  <section id="profile" class="scroll-mt-20 self-start rounded-2xl border border-line bg-surface p-4 sm:p-5"></section>
  </div>

  <div class="mt-6 hidden border-b border-line sm:block">
    <div role="tablist" aria-label="View" class="-mb-px flex gap-1 overflow-x-auto" id="tabs">
      ${D.views.map((v) => {
        const paths = VIEW_ICON[v.id];
        const mark = v.experimental ? FLASK : paths ? icon(paths, "hidden size-3.5 shrink-0 group-aria-selected:text-brand-ink lg:block") : "";
        return `<button type="button" role="tab" id="tab-${v.id}" aria-controls="board-panel" data-view="${v.id}">${mark}${v.label}</button>`;
      }).join("")}
    </div>
  </div>
  <div id="board-panel" role="tabpanel">
  <div class="mt-3 flex items-center gap-2 sm:mt-4 sm:flex-wrap sm:gap-x-4 sm:gap-y-3">
    <label for="board-view" class="shrink-0 text-[13px] font-semibold text-ink-2 sm:hidden">View</label>
    <select id="board-view" class="min-h-10 max-w-[43%] rounded-lg border border-muted/80 bg-surface px-2 text-[14px] font-semibold sm:hidden">
      ${D.views.filter((v) => S.exp || !v.experimental).map((v) => `<option value="${v.id}">${esc(v.label)}</option>`).join("")}
    </select>
    <label class="relative block min-w-0 flex-1 sm:w-64 sm:flex-none">
      <span class="sr-only">Search models</span>
      <svg viewBox="0 0 24 24" class="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/></svg>
      <input id="search" type="search" value="${esc(S.q)}" placeholder="Search models" autocomplete="off" class="w-full rounded-lg border border-muted/80 bg-surface py-1.5 pr-2 pl-8 text-[14px] outline-none placeholder:text-muted focus:border-brand max-sm:min-h-10 sm:pr-3">
    </label>
    <button type="button" id="csv" class="text-[14px] font-semibold text-brand-ink hover:underline max-sm:hidden sm:ml-auto">Download this view (CSV)</button>
  </div>
  <p id="view-desc" class="mt-3 text-[14px] text-ink-2" hidden></p>
  <div id="compute-chart" class="mt-3 max-w-3xl rounded-xl border border-line bg-surface p-3" hidden></div>

  <div class="mt-3 flex flex-wrap items-baseline gap-x-4 gap-y-1 sm:mt-4"><p id="caption" class="text-[13px] text-ink-2"></p><p id="marks-key" class="text-[12px] text-muted empty:hidden"></p><p class="text-[12px] text-muted"><span class="sm:hidden">Tap rows to compare.</span><span class="hidden sm:inline">Click rows to compare up to ${PICK_MAX} models.</span></p><p id="table-scroll-hint" class="text-[12px] text-muted sm:hidden" hidden>Swipe for more metrics.</p></div>
  <div class="mt-2" id="score-legend">${familyLegend()}</div>
  <div class="mt-2 w-fit max-w-full overflow-x-auto rounded-xl border border-line bg-surface max-sm:max-h-[80dvh] xl:w-full" id="table" role="region" aria-label="Leaderboard results"></div>

  <div class="mt-6 grid gap-4 md:grid-cols-2" id="legend"></div>
  </div>
  <div id="tray" class="fixed inset-x-0 bottom-0 z-40 hidden"></div>`;

  $("#search").addEventListener("input", (e) => {
    S.q = e.target.value;
    updateBoard();
  });
  for (const [id, key] of [
    ["show-baselines", "baselines"],
    ["show-rl", "rl"],
    ["show-samples", "samples"],
    ["show-code-checkpoint", "codeAndCheckpoint"],
  ])
    $(`#${id}`).addEventListener("change", (e) => {
      S[key] = e.target.checked;
      store.set(key, S[key]);
      updateBoard();
    });
  $("#csv").addEventListener("click", downloadCsv);
  $("#board-view").addEventListener("change", (e) => selectView(e.target.value));
  $("#tabs").addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    const tabs = $$("#tabs [data-view]:not(.hidden)");
    const index = tabs.indexOf(e.target);
    if (index < 0) return;
    e.preventDefault();
    const offset = e.key === "ArrowLeft" ? -1 : 1;
    const next = e.key === "Home" ? tabs[0] : e.key === "End" ? tabs.at(-1) : tabs[(index + offset + tabs.length) % tabs.length];
    selectView(next.dataset.view);
    next.focus({ preventScroll: true });
  });
  $("#filters-btn").addEventListener("click", () => {
    S.filters = !S.filters;
    updateBoard();
  });
  updateBoard();
  if (scroll) $("#table").scrollTo(scroll);
}

// SUN + mSUN against GPU-hours per 10k for the runs shown, following the Raw | Relaxed switch.
// A run is on the front when no other run has both more SUN + mSUN and fewer GPU-hours.
function computeChart(runs) {
  const rs = runs.filter((r) => r.values.gpu_hours > 0 && Number.isFinite(r.values.sun_msun));
  if (!rs.length) return "";
  const [W, H, m] = [760, 300, { l: 46, r: 16, t: 14, b: 40 }];
  const h = (r) => r.values.gpu_hours;
  const v = (r) => r.values.sun_msun;
  const lg = rs.map((r) => Math.log10(h(r)));
  const x0 = Math.floor(Math.min(...lg));
  const x1 = Math.max(x0 + 1, Math.ceil(Math.max(...lg)));
  const y1 = Math.max(10, Math.ceil(Math.max(...rs.map(v)) / 10) * 10);
  const x = (t) => m.l + ((Math.log10(t) - x0) / (x1 - x0)) * (W - m.l - m.r);
  const y = (t) => m.t + (H - m.t - m.b) * (1 - t / y1);
  const beats = (b, a) => v(b) >= v(a) && h(b) <= h(a) && (v(b) > v(a) || h(b) < h(a));
  const front = rs.filter((a) => !rs.some((b) => beats(b, a))).sort((a, b) => h(a) - h(b));
  const out = [];
  for (const t of [0, y1 / 2, y1]) out.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="var(--line)"/><text x="${m.l - 6}" y="${y(t)}" text-anchor="end" dominant-baseline="central" class="fill-muted text-[11px]">${nf(t, 0)}%</text>`);
  for (let e = x0; e <= x1; e++) out.push(`<text x="${x(10 ** e)}" y="${H - m.b + 16}" text-anchor="middle" class="fill-muted text-[11px]">${e < 0 ? (10 ** e).toPrecision(1) : int(10 ** e)}</text>`);
  out.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="var(--line-2)"/>`);
  out.push(`<text x="${m.l + (W - m.l - m.r) / 2}" y="${H - 4}" text-anchor="middle" class="fill-muted text-[12px]">GPU-hours per 10k (log scale)</text>`);
  out.push(`<text transform="translate(12 ${m.t + (H - m.t - m.b) / 2}) rotate(-90)" text-anchor="middle" class="fill-muted text-[12px]">SUN + mSUN (%)</text>`);
  out.push(`<path d="M${x(h(front[0]))},${y(v(front[0]))}${front.slice(1).map((r) => ` H${x(h(r))} V${y(v(r))}`).join("")}" fill="none" stroke="var(--brand)" stroke-width="2" stroke-opacity=".5"/>`);
  // Front labels sit right of the dot, left of it near the right edge, and below it when the previous label is close
  let last = null;
  for (const r of rs) {
    const on = front.includes(r);
    const [cx, cy] = [x(h(r)), y(v(r))];
    const tip = `${fullName(r)}\nSUN + mSUN ${nf(v(r))}%\n${nf(h(r), 3)} GPU-hours per 10k${on ? "\nOn the front" : ""}`;
    out.push(`<g${tipAttr(tip)}><circle cx="${cx}" cy="${cy}" r="10" fill="transparent"/><circle cx="${cx}" cy="${cy}" r="${on ? 5 : 4}" fill="${on ? "var(--brand)" : "var(--surface)"}" stroke="${on ? "var(--surface)" : "var(--ink-2)"}" stroke-width="${on ? 2 : 1.5}"/></g>`);
  }
  for (const r of front) {
    const [cx, cy] = [x(h(r)), y(v(r))];
    const end = cx > W * 0.75;
    const below = last && cx - last[0] < 140 && Math.abs(cy - last[1]) < 18;
    out.push(`<text x="${cx + (end ? -9 : 9)}" y="${cy + (below ? 16 : -8)}" text-anchor="${end ? "end" : "start"}" class="pointer-events-none fill-ink-2 text-[12px] font-semibold">${esc(S.group === "All" ? fullName(r) : r.model)}</text>`);
    last = [cx, cy + (below ? 24 : 0)];
  }
  return `<svg viewBox="0 0 ${W} ${H}" class="block h-auto w-full select-none" role="img" aria-label="SUN + mSUN against GPU-hours per 10k">${out.join("")}</svg>`;
}

function selectView(id) {
  S.view = id;
  store.set("view", id);
  updateBoard();
}

// The ranking metric leads every view, so the rank is always explained.
const viewKeys = (view, rankKey) => [rankKey, ...view.columns.filter((k) => k !== rankKey && shownCol(k))];

const pillClass = (on) => `rounded-full border px-3 py-1 text-[14px] font-semibold ${on ? "border-brand bg-brand-soft text-brand-ink" : "border-line-2 bg-surface text-ink-2 hover:border-brand"}`;

function updateBoard() {
  if (!D.views.some((v) => v.id === S.view && (S.exp || !v.experimental))) S.view = "overview";
  if (![...D.training_groups, "All"].includes(S.group)) S.group = "MP-20";
  if (S.kind !== "All" && !KINDS.includes(S.kind)) S.kind = "All";
  const view = D.views.find((v) => v.id === S.view);
  const table = $("#table");
  const sameView = table.dataset.view === view.id;
  const tableScroll = sameView ? { top: table.scrollTop, left: table.scrollLeft } : { top: 0, left: 0 };
  table.dataset.view = view.id;
  const rk = boardKey();
  const keys = viewKeys(view, rk);
  const hasRates = keys.some((key) => COL[key].kind === "rate");
  if (S.sort.key !== "model" && !keys.includes(S.sort.key)) S.sort = { key: rk, dir: bestFirst(rk) };
  history.replaceState(null, "", `#/?set=${encodeURIComponent(S.group)}&view=${S.view}${S.proto === "v2" ? (S.relax ? "" : "&scores=raw") : `&protocol=${S.proto}`}${rk === "sun_msun" ? "" : `&rank=${rk}`}`);

  const models = onBoard().filter((r) => !r.baseline);
  for (const b of $$("#pills [data-group]")) {
    const g = b.dataset.group;
    b.setAttribute("aria-pressed", g === S.group);
    b.className = pillClass(g === S.group);
    $("[data-count]", b).textContent = models.filter((r) => keep(r, "group") && (g === "All" || r.group === g)).length;
  }
  for (const b of $$("#kinds [data-kind]")) {
    const k = b.dataset.kind;
    b.setAttribute("aria-pressed", k === S.kind);
    b.className = pillClass(k === S.kind);
    const n = models.filter((r) => keep(r, "kind") && (k === "All" || kindOf(r) === k)).length;
    $("[data-count]", b).textContent = n;
    b.hidden = !n && k !== S.kind;
  }
  for (const b of $$("#tabs [data-view]")) {
    const v = D.views.find((x) => x.id === b.dataset.view);
    const on = v.id === S.view;
    b.setAttribute("aria-selected", on);
    b.tabIndex = on ? 0 : -1;
    b.className = `group ${S.exp || !v.experimental ? "inline-flex" : "hidden"} items-center gap-1.5 whitespace-nowrap border-b-2 px-3 py-2 text-[14px] font-semibold ${on ? "border-brand text-ink" : "border-transparent text-muted hover:text-ink"}`;
  }
  $("#board-view").value = view.id;
  $("#board-panel").setAttribute("aria-labelledby", `tab-${view.id}`);
  const tabs = $("#tabs");
  if (tabs.scrollWidth > tabs.clientWidth) {
    const active = $("[aria-selected=true]", tabs).getBoundingClientRect();
    const bounds = tabs.getBoundingClientRect();
    tabs.scrollLeft += Math.min(0, active.left - bounds.left) + Math.max(0, active.right - bounds.right);
  }
  for (const b of $$("#ranks [data-rank]")) {
    const on = b.dataset.rank === rk;
    b.setAttribute("aria-pressed", on);
    b.className = `rounded-lg px-3 py-1.5 text-[14px] font-semibold ${on ? "bg-brand-soft text-brand-ink" : "text-ink-2 hover:bg-track"}`;
  }
  $("#rank-desc").innerHTML = `${esc(RANKINGS.find(([k]) => k === rk)[2])}${COL[rk].experimental ? ` <span class="text-warn-ink">Hand-made, not an agreed benchmark number.</span> <a href="#/about">How it works</a>` : ""}`;
  const eligible = models.filter((r) => inFilters(r) && (!S.codeAndCheckpoint || hasCodeAndCheckpoint(r)));
  const samplesOnly = eligible.filter((r) => r.tier === "samples");
  $("#show-samples-label").dataset.tip = `Samples only\nNo paper and no public checkpoint, so they cannot be checked. Hidden by default.\n${samplesOnly.map(fullName).join("\n")}`;
  for (const [id, n] of [
    ["show-rl", eligible.filter((r) => r.post_training === "rl").length],
    ["show-samples", samplesOnly.length],
    ["show-baselines", boardBaselines().length],
  ]) {
    $(`#${id}-label [data-count]`).textContent = n;
    $(`#${id}-label`).hidden = !n;
  }
  $("#show-rl").checked = S.rl;
  $("#show-samples").checked = S.samples;
  $("#show-code-checkpoint").checked = S.codeAndCheckpoint;
  $("#show-code-checkpoint-label [data-count]").textContent = models.filter((r) => keep(r) && hasCodeAndCheckpoint(r)).length;
  $("#score-legend").hidden = !S.exp;
  $("#show-baselines").checked = S.baselines;
  $("#score-legend").hidden = S.view !== "points";
  $("#view-desc").textContent = view.description;
  $("#view-desc").hidden = !view.description;
  $("#filters").classList.toggle("max-sm:hidden", !S.filters);
  $("#filters-btn").setAttribute("aria-expanded", S.filters);
  $("svg", $("#filters-btn")).classList.toggle("rotate-90", S.filters);
  const kindText = S.kind === "All" ? "all families" : KIND_LABEL[S.kind];
  $("#filters-sum").textContent = [
    S.group === "All" ? "all training sets" : S.group,
    kindText,
    S.codeAndCheckpoint ? "code + checkpoint" : "",
    S.rl ? "" : "no RL",
    S.samples && !S.codeAndCheckpoint ? "samples only shown" : "",
    S.baselines ? "" : "no baselines",
  ]
    .filter(Boolean)
    .join(" · ");

  const { ranked, rows, rank, tie } = boardRows(rk);
  const groups = compactBoard.matches ? [] : view.groups;
  const groupOf = new Map(groups.flatMap((g) => g.columns.filter((k) => keys.includes(k)).map((k) => [k, g])));
  const ctx = {
    tie,
    rank,
    rankKey: rk,
    training: S.group === "All" || S.group === "Other",
    groupStart: new Set(groups.map((g) => g.columns.find((k) => keys.includes(k)))),
    yieldMax: Math.max(1e-9, ...ranked.map((r) => r.values.yield)),
  };
  const cells = (r) => keys.map((k) => (k === "score" ? scoreCell(r, ctx) : dataCell(r, k, ctx))).join("");
  const body = (r) => `<tr data-row="${r.id}" class="cursor-pointer${r.baseline ? " baseline" : ""}${partial(r) ? " opacity-45" : ""}">${modelCell(r, rank.get(r.id), ctx)}${cells(r)}</tr>`;
  const span = keys.length + 1;
  const rs = groupOf.size ? 2 : 1;
  const modelSorted = S.sort.key === "model";
  const firstRow = keys
    .map((k) => {
      const g = groupOf.get(k);
      if (!g) return headerCell(k, ctx, rs);
      if (!ctx.groupStart.has(k)) return "";
      return `<th scope="colgroup" colspan="${g.columns.filter((x) => keys.includes(x)).length}" class="border-b border-l border-line px-2 pt-1.5 pb-1 text-center text-[11px] font-semibold uppercase tracking-wider text-muted sm:pt-2.5"><span class="cursor-help"${tipAttr(`${g.label}\n${g.tip}`)}>${esc(g.label)}</span></th>`;
    })
    .join("");
  table.innerHTML = `<table class="board border-separate border-spacing-0 text-[14px] max-sm:[&_tbody_td]:border-b max-sm:[&_tbody_td]:border-b-line xl:w-full">
    <thead><tr>
      <th scope="col"${rs > 1 ? ` rowspan="${rs}"` : ""} class="sticky left-0 z-20 border-r border-b border-line border-b-line-2 px-3 py-1.5 text-left align-bottom max-sm:pl-1.5 max-sm:pr-2 sm:py-2.5 2xl:w-80"${modelSorted ? ` aria-sort="${S.sort.dir < 0 ? "descending" : "ascending"}"` : ""}>
        <div class="flex items-center gap-2.5 text-[13px] font-semibold max-sm:gap-2"><span class="w-5 text-right text-muted max-sm:w-4">#</span><button type="button" data-sort="model" class="${modelSorted ? "text-brand-ink" : "text-ink-2 hover:text-ink"}">Model${modelSorted ? (S.sort.dir < 0 ? " ▾" : " ▴") : ""}</button></div></th>
      ${firstRow}
    </tr>${rs > 1 ? `<tr>${keys.filter((k) => groupOf.has(k)).map((k) => headerCell(k, ctx)).join("")}</tr>` : ""}</thead>
    <tbody>${rows.map(body).join("") || `<tr><td colspan="${span}" class="px-4 py-6 text-center text-muted">No model matches.</td></tr>`}</tbody></table>`;
  fitTable();
  table.scrollTo(tableScroll);
  const chartHtml = S.view === "compute" ? computeChart(rows.filter((r) => !r.baseline)) : "";
  $("#compute-chart").innerHTML = chartHtml;
  $("#compute-chart").hidden = !chartHtml;

  const nBase = rows.filter((r) => r.baseline).length;
  const nMissing = rows.filter((r) => !r.baseline && !partial(r) && r.values[rk] == null).length;
  $("#caption").innerHTML = [
    `<strong class="font-semibold text-ink">Ranked by ${esc(COL[rk].label)} ${arrow(COL[rk].dir)}</strong>`,
    `<strong class="font-semibold text-ink">${esc(S.group === "All" ? "All training sets" : S.group)}${S.kind === "All" ? "" : ` · ${esc(kindText)}`}</strong>`,
    `${ranked.length} ranked${S.q.trim() ? `, ${rows.length - nBase} matching` : ""}`,
    nMissing ? `${nMissing} without a recorded sampling time, not ranked` : "",
    hasRates ? "rates in %" : "",
    S.sort.key === rk && S.sort.dir === bestFirst(rk) ? "" : `sorted by ${esc(modelSorted ? "model name" : COL[S.sort.key].label)} ${S.sort.dir < 0 ? "▾" : "▴"}`,
  ]
    .filter(Boolean)
    .join(" · ");

  $("#marks-key").innerHTML = S.proto === "v2" ? Object.keys(MARKS).map((k) => `${markIcon(null, k)} ${MARKS[k][1]}`).join(" · ") : "";
  $("#legend").innerHTML = legendCards(rk, hasRates);
  markPicked();
}

// Picked rows are tinted and carry their compare color on the left edge.
function markPicked() {
  for (const tr of $$("#table tbody tr[data-row]")) {
    const i = S.picked.indexOf(tr.dataset.row);
    tr.classList.toggle("picked", i >= 0);
    tr.style.setProperty("--pick", i >= 0 ? pickColor(i) : "");
    $("[data-pick]", tr).setAttribute("aria-pressed", i >= 0);
  }
  renderTray();
  renderProfile();
}

// ---------- profile (radar) ----------

// Each axis is one column on a fixed 0 to 1 scale, outward better, so a shape never depends on the other runs.
// Rates and coverage keep their natural scale; energy and time, which have none, are ½ at their score anchor.
const AXES = [
  ["sun_msun", "SUN + mSUN", (r) => r.values.sun_msun / 100, "0 to 100%"],
  ["valid", "Valid", (r) => r.values.valid / 100, "0 to 100%"],
  ["unique", "Unique", (r) => r.values.unique / 100, "0 to 100%"],
  ["novel", "Novel", (r) => r.values.novel / 100, "0 to 100%"],
  ["ehull", "Low energy", (r) => r.metric_grades.ehull, "0 eV/atom at the edge, 0.1 halfway"],
  ["js", "Like known data", (r) => 1 - r.values.js, "distance 0 at the edge, 1 at the centre"],
  ["space_group", "Symmetries", (r) => r.values.space_group, "all 230 space groups at the edge"],
  ["gpu_hours", "Fast", (r) => r.values.grade_speed, "no time at the edge, 10 GPU-hours per 10,000 structures halfway"],
];

// Runs as [{ run, color }]. An axis no run of the protocol measures is left out; a run's own missing value is a gap.
function radar(marks) {
  const pool = D.runs.filter((r) => r.protocol === marks[0].run.protocol && !r.baseline);
  const axes = AXES.filter(([k]) => pool.some((r) => r.values[k] != null));
  const [cx, cy, R] = [190, 148, 118];
  const at = (i, t) => {
    const a = (2 * Math.PI * i) / axes.length - Math.PI / 2;
    return [cx + R * t * Math.cos(a), cy + R * t * Math.sin(a)];
  };
  const xy = (p) => p.map((v) => v.toFixed(1)).join(",");
  const ring = (t) => `<polygon points="${axes.map((_, i) => xy(at(i, t))).join(" ")}" fill="none" stroke="var(--line${t === 1 ? "-2" : ""})"/>`;
  const shapes = marks.map(({ run, color }) => {
    const pts = axes.map(([k, , f], i) => (run.values[k] == null ? null : at(i, Math.max(0, Math.min(1, f(run))))));
    const line = pts.map((p, i) => [p, pts[(i + 1) % pts.length]]).filter(([p, q]) => p && q).map(([p, q]) => `M${xy(p)}L${xy(q)}`).join("");
    return { run, color, pts, area: pts.every(Boolean) ? `<polygon points="${pts.map(xy).join(" ")}" fill="${color}" fill-opacity="${(0.15 / marks.length).toFixed(3)}"/>` : "", line };
  });
  const label = ([k, text, , scale], i) => {
    const [x, y] = at(i, 1.11);
    const anchor = Math.abs(x - cx) < 4 ? "middle" : x > cx ? "start" : "end";
    const lines = marks.map(({ run }) => `${run.model}: ${run.values[k] == null ? "not recorded" : withUnit(run, k)}`);
    return `<text x="${x.toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="${anchor}" class="cursor-help" fill="var(--ink-2)" font-size="12" font-weight="600"${tipAttr([COL[k].label, ...lines, `Scale: ${scale}.`].join("\n"))}>${text}</text>`;
  };
  return `<svg viewBox="-12 8 404 286" class="overflow-visible mx-auto block w-full max-w-md" role="img" aria-label="${esc(`Radar of ${marks.map((m) => m.run.model).join(", ")} on ${axes.map((a) => a[1]).join(", ")}`)}">
    ${[0.25, 0.5, 0.75, 1].map(ring).join("")}
    ${axes.map((_, i) => `<path d="M${cx},${cy}L${xy(at(i, 1))}" stroke="var(--line)"/>`).join("")}
    ${shapes.map((s) => s.area).join("")}
    ${shapes.map((s) => `<path d="${s.line}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linecap="round"/>`).join("")}
    ${shapes.map((s) => s.pts.map((p, i) => p && `<g${tipAttr(`${fullName(s.run)}\n${COL[axes[i][0]].label}: ${withUnit(s.run, axes[i][0])}`)}><circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="9" fill="transparent"/><circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4" fill="${s.color}" stroke="var(--surface)" stroke-width="1.5"/></g>`).filter(Boolean).join("")).join("")}
    ${axes.map(label).join("")}
  </svg>`;
}

// The picked runs, or the top five of the current ranking until a row is picked.
function renderProfile() {
  const rk = boardKey();
  const { ranked, rank } = boardRows(rk);
  const picked = S.picked.map((id) => RUN[id]);
  const runs = picked.length ? picked : ranked.slice(0, PICK_MAX);
  $("#profile").innerHTML = `<h2 class="font-display text-lg font-semibold">${picked.length ? "Your picks" : `${COL[rk].experimental ? `${FLASK} ` : ""}Top ${runs.length}: ${esc(COL[rk].label)}`}</h2>
    <p class="text-[13px] text-muted">${picked.length ? "Further out is better on every axis." : "Further out is better. Click rows in the table to draw other models."}</p>
    ${runs.length ? "" : `<p class="py-16 text-center text-[14px] text-muted">No ranked model matches the filters.</p>`}
    <div class="mt-2 items-center gap-5 sm:flex lg:block xl:flex"><div class="min-w-0 flex-1">${runs.length ? radar(runs.map((run, i) => ({ run, color: pickColor(i) }))) : ""}</div>
    <ul class="space-y-2 text-[14px] max-sm:mt-2 sm:w-48 sm:shrink-0 lg:mt-2 lg:w-auto xl:mt-0 xl:w-48">${runs
      .map((r, i) => `<li class="flex items-center gap-2"><span class="h-0.5 w-5 shrink-0 rounded-full" style="background:${pickColor(i)}"></span><span class="min-w-0 leading-tight lg:flex lg:items-baseline lg:gap-2 xl:block"><a href="#/m/${r.id}" class="block truncate font-semibold text-ink no-underline hover:underline">${esc(r.model)}</a><span class="block truncate text-[12px] text-muted">${esc(trainingText(r))}</span></span><span class="num ml-auto shrink-0 text-ink-2"${tipAttr(COL[rk].label)}>${fmt(rk, r.values[rk])}</span><span class="num w-7 shrink-0 text-right text-[12px] text-muted">${rank.has(r.id) ? `#${rank.get(r.id)}` : "—"}</span></li>`)
      .join("")}</ul></div>`;
}

// The header row sticks under the site header, unless the table has to scroll sideways:
// it then becomes the scroll container, and the header stays at its top.
function fitTable() {
  const box = $("#table");
  if (!box) return;
  box.style.overflowX = "clip";
  const fits = box.scrollWidth <= box.clientWidth + 1;
  const internalScroll = compactBoard.matches || !fits;
  box.style.overflowX = internalScroll ? "auto" : "clip";
  box.style.setProperty("--hdr", internalScroll ? "0px" : "var(--site-header-height)");
  box.tabIndex = !fits || box.scrollHeight > box.clientHeight + 1 ? 0 : -1;
  $("#table-scroll-hint").hidden = fits;
}
addEventListener("resize", fitTable);
compactBoard.addEventListener("change", () => {
  if ($("#table")) updateBoard();
});

function legendCards(rankKey, hasRates) {
  const item = (sym, text) => `<li class="flex gap-3"><span class="w-24 shrink-0 text-ink-2">${sym}</span><span>${text}</span></li>`;
  const chip = (text, cls = "border-line-2 text-muted") => `<span class="rounded border px-1 text-[10px] font-semibold uppercase ${cls}">${text}</span>`;
  const muted = (text) => `<span class="text-[12px] text-muted">${text}</span>`;
  return `
  <div class="rounded-xl border border-line bg-surface p-4 text-[13px] text-ink-2"><h3 class="font-display text-[14px] font-semibold text-ink">Marks</h3>
    <ul class="mt-2 space-y-1.5">
      ${hasInterval(rankKey) ? item("≈", "Too close to call with the row above: the gap is within the margin of error. Hover to see which row.") : ""}
      ${COL[rankKey].kind === "rate" ? item(`<span class="num">0.00 ≤ 0.2</span>`, "None found. The true rate is at most 0.2 (95% confidence).") : ""}
      ${item(chip("RL", "border-warn-ink/40 bg-warn-bg text-warn-ink"), "Fine-tuned with reinforcement learning after pretraining. Hover to see how.")}
      ${S.proto === "v2" ? Object.keys(MARKS).map((k) => item(`${MARKS[k][0]} ${MARKS[k][1]}`, MARKS[k][2])).join("") : ""}
      ${S.proto === "v1" ? item(muted("no checkpoint"), "Has a paper, but the weights are not public. Rows without this tag have public weights.") : ""}
      ${S.proto === "v1" ? item(muted("samples only"), "No paper and no public weights. Hidden unless you turn them on under Show.") : ""}
      ${S.proto === "v1" ? item(muted("pre-relaxed"), "Relaxed before submission, so its relaxation RMSD can't be compared with raw runs.") : ""}
      ${item(muted("1,000 structures"), S.proto === "v2" ? "Fewer attempts than protocol v2 asks for. Shown greyed and not ranked." : "Fewer structures than the protocol asks for. Rates use this smaller count, so the margin of error is wider.")}
      ${item(`<span class="block rounded px-1.5 text-ink-2 baseline-swatch">baseline</span>`, "Dataset samples and simple non-ML generators. Shown for reference, not ranked.")}
      ${S.exp || COL[boardKey()].experimental ? item(FLASK, "Experimental: not an agreed benchmark number yet.") : ""}
    </ul></div>
  <div class="rounded-xl border border-line bg-surface p-4 text-[13px] text-ink-2"><h3 class="font-display text-[14px] font-semibold text-ink">Reading the table</h3>
    <ul class="mt-2 list-disc space-y-1.5 pl-4">
      <li>Models are ranked by the metric chosen under Rank by. Rankings with the flask mark are hand-made. <a href="#/about">How they work</a>.</li>
      ${hasInterval(rankKey) ? "<li>± is the 95% margin of error.</li>" : ""}
      ${hasRates ? "<li>Rates are percentages of everything submitted, so a structure that fails a check counts against the model.</li>" : ""}
      <li>Ranks only count the rows you're showing. Search doesn't change them.</li>
      <li>Click rows to compare up to ${PICK_MAX} models.</li>
      <li>↑ means higher is better. ↓ means lower is better.</li>
      <li>Click a column name to sort by it. Hover a column name to see what it means, or a value to see the counts behind it.</li>
    </ul></div>`;
}

function renderTray() {
  const tray = $("#tray");
  if (!tray) return;
  const n = S.picked.length;
  tray.classList.toggle("hidden", !n);
  if (!n) return;
  const chip = (id, i) => `<span class="inline-flex items-center gap-1.5 rounded-full border border-line-2 bg-surface py-0.5 pr-1 pl-1 text-[13px]">${pickBadge(i, "size-4 text-[10px]")}<span${tipAttr(fullName(RUN[id]))}>${esc(RUN[id].model)}</span>
      <button type="button" data-unpick="${id}" class="grid size-5 place-items-center rounded-full text-muted hover:bg-track" aria-label="Remove ${esc(RUN[id].model)}">×</button></span>`;
  const note = n < 2 ? "click another row" : n === PICK_MAX ? `${PICK_MAX} at most` : "";
  tray.innerHTML = `<div class="mx-auto mb-3 flex max-w-6xl flex-wrap items-center gap-2 rounded-2xl border border-line-2 bg-raised px-4 py-2.5 shadow-xl sm:w-fit">
    ${S.picked.map(chip).join("")}
    <span class="ml-auto flex items-center gap-3">${note ? `<span class="text-[12px] text-muted">${note}</span>` : ""}
      <button type="button" data-profile class="text-[13px] font-semibold text-brand-ink hover:underline">Radar ↑</button>
      <button type="button" data-unpick="*" class="text-[13px] text-muted hover:text-ink">Clear</button>
      ${n > 1 ? `<a href="#/compare/${S.picked.join("/")}" class="rounded-lg bg-brand px-3 py-1 text-[13px] font-semibold text-on-brand no-underline">Compare ${n} →</a>` : ""}</span>
  </div>`;
}

function downloadCsv() {
  const view = D.views.find((v) => v.id === S.view);
  const rk = boardKey();
  const { rows, rank } = boardRows(rk);
  const shown = viewKeys(view, rk);
  const keys = [...new Set(shown.flatMap((k) => [k, ...(CONTEXT[k] ?? [])]))];
  const header = [
    "rank",
    "model",
    "training_set",
    "baseline",
    "family",
    "post_training",
    "provenance",
    "protocol",
    "pre_relaxed",
    "n_structures",
    ...keys.map((k) => `${COL[k].label}${COL[k].unit ? ` (${COL[k].unit})` : ""}${COL[k].experimental ? " [experimental]" : ""}`),
  ];
  const lines = rows.map((r) => [
    rank.get(r.id),
    r.model,
    r.training.join(" + "),
    r.baseline,
    r.family,
    r.post_training,
    provenance(r)?.[0] ?? "",
    r.protocol,
    r.prerelaxed,
    r.values.n,
    ...keys.map((k) => boardValue(r, k)),
  ]);
  saveCsv(`lemat-genbench_${S.group}_${S.view}.csv`, [header, ...lines]);
}

function saveCsv(name, rows) {
  const quote = (v) => (/[",\n]/.test(String(v ?? "")) ? `"${String(v).replace(/"/g, '""')}"` : String(v ?? ""));
  saveFile(name, rows.map((row) => row.map(quote).join(",")).join("\n") + "\n", "text/csv");
}

function saveFile(name, text, type) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

app.addEventListener("click", (e) => {
  if (SV.active) return;
  // A row click picks or unpicks it, unless it follows a link or ends a text selection.
  const row = e.target.closest("#table tbody tr[data-row]");
  const link = row && e.target.closest("a[href]");
  if (link) {
    if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) boardModelLink = link.getAttribute("href");
    return;
  }
  if (row && !getSelection().toString()) {
    const id = row.dataset.row;
    if (S.picked.includes(id)) S.picked = S.picked.filter((x) => x !== id);
    else if (S.picked.length < PICK_MAX) S.picked = [...S.picked, id];
    return markPicked();
  }
  const t = e.target.closest("[data-group],[data-kind],[data-view],[data-sort],[data-unpick],[data-rank],[data-profile]");
  if (!t) return;
  if (t.dataset.group) {
    S.group = t.dataset.group;
    store.set("group", S.group);
  } else if (t.dataset.kind) {
    S.kind = t.dataset.kind;
    store.set("kind", S.kind);
  } else if (t.dataset.rank) {
    S.rank = t.dataset.rank;
    store.set("rank", S.rank);
    S.sort = { key: S.rank, dir: -1 };
  } else if ("profile" in t.dataset) {
    return $("#profile").scrollIntoView({ behavior: "smooth" });
  } else if (t.dataset.view) {
    return selectView(t.dataset.view);
  } else if (t.dataset.sort) {
    const key = t.dataset.sort;
    const focused = document.activeElement === t;
    S.sort = { ...S.sort, key, dir: S.sort.key === key ? -S.sort.dir : bestFirst(key) };
    updateBoard();
    if (focused) $(`#table [data-sort="${CSS.escape(key)}"]`).focus({ preventScroll: true });
    if (e.detail) hideTip();
    return;
  } else if (t.dataset.unpick) {
    S.picked = t.dataset.unpick === "*" ? [] : S.picked.filter((id) => id !== t.dataset.unpick);
    return markPicked();
  }
  updateBoard();
});

// ---------- model page ----------

const STRIP_SECTIONS = [
  ["Score", ["score", "yield", "quality"]],
  ["Discovery", ["sun_msun", "sun", "msun", "unique", "novel", "stable", "metastable"]],
  ["Validity", ["valid", "charge_neutral", "distance_valid", "plausibility_valid"]],
  ["Energy", ["ehull", "rmsd"]],
  ["Distribution", ["js", "mmd", "fid"]],
  ["Diversity", ["element", "space_group", "site", "size"]],
  ["Supply risk", ["hhi_production", "hhi_reserve"]],
];

const STRIP_KEYS = new Set(STRIP_SECTIONS.flatMap(([, keys]) => keys));

// Secondary numbers shown in the hover of a value rather than as columns or strips.
const CONTEXT = {
  valid: ["charge_neutral", "distance_valid", "plausibility_valid"],
  stable: ["unique_in_stable"],
  metastable: ["unique_in_metastable"],
  ehull: ["ehull_std", "ehull_ensemble_std", "formation", "formation_std"],
  rmsd: ["rmsd_std"],
  hhi_production: ["hhi_combined"],
  hhi_reserve: ["hhi_combined"],
};

const CHEVRON = `<svg viewBox="0 0 24 24" class="size-4 shrink-0 text-muted transition-transform group-open:rotate-90" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>`;
// A card that opens on demand, for the detail most readers skip.
const fold = (title, hint, body) =>
  `<details class="group mt-5 rounded-2xl border border-line bg-surface">
    <summary class="flex cursor-pointer list-none flex-wrap items-center gap-x-3 gap-y-1 rounded-2xl p-5 hover:bg-raised group-open:rounded-b-none sm:px-6 [&::-webkit-details-marker]:hidden">
      <span class="flex items-center gap-2 self-center font-display text-lg font-semibold">${CHEVRON}${title}</span><span class="text-[14px] text-muted">${hint}</span></summary>
    <div class="px-5 pb-5 sm:px-6 sm:pb-6">${body}</div></details>`;

function renderModel(id, query) {
  const r = RUN[id];
  if (!r) return notFound();
  setProto(r.protocol);
  const v = r.values;
  const peers = peersOf([r]);
  const others = peers.runs.filter((o) => o.id !== r.id);
  let rankText = "Baseline, not ranked";
  if (partial(r)) rankText = "Fewer attempts than protocol v2 asks for, so not ranked";
  else if (!r.baseline) {
    const key = overallRankKey();
    const cohort = D.runs.filter((o) => !o.baseline && !partial(o) && o.protocol === r.protocol && o.group === r.group && (o === r || passesSwitches(o)));
    const { rank } = rankRuns(cohort, key);
    rankText = rank.has(r.id)
      ? `${ordinal(rank.get(r.id))} of ${rank.size} ${r.group === "Other" ? "models with other training data" : `${r.group} models`}`
      : `No ${COL[key].label} rank`;
    // The strips below may compare against every ranked model; say where it stands there too.
    const wide = peers.label !== `${r.group} models` && rankAmong(r, key, peers.runs);
    if (wide) rankText += ` · ${ordinal(wide.pos)} of ${wide.of} ${peers.label}`;
    const exclusion = boardExclusion(r);
    if (exclusion) rankText += ` · hidden on the board while ${exclusion}`;
  }
  const rankLine = `<p class="mt-1 text-[14px] text-ink-2">${esc(rankText)}</p>`;
  const sep = `<span class="px-1.5 text-muted" aria-hidden="true">·</span>`;
  const facts = [
    esc(trainingText(r)),
    r.baseline ? null : `<span class="cursor-help"${tipAttr(KIND_TIP[kindOf(r)])}>${kindOf(r) === "unknown" ? "family not known" : KIND_LABEL[kindOf(r)]}</span>`,
    `${int(v.n)} ${r.baseline ? "" : r.prerelaxed ? "pre-relaxed " : "raw "}structures${nonstandard(r) ? ` <span class="text-muted">(the protocol asks for ${int(protocolN(r))})</span>` : ""}`,
    `<span class="cursor-help"${tipAttr(PROTOCOL_TIP[r.protocol])}>protocol ${esc(r.protocol)}</span>`,
    r.date ? `evaluated ${esc(r.date)}` : null,
  ].filter(Boolean);
  const other = counterpart(r, r.protocol === "v2" ? "v1" : "v2");
  const links = [["Paper", r.paper], ["Code", r.code], ["Checkpoint", r.checkpoint]]
    .filter(([, u]) => u)
    .map(([k, u]) => `<a href="${esc(u)}" target="_blank" rel="noopener" class="inline-flex items-center gap-1.5"${tipAttr(`${k}\n${u}`)}>${linkIcon(u, icon(LINK_ICON[k]))}${k} ↗</a>`);
  if (other) links.push(`<a href="#/m/${other.id}"${tipAttr(`${fullName(other)}\n${PROTOCOL_TIP[other.protocol]}`)}>Protocol ${other.protocol} run →</a>`);
  const browse = r.structures?.url
    ? `<a href="${esc(r.structures.url)}" class="mt-4 inline-flex min-h-11 items-center gap-2 rounded-lg bg-brand px-3.5 py-2 text-[14px] font-bold text-on-brand no-underline hover:opacity-90">${icon(LINK_ICON.Structures)}<span>Browse <span class="num">${int(v.n)}</span> structures</span><span aria-hidden="true">→</span></a>`
    : "";
  const post = r.post_training == null ? "not known" : r.post_training === "none" ? "none" : `${r.post_training === "rl" ? "RL" : "other fine-tuning"}${r.post_training_note ? `: ${esc(r.post_training_note)}` : ""}`;
  const issue = (title, lines) =>
    `https://github.com/LeMaterial/lemat-genbench/issues/new?title=${encodeURIComponent(title)}&body=${encodeURIComponent(lines.join("\n"))}`;
  const runLines = [`Run: ${r.run_name}`, `Model: ${r.model} (${trainingText(r)})`];
  // Protocol v2 runs LeMat-GenBench did not sample are checked through the script route.
  const toSubmit = `<p>The model's authors can submit the script that made these structures from the Submit page. Once a rerun of a few batches matches, the run is marked ⭐ Checked.</p>
           <a class="mt-3 inline-block rounded-lg border border-line-2 px-3 py-1.5 text-[13px] font-semibold no-underline hover:border-brand" href="#/submit">Go to the Submit page</a>`;
  const reproduce =
    r.tier === "reproduced"
      ? `<p>LeMat-GenBench sampled this model itself; the sampling settings are under Run details.</p>`
      : r.tier === "open"
        ? `<p>The checkpoint is public, so LeMat-GenBench can sample the model itself under protocol v2 (${int(D.protocols.v2)} raw attempts).</p>
           <a class="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-brand px-3 py-1.5 text-[13px] font-semibold text-on-brand no-underline [--link-icon-color:currentColor] hover:opacity-90" target="_blank" rel="noopener" href="${esc(
             issue(`Re-evaluation request: ${r.model} (${trainingText(r)})`, [
               "Please sample this model from its public checkpoint under protocol v2.",
               "",
               ...runLines,
               `Checkpoint: ${r.checkpoint}`,
               `Code: ${r.code || ""}`,
               "Command that regenerates the samples: ",
               "Sampling settings (temperature, steps, guidance): ",
             ]),
           )}">${GITHUB_ICON}Ask LeMat-GenBench to sample it ↗</a>`
        : `<p>Without public weights the samples cannot be regenerated. Once a checkpoint is out, LeMat-GenBench can sample the model itself.</p>
           <a class="mt-3 inline-flex items-center gap-1.5 rounded-lg border border-line-2 px-3 py-1.5 text-[13px] font-semibold no-underline hover:border-brand" target="_blank" rel="noopener" href="${esc(
             issue(`Checkpoint release: ${r.model} (${trainingText(r)})`, ["We are releasing a checkpoint for this run so LeMat-GenBench can reproduce it.", "", ...runLines, "Checkpoint link: ", "Command that regenerates the samples: "]),
           )}">${GITHUB_ICON}Open an issue when a checkpoint is out ↗</a>`;
  const disclosed = r.sampling || r.compute;
  const made = disclosed
    ? [
        ["Rejection sampling", r.sampling?.n_drawn ? `${int(r.sampling.n_drawn)} drawn, ${nf(100 * rejection(r), 1)}% discarded: ${esc(r.sampling.rejection_filter || "")}` : r.sampling?.raw === false ? null : "none"],
        ["Sampling settings", r.sampling?.note ? esc(r.sampling.note) : null],
        [
          "Compute",
          [
            r.compute?.gpu_hours != null ? gpuTime(r.compute.gpu_hours) : "",
            r.compute?.gpu ? `${r.compute.n_gpus ? `${r.compute.n_gpus} × ` : ""}${esc(r.compute.gpu)}` : "",
            r.compute?.batch_size ? `batch ${int(r.compute.batch_size)}` : "",
            r.compute?.peak_vram_gb != null ? `${r.compute.peak_vram_lower_bound ? "≥ " : ""}${nf(r.compute.peak_vram_gb, 1)} GB peak` : "",
            esc(r.compute?.precision || ""),
          ]
            .filter(Boolean)
            .join(" · ") || null,
        ],
      ]
    : [["Sampling, compute", `<span class="text-muted">not reported; protocol v1 runs predate these fields</span>`]];
  const structuresText = r.structures?.url
    ? "in the structure viewer"
    : { anonymous: "anonymous", public: "public" }[r.structures?.visibility] ?? "not shown";
  const details = [
    ["Provenance", provenance(r) ? `${provenance(r)[0]}<br><span class="text-[13px] text-ink-2">${provenance(r)[1]}</span>` : null],
    ["Sampled by", r.sampled_by === "benchmark" ? "LeMat-GenBench" : r.sampled_by === "submitter" ? "the submitters" : `<span class="text-muted">not recorded</span>`],
    ["Post-training", post],
    ["Run ID", `<span class="break-all">${esc(r.run_name)}</span> <span class="text-muted">· protocol ${esc(r.protocol)}</span>`],
    ["Structures", r.structures?.url ? `<a href="${esc(r.structures.url)}">in the structure viewer</a>` : structuresText],
    ...made,
  ];

  const famRows = D.score.families
    .map(
      (f) => `<tr class="border-t border-line">
      <td class="py-1.5 pr-3"><span class="mr-2 inline-block size-2.5 rounded-sm align-middle" style="background:${famColor(f.id)}"></span>${f.label}</td>
      <td class="num py-1.5 pr-3 text-right text-muted">${nf(f.weight, 2)}</td>
      <td class="py-1.5 pr-3"><div class="flex items-center justify-end gap-2"><div class="h-1.5 w-16 rounded-full bg-track"><div class="h-full rounded-full" style="width:${100 * v[`grade_${f.id}`]}%;background:${famColor(f.id)}"></div></div><span class="num w-9 text-right">${nf(v[`grade_${f.id}`], 2)}</span></div></td>
      <td class="num py-1.5 text-right">${nf(v[`points_${f.id}`], 2)}</td></tr>`,
    )
    .join("");
  const metricRows = D.score.families
    .map(
      (f) =>
        `<tr><td colspan="4" class="pt-3 pb-1 font-display text-[13px] font-semibold"><span class="mr-2 inline-block size-2.5 rounded-sm align-middle" style="background:${famColor(f.id)}"></span>${f.label}</td></tr>` +
        f.metrics
          .map((m) => {
            const c = COL[m.key];
            const g = r.metric_grades[m.key];
            return `<tr class="border-t border-line">
              <td class="py-1.5 pr-3" data-tipcol="${m.key}"><span class="cursor-help">${esc(c.label)}</span> <span class="text-muted">${arrow(c.dir)}</span></td>
              <td class="num py-1.5 pr-3 text-right">${fmt(m.key, v[m.key])} <span class="text-muted">${esc(c.unit === "0–10" ? "" : c.unit)}</span></td>
              <td class="py-1.5 pr-3 text-[12px] text-muted">${TRANSFORM[m.transform](m.anchor)}</td>
              <td class="py-1.5"><div class="flex items-center justify-end gap-2"><div class="h-1.5 w-14 rounded-full bg-track"><div class="h-full rounded-full" style="width:${100 * g}%;background:${famColor(f.id)}"></div></div><span class="num w-9 text-right">${nf(g, 2)}</span></div></td></tr>`;
          })
          .join(""),
    )
    .join("");
  const scoreCard = card(
    `<div class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h2 class="flex items-center gap-1.5 font-display text-lg font-semibold">${FLASK} Score <span class="text-[13px] font-normal text-muted">v${D.score.version}, provisional, experimental</span></h2>
        <p class="mt-1"><span class="num font-display text-5xl font-bold tracking-tight">${nf(v.score, 2)}</span> <span class="num text-lg text-muted">± ${nf(1.96 * r.se, 2)}</span></p>
        ${rankLine}
      </div>
      <p class="num text-[14px] text-ink-2">Yield ${nf(v.yield, 2)} × (½ + ½ × Q ${nf(v.quality, 3)})</p>
    </div>
    <h3 class="mt-5 text-[13px] font-semibold text-ink-2">Where the points come from</h3>
    <div class="mt-2">${pointsBar(r, v.yield || 1, "h-4")}</div>
    <div class="mt-2">${familyLegend()}</div>
    <table class="mt-4 w-full text-[14px]">
      <thead><tr class="text-left text-[12px] text-muted"><th class="pb-1 font-semibold">Part</th><th class="pb-1 text-right font-semibold">Weight</th><th class="pb-1 pr-3 text-right font-semibold">Grade</th><th class="pb-1 text-right font-semibold">Points</th></tr></thead>
      <tbody>
        <tr class="border-t border-line"><td class="py-1.5 pr-3"><span class="mr-2 inline-block size-2.5 rounded-sm align-middle" style="background:var(--f-yield)"></span>Yield base</td><td></td><td></td><td class="num py-1.5 text-right">${nf(v.points_base, 2)}</td></tr>
        ${famRows}
        <tr class="border-t border-line text-muted"><td class="py-1.5 pr-3"><span class="hatch mr-2 inline-block size-2.5 rounded-sm align-middle"></span>Lost to quality</td><td></td><td class="num py-1.5 pr-3 text-right">Q ${nf(v.quality, 2)}</td><td class="num py-1.5 text-right">${nf(v.points_lost, 2)}</td></tr>
        <tr class="border-t-2 border-line-2 font-semibold"><td class="py-1.5">Score</td><td></td><td></td><td class="num py-1.5 text-right">${nf(v.score, 2)}</td></tr>
      </tbody></table>
    <details class="mt-4"><summary class="cursor-pointer text-[14px] font-semibold text-brand-ink">Quality grade by metric</summary>
      <p class="mt-1 text-[13px] text-muted">Each metric is graded from 0 to 1 on a fixed anchor, so a grade does not depend on the other models.</p>
      <table class="w-full text-[14px]"><tbody>${metricRows}</tbody></table></details>`,
    "mt-5",
  );

  const result = card(
    `<div class="grid items-end gap-x-10 gap-y-5 lg:grid-cols-[auto_1fr]">
      <div>
        <p><span class="num font-display text-5xl font-bold tracking-tight">${nf(v.sun_msun, 2)}</span><span class="num text-lg text-muted">%</span> <span class="num cursor-help text-lg text-muted"${tipAttr(`95% interval\n${v.sun_msun > 0 ? "Binomial" : "Wilson upper bound, nothing counted"}, from ${int(v.n)} structures.`)}>${pm(r, "sun_msun", 2)}</span></p>
        <p class="mt-1 text-[15px] font-semibold"><span data-tipcol="sun_msun" class="cursor-help underline decoration-muted/60 decoration-dotted underline-offset-4">SUN + mSUN</span></p>
        ${S.exp ? "" : rankLine}
      </div>
      <div>
        <h2 class="text-[13px] font-semibold text-ink-2">Where the ${int(v.n)} structures went</h2>
        <div class="mt-2">${attemptsBar(r, "h-4")}</div>${attemptsLegend(r)}
      </div>
    </div>`,
    "mt-5",
  );

  const stripRows = (keys) =>
    keys
      .map((k) => {
        const c = COL[k];
        const rk = rankAmong(r, k, peers.runs);
        const valueTip = [
          `${c.label}: ${withUnit(r, k)}`,
          c.kind === "rate" && r.counts[k] != null ? countLine(r, k) : null,
          perModel(r, k),
          ...(CONTEXT[k] ?? []).filter((x) => !STRIP_KEYS.has(x)).map((x) => `${COL[x].label}: ${withUnit(r, x)}`),
        ];
        return `<div class="mt-1.5 grid grid-cols-[7rem_1fr_4.5rem] items-center gap-3 text-[14px] sm:grid-cols-[9.5rem_1fr_6rem]">
          <span data-tipcol="${k}" class="cursor-help">${c.experimental ? `${FLASK} ` : ""}${esc(c.label)} <span class="whitespace-nowrap text-[12px] text-muted">${esc(c.unit)}</span></span>
          ${strip(k, others, [{ run: r, color: pickColor(0) }], false)}
          <span class="num cursor-help text-right"${tipAttr(valueTip.filter(Boolean).join("\n"))}>${fmt(k, v[k])}${rk ? `<span class="block text-[11px] text-muted sm:inline sm:pl-1.5">${rk.pos}/${rk.of}</span>` : ""}</span></div>`;
      })
      .join("");
  const compared = card(
    `<div class="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">${h2(`Against the other ${others.length} ${peers.label}`)}
      <p class="text-[13px] text-muted">The larger dot is ${esc(r.model)}; right is better. <button id="run-csv" class="ml-2 font-semibold text-brand-ink hover:underline">Download all values (CSV)</button></p></div>
    <div class="mt-4 grid gap-x-10 lg:grid-cols-2">${[STRIP_SECTIONS.slice(0, 3), STRIP_SECTIONS.slice(3)]
      .map(
        (column) =>
          `<div>${column
            .map(([title, keys]) => [title, keys.filter(shownCol)])
            .filter(([, keys]) => keys.length)
            .map(([title, keys]) => `<div class="mb-4"><h3 class="text-[12px] font-semibold uppercase tracking-wide text-muted">${title}</h3>${stripRows(keys)}</div>`)
            .join("")}</div>`,
      )
      .join("")}</div>`,
    "mt-5",
  );

  app.innerHTML = `
  <nav class="pt-6 text-[14px]"><a href="#/" class="no-underline hover:underline">← Leaderboard</a></nav>
  <header class="mt-3 flex flex-wrap items-start justify-between gap-4">
    <div class="min-w-0">
      <h1 class="flex flex-wrap items-center gap-x-3 font-display text-3xl font-bold tracking-tight sm:text-4xl">${esc(r.model)} <span class="text-xl font-normal">${markers(r, { paper: false })}</span></h1>
      <p class="mt-2 text-[15px] text-ink-2">${facts.join(sep)}</p>
      ${browse}
      ${links.length ? `<p class="${browse ? "mt-3" : "mt-1"} flex flex-wrap gap-x-4 text-[14px]">${links.join("")}</p>` : ""}
    </div>
    <label class="flex items-center gap-2 text-[14px]"><span class="text-muted">Compare with</span>
      <select id="compare-with" class="max-w-[16rem] rounded-lg border border-line-2 bg-surface px-2 py-1.5 text-[14px]">
        <option value="">choose a model</option>
        ${D.runs.filter((o) => o.id !== r.id && o.protocol === r.protocol).map((o) => `<option value="${o.id}">${esc(fullName(o))}</option>`).join("")}
      </select></label>
  </header>
  ${r.notes ? `<p class="mt-3 text-[14px] text-ink-2"><span class="font-semibold">Notes.</span> ${esc(r.notes)}</p>` : ""}
  ${S.exp ? scoreCard : ""}
  ${result}
  ${compared}
  ${r.structures?.url ? '<div id="m-stats"><p id="st-loading" class="py-12 text-center text-muted">Loading the statistics…</p></div>' : ""}
  ${
    r.baseline
      ? ""
      : fold(
          "Run details",
          esc(`${provenance(r)[0]} · structures ${structuresText}`),
          `<dl class="grid grid-cols-[7.5rem_1fr] gap-x-4 gap-y-2 text-[14px] sm:grid-cols-[9rem_1fr]">${details
            .map(([k, val]) => `<dt class="text-muted">${k}</dt><dd>${val ?? '<span class="text-muted">not reported</span>'}</dd>`)
            .join("")}</dl>
          <div class="mt-4 rounded-xl bg-raised p-4 text-[14px] text-ink-2"><h3 class="font-display text-[14px] font-semibold text-ink">Reproduce this run</h3>${markOf(r) && markOf(r) !== "checked" ? toSubmit : reproduce}</div>`,
        )
  }`;

  $("#compare-with").addEventListener("change", (e) => {
    if (e.target.value) location.hash = `#/compare/${r.id}/${e.target.value}`;
  });
  $("#run-csv").addEventListener("click", () =>
    saveCsv(`lemat-genbench_${r.id}.csv`, [
      ["metric", "unit", "value", "count", "experimental"],
      ...D.columns.filter((c) => shownCol(c.key)).map((c) => [c.label, c.unit, v[c.key], r.counts[c.key], c.experimental]),
    ]),
  );
  if (r.structures?.url) return renderStats(r, query);
}

// ---------- compare page ----------

const COMPARE_ROWS = [
  ["Score", ["score", "yield", "quality", "grade_energy", "grade_distribution", "grade_diversity", "grade_hhi"]],
  ["Discovery", ["sun_msun", "sun", "msun", "valid", "unique", "novel", "stable", "metastable"]],
  ["Energy", ["ehull", "rmsd", "ehull_ensemble_std"]],
  ["Distribution", ["js", "mmd", "fid"]],
  ["Diversity", ["element", "space_group", "site", "size"]],
  ["Supply risk", ["hhi_production", "hhi_reserve"]],
];

function renderCompare(ids) {
  const known = [...new Set(ids)].filter((id) => RUN[id]);
  const protocol = known.length ? RUN[known[0]].protocol : S.proto;
  const want = known.filter((id) => RUN[id].protocol === protocol).slice(0, PICK_MAX);
  if (want.length < 2) {
    const top = D.runs.filter((r) => r.protocol === protocol && r.group === "MP-20" && !r.baseline).map((r) => r.id);
    want.push(...top.filter((id) => !want.includes(id)).slice(0, 2 - want.length));
  }
  if (want.join("/") !== ids.join("/")) return location.replace(`#/compare/${want.join("/")}`);
  setProto(protocol);
  const go = (list) => (location.hash = `#/compare/${list.join("/")}`);
  const runs = want.map((id) => RUN[id]);
  const n = runs.length;
  const two = n === 2;
  const peers = peersOf(runs);
  const others = peers.runs.filter((o) => !runs.includes(o));
  const marks = runs.map((run, i) => ({ run, color: pickColor(i) }));
  const scale = Math.max(...runs.map((r) => r.values.yield)) || 1;
  const rk = overallRankKey();
  const hwOf = (x, y) => Math.hypot(halfWidth(x, rk), halfWidth(y, rk));
  const named = (r) => `<span class="whitespace-nowrap">${pickBadge(runs.indexOf(r), "size-4 text-[10px]")} ${esc(r.model)}</span>`;
  let verdict;
  if (two) {
    const [A, B] = runs;
    const d = A.values[rk] - B.values[rk];
    const what = S.exp ? ["The scores", "scores", "points"] : ["The SUN + mSUN shares", "has a SUN + mSUN share", "percentage points"];
    verdict =
      Math.abs(d) < hwOf(A, B)
        ? `${what[0]} differ by ${nf(Math.abs(d), 2)}, within the 95% interval of the difference (± ${nf(hwOf(A, B), 2)}): not distinguishable.`
        : `${named(d > 0 ? A : B)} ${what[1]} ${nf(Math.abs(d), 2)} ${what[2]} higher, outside the 95% interval of the difference (± ${nf(hwOf(A, B), 2)}).`;
  } else {
    // Neighbours in the order, with ≈ where their difference is within its 95% interval.
    const order = [...runs].sort((x, y) => y.values[rk] - x.values[rk]);
    const chain = order.map((r, i) => (i ? (Math.abs(order[i - 1].values[rk] - r.values[rk]) < hwOf(order[i - 1], r) ? " ≈ " : " > ") : "") + named(r)).join("");
    verdict = `By ${esc(COL[rk].label)}: ${chain}. ≈ marks a difference within its 95% interval.`;
  }

  const options = (sel, skip = []) =>
    D.runs
      .filter((o) => o.protocol === protocol && (o.id === sel || !skip.includes(o.id)))
      .map((o) => `<option value="${o.id}" ${o.id === sel ? "selected" : ""}>${esc(fullName(o))}</option>`)
      .join("");
  const picker = (r, i) => `<div class="min-w-0 rounded-2xl border border-line bg-surface p-5">
    <div class="flex items-center gap-2">${pickBadge(i)}
      <select data-side="${i}" class="w-0 min-w-0 flex-1 truncate rounded-lg border border-line-2 bg-surface px-2 py-1.5 text-[14px]" aria-label="Model ${"ABCDE"[i]}">${options(r.id)}</select>
      ${two ? "" : `<button type="button" data-drop="${i}" class="grid size-7 shrink-0 place-items-center rounded-full text-muted hover:bg-track" aria-label="Remove ${esc(r.model)}">×</button>`}</div>
    <h2 class="mt-3 flex flex-wrap items-center gap-x-2 font-display text-2xl font-bold [overflow-wrap:anywhere]"><a href="#/m/${r.id}" class="text-ink no-underline hover:underline">${esc(r.model)}</a> <span class="text-base font-normal">${markers(r)}</span></h2>
    <p class="text-[14px] text-muted">${esc(trainingText(r))}${r.baseline ? "" : ` · ${KIND_LABEL[kindOf(r)]}`} · ${int(r.values.n)} structures${r.prerelaxed ? " · pre-relaxed" : ""}</p>
    ${
      S.exp
        ? `<p class="mt-3"><span class="num font-display text-4xl font-bold">${nf(r.values.score, 2)}</span> <span class="num text-muted">± ${nf(1.96 * r.se, 2)}</span> <span class="text-[13px] text-muted">score ${FLASK}</span></p>
    <div class="mt-3">${pointsBar(r, scale, "h-3.5")}</div>
    <p class="num mt-1.5 text-[13px] text-muted">yield ${nf(r.values.yield, 2)} · Q ${nf(r.values.quality, 3)}</p>`
        : `<p class="mt-3"><span class="num font-display text-4xl font-bold">${nf(r.values.sun_msun, 2)}</span><span class="num text-muted">% ${pm(r, "sun_msun", 2)}</span> <span class="text-[13px] text-muted">SUN + mSUN</span></p>
    <div class="mt-3">${attemptsBar(r, "h-3.5")}</div>`
    }
  </div>`;

  // Label, strip, one value per model, and for two models their difference.
  const grid = `style="--g:11rem 1fr repeat(${n},4.5rem)${two ? " 6.5rem" : ""};--gm:${two ? "1fr 4.5rem 4.5rem" : `repeat(${n},1fr)`}"`;
  const gridCls = "grid grid-cols-(--gm) gap-x-3 gap-y-1 sm:grid-cols-(--g)";
  const row = (k) => {
    const c = COL[k];
    const vals = runs.map((r) => r.values[k]);
    const known = vals.filter((v) => v != null);
    const best = !two && c.dir && known.length > 1 ? (c.dir > 0 ? Math.max(...known) : Math.min(...known)) : null;
    let diff = "";
    if (two) {
      const [a, b] = vals;
      const delta = a != null && b != null ? a - b : null;
      const hw = runs.map((r) => halfWidth(r, k));
      const same = delta != null && hw[0] != null && Math.abs(delta) < Math.hypot(hw[0], hw[1]);
      const better = delta == null || !c.dir || Math.abs(delta) < 1e-12 ? null : c.dir * delta > 0 ? 0 : 1;
      diff = `<span class="num hidden items-center justify-end gap-1.5 text-right sm:flex"${same ? tipAttr("Within the 95% interval of the difference") : ""}>${delta == null ? "—" : `${same ? '<span class="text-muted">≈</span>' : ""}${signed(delta, c.digits)}${better != null && !same ? pickBadge(better) : '<span class="size-5"></span>'}`}</span>`;
    }
    return `<div class="${gridCls} items-start border-t border-line py-2.5 text-[14px]" ${grid}>
      <span data-tipcol="${k}" class="cursor-help${two ? "" : " col-span-full sm:col-span-1"}">${c.experimental ? `${FLASK} ` : ""}${esc(c.label)} <span class="text-[12px] text-muted">${esc(c.unit)} ${arrow(c.dir)}</span></span>
      <div class="col-span-full ${two ? "row-start-2" : "row-start-3"} sm:col-span-1 sm:row-start-auto">${strip(k, others, marks)}</div>
      ${vals.map((v) => `<span class="num text-right${v != null && v === best ? " font-semibold" : ""}">${fmt(k, v)}</span>`).join("")}
      ${diff}
    </div>`;
  };

  const segs = runs.map(pointsSegments);
  const th = (x) => `<th class="pb-1 text-right font-semibold">${x}</th>`;
  const td = (x) => `<td class="num py-1.5 text-right">${x}</td>`;
  app.innerHTML = `
  <nav class="pt-6 text-[14px]"><a href="#/" class="no-underline hover:underline">← Leaderboard</a></nav>
  <div class="mt-3 flex flex-wrap items-center justify-between gap-3">
    <h1 class="font-display text-3xl font-bold tracking-tight">Compare</h1>
    ${n < PICK_MAX ? `<select data-add class="max-w-[16rem] rounded-lg border border-line-2 bg-surface px-2 py-1.5 text-[14px]" aria-label="Add a model"><option value="">+ Add a model</option>${options(null, want)}</select>` : ""}
  </div>
  <p class="mt-1 text-[15px] text-ink-2">${verdict}</p>
  <div class="mt-5 grid gap-4 ${two ? "md:grid-cols-2" : "md:grid-cols-2 xl:grid-cols-3"}">${runs.map(picker).join("")}</div>
  ${S.exp ? `<div class="mt-3">${familyLegend()}</div>` : `<div class="mt-3">${attemptsLegend(runs[0], false)}</div>`}
  ${card(`${h2("Profile", "Further out is better on every axis. Hover a point or an axis name for the values.")}<div class="mt-2">${radar(marks)}</div>`, "mt-5")}

  ${S.exp ? card(
    `${h2(`${FLASK} Where the score comes from`, "Points per part. The full bar is the yield; each quality family earns part of the other half.")}
    <div class="overflow-x-auto"><table class="mt-3 w-full text-[14px]"><thead><tr class="text-[12px] text-muted"><th class="pb-1 text-left font-semibold">Part</th>${runs.map((_, i) => th(pickBadge(i))).join("")}${two ? th("A − B") : ""}</tr></thead><tbody>
    ${segs[0]
      .map(([f, , label], j) => `<tr class="border-t border-line"><td class="py-1.5"><span class="${f === "lost" ? "hatch " : ""}mr-2 inline-block size-2.5 rounded-sm align-middle" style="${f === "lost" ? "" : `background:${famColor(f)}`}"></span>${label}</td>
        ${segs.map((sg) => td(nf(sg[j][1], 2))).join("")}${two ? td(signed(segs[0][j][1] - segs[1][j][1], 2)) : ""}</tr>`)
      .join("")}
    <tr class="border-t-2 border-line-2 font-semibold"><td class="py-1.5">Score</td>${runs.map((r) => td(nf(r.values.score, 2))).join("")}${two ? td(signed(runs[0].values.score - runs[1].values.score, 2)) : ""}</tr>
    </tbody></table></div>`,
    "mt-5",
  ) : ""}

  ${card(
    `${h2("Metric by metric", `Dots are the other ${peers.label}; the better end is on the right. ${two ? "≈ marks a rate or score difference within its 95% interval." : "The best value among these models is in bold."}`)}
    <div class="${gridCls} mt-3 pb-1 text-[12px] font-semibold text-muted" ${grid}><span class="${two ? "" : "max-sm:hidden"}"></span><span class="max-sm:hidden"></span>${runs.map((_, i) => `<span class="flex justify-end">${pickBadge(i)}</span>`).join("")}${two ? `<span class="hidden text-right sm:block">A − B, better</span>` : ""}</div>
    ${COMPARE_ROWS.map(([title, keys]) => [title, keys.filter(shownCol)])
      .filter(([, keys]) => keys.length)
      .map(([title, keys]) => `<h3 class="mt-4 text-[12px] font-semibold uppercase tracking-wide text-muted">${title}</h3>${keys.map(row).join("")}`)
      .join("")}`,
    "mt-5",
  )}

  ${card(
    `${h2("Where the structures went")}
    ${runs
      .map(
        (r, i) => `<div class="mt-4 flex items-center gap-3">${pickBadge(i)}<div class="flex-1">${attemptsBar(r, "h-3.5")}</div></div>
        <p class="num mt-1 pl-8 text-[13px] text-muted">${attempts(r)
          .map((p) => `${p.label} ${nf(p.share, 1)}%`)
          .join(" · ")}</p>`,
      )
      .join("")}
    <div class="mt-3">${attemptsLegend(runs[0], false)}</div>`,
    "mt-5",
  )}`;

  for (const sel of $$("select[data-side]"))
    sel.addEventListener("change", (e) => {
      const i = +e.target.dataset.side;
      const next = [...want];
      const j = next.indexOf(e.target.value);
      if (j >= 0) next[j] = next[i];
      next[i] = e.target.value;
      go(next);
    });
  for (const b of $$("[data-drop]")) b.addEventListener("click", () => go(want.filter((_, i) => i !== +b.dataset.drop)));
  $("[data-add]")?.addEventListener("change", (e) => e.target.value && go([...want, e.target.value]));
}

// ---------- submit page ----------

const LIBS = {
  zip: ["https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js", () => window.JSZip],
  csv: ["https://cdnjs.cloudflare.com/ajax/libs/PapaParse/5.4.1/papaparse.min.js", () => window.Papa],
};
const loading = {};
function lib(name) {
  const [src, get] = LIBS[name];
  loading[name] ??= new Promise((resolve, reject) => {
    if (get()) return resolve(get());
    const s = Object.assign(document.createElement("script"), { src, onload: () => resolve(get()) });
    s.onerror = () => {
      delete loading[name];
      reject(new Error(`could not load ${src}`));
    };
    document.head.append(s);
  });
  return loading[name];
}

const PROTOCOL_N = 10000;
const FIELD_GROUPS = [
  ["Route", ""],
  ["Model", ""],
  ["Provenance", "With public weights in Checkpoint, a structures-only run is marked 🔓 Open checkpoint. Without them it is marked 🔒 Structures only. A run submitted with a script is marked ⭐ Checked in either case."],
  ["Sampling", ""],
  ["Publication", "The results and every field except the email and the recipe link are published with the run."],
  ["Attestations", "Both are required."],
];
// when: [condition on the manifest, its description]; the field is shown and required when it holds, and with forbid, an error otherwise.
const FIELDS = {
  route: {
    group: "Route", type: "enum", values: ["script", "structures"], required: true, label: "Route",
    choices: {
      script: ["Structures and a script", "The structures are submitted with the script that generated them. LeMat-GenBench reruns a few batches under its own seed, checks that they match the submitted structures and measures memory and GPU-hours. A private model may provide a private image that is used only for this check.", "⭐ Checked"],
      structures: ["Structures only", "The structures are scored in the same way, but they cannot be checked against the model and no compute is reported.", "🔓 Open checkpoint or 🔒 Structures only"],
    },
  },
  recipe_url: { group: "Route", type: "url", when: [(m) => m.route === "script", "with route: script"], forbid: true, label: "Recipe link", hint: "A public repository or archive, or a private repository or image shared with LeMat-GenBench. The link is never published.", placeholder: "https://github.com/…" },
  // The board's model column is sized for 25 characters and the RL chip (modelCell).
  model_name: { group: "Model", type: "string", required: true, maxLength: 25, label: "Model name", hint: "As the board will show it; up to 25 characters.", placeholder: "MyModel-v2" },
  family: { group: "Model", type: "enum", values: ["llm", "autoregressive", "diffusion", "flow", "other"], labels: { llm: "LLM on crystal text", autoregressive: "Autoregressive (Wyckoff or symmetry tokens)", diffusion: "Diffusion", flow: "Flow (flow matching, interpolants)", other: "Other" }, required: true, label: "Family" },
  family_note: { group: "Model", type: "string", when: [(m) => m.family === "other", "with family: other"], label: "Model type", placeholder: "which kind of model" },
  training_set: { group: "Model", type: "enum", values: ["mp-20", "alex-mp-20", "other"], labels: { "mp-20": "MP-20", "alex-mp-20": "Alex-MP-20", other: "Other" }, required: true, label: "Training set" },
  training_set_note: { group: "Model", type: "string", when: [(m) => m.training_set === "other", "with training_set: other"], label: "Training data", placeholder: "which data" },
  post_training: { group: "Model", type: "enum", values: ["none", "rl", "other"], labels: { none: "None", rl: "RL: tuned with a reward", other: "Other" }, required: true, label: "Post-training" },
  post_training_note: { group: "Model", type: "string", when: [(m) => ["rl", "other"].includes(m.post_training), "with post_training: rl or other"], label: "Post-training method", placeholder: "what was done" },
  paper_url: { group: "Provenance", type: "url", label: "Paper", placeholder: "https://arxiv.org/abs/…" },
  code_url: { group: "Provenance", type: "url", label: "Code", placeholder: "https://github.com/…" },
  checkpoint_url: { group: "Provenance", type: "url", label: "Checkpoint", hint: "Public weights the samples came from.", placeholder: "https://huggingface.co/…" },
  rejection_sampling: { group: "Sampling", type: "bool", required: true, label: "Some generated structures were discarded before submission (rejection sampling)", short: "Rejection sampling" },
  n_drawn: { group: "Sampling", type: "int", when: [(m) => m.rejection_sampling === true, "with rejection_sampling: true"], forbid: true, label: "Structures generated in total", hint: "Every generated structure, kept or discarded. The structures file contains the kept ones." },
  rejection_filter: { group: "Sampling", type: "string", when: [(m) => m.rejection_sampling === true, "with rejection_sampling: true"], forbid: true, label: "Rejection filter", hint: "What was discarded and how.", placeholder: "SMACT charge balance" },
  mlip_in_loop: { group: "Sampling", type: "bool", short: "MLIP in the loop", label: "The model calls an MLIP or DFT during generation, for example for relaxation or guidance inside the sampling loop." },
  structures_visibility: {
    group: "Publication", type: "enum", values: ["anonymous", "public"], required: true, label: "Structures",
    choices: {
      anonymous: ["Anonymous", "Used for scoring and audit only. The structures are never shown."],
      public: ["Shown in the structure viewer", "I agree to have these structures and the outcome of each attempt shown, under the model's name, in the leaderboard's structure viewer."],
    },
  },
  contact: { group: "Publication", type: "email", required: true, label: "Contact email", hint: "Never shown or written into a result.", placeholder: "you@example.org" },
  attest_raw: { group: "Attestations", type: "bool", required: true, mustBeTrue: true, short: "The raw-structures statement", label: "The structures are as generated by the model, with no MLIP or DFT relaxation after generation and no deduplication." },
  attest_complete: { group: "Attestations", type: "bool", required: true, mustBeTrue: true, short: "The completeness statement", label: "Every attempt is in the file, failures included, apart from a disclosed rejection filter." },
};
const V1_FIELDS = { relaxed: "Drop it; submissions are raw and the benchmark relaxes them", model_checkpoint: "Use checkpoint_url" };

// The manifest the form describes; hidden conditional fields are left out.
function formManifest(form) {
  const read = () => {
    const m = {};
    for (const [k, f] of Object.entries(FIELDS)) {
      const el = form.elements[k];
      if (!el || el.disabled) continue;
      if (f.type === "bool") {
        if (el.checked) m[k] = true;
        else if (f.required) m[k] = false;
        continue;
      }
      const v = el.value.trim();
      if (!v) continue;
      m[k] = f.type === "int" && /^\d+$/.test(v) ? Number(v) : v;
    }
    return m;
  };
  const all = read();
  for (const [k, f] of Object.entries(FIELDS)) {
    if (!f.when) continue;
    const on = f.when[0](all);
    form.elements[k].disabled = !on;
    form.elements[k].closest("[data-field]").hidden = !on;
  }
  return read();
}

function manifestYaml(m) {
  const value = (k, f) => (typeof m[k] === "string" && f.type !== "enum" ? JSON.stringify(m[k]) : String(m[k]));
  return (
    FIELD_GROUPS.map(([g]) => {
      const lines = Object.entries(FIELDS)
        .filter(([k, f]) => f.group === g && m[k] != null)
        .map(([k, f]) => `${k}: ${value(k, f)}`);
      return lines.length ? `# ${g}\n${lines.join("\n")}` : "";
    })
      .filter(Boolean)
      .join("\n\n") + "\n"
  );
}

function checkManifest(m, push) {
  if (!m || typeof m !== "object" || Array.isArray(m)) return push("bad", "manifest.yaml must be a mapping of field names to values.");
  for (const k of Object.keys(m))
    if (!FIELDS[k]) push("bad", V1_FIELDS[k] ? `${k} is a v1 field. ${V1_FIELDS[k]}.` : `Unknown field “${k}”. Allowed fields: ${Object.keys(FIELDS).join(", ")}.`);
  for (const [k, f] of Object.entries(FIELDS)) {
    const v = m[k];
    const bad = (text) => push("bad", text, k);
    const cond = f.when?.[0](m);
    if (v == null) {
      if (f.required) bad(`${k} is required.`);
      else if (cond) bad(`${k} is required ${f.when[1]}.`);
      continue;
    }
    if (f.forbid && !cond) {
      bad(`${k} is allowed only ${f.when[1]}.`);
      continue;
    }
    if (f.type === "string" || f.type === "url" || f.type === "email") {
      if (typeof v !== "string") bad(`${k} must be text; put it in quotes.`);
      else if (!v.trim()) bad(`${k} must not be empty; leave it out instead.`);
      else if (f.maxLength && [...v.trim()].length > f.maxLength) bad(`${k} has ${[...v.trim()].length} characters; at most ${f.maxLength}, so it fits on one line of the board.`);
      else if (f.type === "url" && !isHttpLink(v)) bad(`${k} must be an http(s) link.`);
      else if (f.type === "email" && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(v.trim())) bad(`${k} must be an email address.`);
    } else if (f.type === "enum" && !f.values.includes(v)) bad(`${k} must be one of ${f.values.join(", ")}; got “${v}”.`);
    else if (f.type === "int" && !(Number.isInteger(v) && v > 0)) bad(`${k} must be a positive whole number, without separators.`);
    else if (f.type === "bool" && typeof v !== "boolean") bad(`${k} must be true or false.`);
    else if (f.mustBeTrue && v !== true) bad(`${k} must be true. ${f.label}`);
  }
  push("ok", m.route === "script" ? "The run will be marked ⭐ Checked once the rerun matches." : m.checkpoint_url != null ? "The run will be marked 🔓 Open checkpoint." : "The run will be marked 🔒 Structures only.");
  if (m.structures_visibility === "anonymous" || m.structures_visibility === "public")
    push("ok", m.structures_visibility === "public" ? "You agree to have the structures shown in the leaderboard's structure viewer, with the outcome of each attempt." : "Structures stay anonymous: used for scoring and audit only.");
}

const plural = (n, one, many) => `${int(n)} ${n === 1 ? one : many}`;
const isStructure = (s) =>
  s && typeof s === "object" && Array.isArray(s.lattice?.matrix) && s.lattice.matrix.length === 3 && Array.isArray(s.sites) && s.sites.length > 0 && s.sites.every((x) => Array.isArray(x.abc) || Array.isArray(x.xyz));
const looksLikeCif = (t) => /_cell_length_a/.test(t) && /_atom_site_(fract|Cartn)_x/.test(t);

async function checkStructures(file, push, progress) {
  const name = file.name;
  if (name === "structures.zip") {
    const JSZip = await lib("zip");
    let zip;
    try {
      zip = await JSZip.loadAsync(file);
    } catch {
      return push("bad", "structures.zip is not a readable ZIP archive."), null;
    }
    const entries = Object.values(zip.files).filter((f) => !f.dir && !f.name.startsWith("__MACOSX/") && !f.name.split("/").pop().startsWith("."));
    const cifs = entries.filter((f) => /\.cif$/i.test(f.name));
    const other = entries.filter((f) => !/\.cif$/i.test(f.name));
    if (other.length) push("bad", `structures.zip must hold only .cif files; it also holds ${int(other.length)} other file${other.length > 1 ? "s" : ""}, for example ${other[0].name}.`);
    let unreadable = 0;
    for (let i = 0; i < cifs.length; i++) {
      if (!looksLikeCif(await cifs[i].async("string"))) unreadable++;
      if (i % 250 === 0) progress(`Reading CIF files: ${int(i)} of ${int(cifs.length)}`);
    }
    if (unreadable === cifs.length && cifs.length) push("bad", "None of the CIF files has cell lengths and atom sites.");
    else if (cifs.length) {
      if (unreadable) push("warn", `${plural(unreadable, "CIF file is empty or lacks", "CIF files are empty or lack")} cell lengths or atom sites. They are kept and count as failed attempts.`);
      push("ok", `${int(cifs.length - unreadable)} of ${int(cifs.length)} CIF files (${nf((100 * (cifs.length - unreadable)) / cifs.length, 1)}%) have cell lengths and atom sites.`);
    }
    return cifs.length;
  }
  if (name !== "structures.csv" && name !== "structures.csv.gz")
    return push("bad", `The structures file must be named structures.csv, structures.csv.gz or structures.zip, not “${name}”.`), null;
  let text;
  try {
    text = name.endsWith(".gz") ? await new Response(file.stream().pipeThrough(new DecompressionStream("gzip"))).text() : await file.text();
  } catch {
    return push("bad", `${name} could not be decompressed as gzip.`), null;
  }
  const Papa = await lib("csv");
  // Blank lines are empty attempts, so they are kept; only the file's final newline is dropped.
  const { data, meta, errors } = Papa.parse(text.replace(/\r?\n$/, ""), { header: true, delimiter: ",", skipEmptyLines: false });
  if (!meta.fields?.includes("structure")) return push("bad", `${name} needs a column named structure; its columns are ${(meta.fields || []).join(", ") || "none"}.`), null;
  const extra = meta.fields.filter((f) => f !== "structure" && f !== "id");
  if (extra.length) push("bad", `Unexpected columns: ${extra.join(", ")}. Only structure and id are allowed.`);
  const malformed = errors.filter((e) => !(e.code === "TooFewFields" && !data[e.row]?.structure));
  if (malformed.length) push("bad", `${plural(malformed.length, "row is", "rows are")} malformed CSV, first at row ${int((malformed[0].row ?? 0) + 2)}: ${malformed[0].message}.`);
  let empty = 0;
  let failed = 0;
  let first = null;
  data.forEach((row, i) => {
    if (!row.structure?.trim()) return empty++;
    let ok = false;
    try {
      ok = isStructure(JSON.parse(row.structure));
    } catch {}
    if (!ok) {
      failed++;
      first ??= i + 2;
    }
  });
  const parsed = data.length - empty - failed;
  if (!parsed && data.length) push("bad", "No row holds a pymatgen Structure as JSON (Structure.as_dict()). Check the structure column.");
  else if (data.length) {
    if (empty) push("warn", `${plural(empty, "row is", "rows are")} empty. They are kept and count as failed attempts.`);
    if (failed) push("warn", `${plural(failed, "row does", "rows do")} not parse as a pymatgen Structure, first at line ${int(first)}. They are kept and count as failed attempts.`);
    push("ok", `${int(parsed)} of ${int(data.length)} attempts (${nf((100 * parsed) / data.length, 1)}%) parse as pymatgen Structures.`);
  }
  if (meta.fields.includes("id")) {
    const ids = data.map((r) => r.id);
    const dupes = ids.length - new Set(ids).size;
    if (dupes) push("warn", `${plural(dupes, "id value is", "id values are")} repeated; ids should identify one sample each.`);
  }
  return data.length;
}

// Checks the chosen structures file against the manifest written in step 2. Returns the number of problems.
let checkRun = 0;
async function runCheck(files, manifest) {
  const run = ++checkRun;
  const out = $("#check-out");
  const items = [];
  const push = (level, text) => items.push({ level, text });
  const progress = (text) => run === checkRun && (out.innerHTML = `<p class="text-[14px] text-muted">${esc(text)}</p>`);
  progress("Checking…");
  try {
    const structureFiles = files;
    // The form's problems are listed next to the form, so here they count as one.
    let formBad = 0;
    checkManifest(manifest, (level, text) => (level === "bad" ? formBad++ : push(level, text)));
    push(formBad ? "bad" : "ok", formBad ? `The manifest in step 2 has ${plural(formBad, "field", "fields")} to complete or fix.` : "Manifest: the one written in step 2.");
    let count = null;
    if (!structureFiles.length) push("bad", "Choose a structures file: structures.csv, structures.csv.gz or structures.zip.");
    else if (structureFiles.length > 1) push("bad", `A submission has exactly one structures file; ${structureFiles.length} other files were chosen.`);
    else count = await checkStructures(structureFiles[0], push, progress);
    if (count != null) {
      if (count === PROTOCOL_N) push("ok", `${int(PROTOCOL_N)} attempts, as protocol v2 requires.`);
      else if (count < PROTOCOL_N) push("warn", `The structures file contains ${int(count)} attempts. Protocol v2 scores every run out of ${int(PROTOCOL_N)}, so the ${plural(PROTOCOL_N - count, "missing attempt counts", "missing attempts count")} as failed.`);
      else push("bad", `The structures file contains ${int(count)} attempts. Protocol v2 takes at most ${int(PROTOCOL_N)}, so this file would be rejected. Submit the first ${int(PROTOCOL_N)} attempts as generated, not a selection.`);
      const drawn = manifest?.rejection_sampling === true && Number.isInteger(manifest.n_drawn) ? manifest.n_drawn : null;
      if (drawn != null && drawn < count) push("bad", `Structures generated in total (${int(drawn)}) is below the number of attempts in the structures file (${int(count)}). It counts every generated structure, kept or discarded.`);
      else if (drawn === count) push("warn", "Structures generated in total equals the number of attempts in the structures file, so no structure was discarded. Untick rejection sampling.");
      else if (drawn != null) push("warn", `Rejection sampling discarded ${nf(100 * (1 - count / drawn), 1)}% of the generated structures. The run will carry a ✂️ mark and will be shown greyed and unranked.`);
    }
  } catch (e) {
    push("bad", `The check could not run: ${e.message}.`);
  }
  if (run !== checkRun) return null;
  const bad = items.filter((i) => i.level === "bad").length;
  const icon = { ok: ["✓", "text-good"], warn: ["!", "text-warn-ink"], bad: ["✕", "text-bad"] };
  const order = { bad: 0, warn: 1, ok: 2 };
  out.innerHTML = `${
    bad
      ? `<p class="font-display text-[15px] font-semibold text-bad">✕ ${plural(bad, "problem", "problems")} to fix</p>`
      : `<div class="rounded-xl bg-brand-soft p-4"><p class="font-display text-[16px] font-semibold text-good">✓ Ready to submit</p>
        <p class="mt-1 text-[14px] text-ink">Download manifest.yaml from step 2 and keep it with the structures file. Uploads open on this page with protocol v2.</p></div>`
  }
    <ul class="mt-3 space-y-1.5 text-[14px]">${items
      .sort((a, b) => order[a.level] - order[b.level])
      .map((i) => `<li class="flex gap-2.5"><span class="w-4 shrink-0 text-center font-bold ${icon[i.level][1]}" aria-label="${i.level}">${icon[i.level][0]}</span><span>${esc(i.text)}</span></li>`)
      .join("")}</ul>`;
  return bad;
}

function renderSubmit() {
  const ctl = "mt-1 w-full rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 text-[14px] font-normal text-ink outline-none placeholder:text-muted focus:border-brand aria-invalid:border-bad";
  const hint = (f) => (f.hint ? `<span class="mt-1 block text-[12px] font-normal text-muted">${esc(f.hint)}</span>` : "");
  const star = (f) => (f.required || f.when ? ' <span class="text-bad" aria-hidden="true">*</span>' : "");
  const control = (k, f) => {
    if (f.type === "enum") {
      const first = `<option value="">${f.required ? "Choose…" : "Not given"}</option>`;
      return `<select name="${k}" class="${ctl}">${first}${f.values.map((v) => `<option value="${v}">${esc(f.labels?.[v] ?? v)}</option>`).join("")}</select>`;
    }
    const type = { url: "url", email: "email", int: "number", number: "number" }[f.type] ?? "text";
    const extra = f.type === "int" ? ' min="1" step="1"' : "";
    return `<input name="${k}" type="${type}"${extra}${f.maxLength ? ` maxlength="${f.maxLength}"` : ""}${f.placeholder ? ` placeholder="${esc(f.placeholder)}"` : ""} class="${ctl}">`;
  };
  // A choice that is also a consent: each option says what it means, the first is the default.
  const choice = (k, f) =>
    `<div data-field class="text-[13px] font-semibold text-ink-2 sm:col-span-2">${f.label === f.group ? "" : `${esc(f.label)}${star(f)}`}<div class="mt-1 grid gap-2 sm:grid-cols-2">${f.values
      .map(
        (v, i) => `<label class="flex cursor-pointer items-start gap-2.5 rounded-lg border border-line-2 p-3 font-normal has-[:checked]:border-brand has-[:checked]:bg-brand-soft"><input type="radio" name="${k}" value="${v}"${i ? "" : " checked"} class="mt-1 shrink-0 accent-brand"><span><span class="font-semibold text-ink">${esc(f.choices[v][0])}</span><br><span class="text-[13px] text-ink-2">${esc(f.choices[v][1])}</span>${f.choices[v][2] ? `<span class="mt-2 block text-[12px] font-semibold text-brand-ink">Marked ${esc(f.choices[v][2])}</span>` : ""}</span></label>`,
      )
      .join("")}</div></div>`;
  const wide = ["family_note", "post_training_note", "recipe_url", "rejection_filter", "training_set_note"];
  const field = (k, f) =>
    f.choices
      ? choice(k, f)
      : f.type === "bool"
      ? `<label data-field class="flex cursor-pointer items-start gap-2.5 text-[14px] text-ink sm:col-span-2"><input type="checkbox" name="${k}" class="mt-1 size-4 shrink-0 accent-brand"><span>${esc(f.label)}${star(f)}${hint(f)}</span></label>`
      : `<label data-field class="block text-[13px] font-semibold text-ink-2${wide.includes(k) ? " sm:col-span-2" : ""}">${esc(f.label)}${star(f)}${control(k, f)}${hint(f)}</label>`;
  // What the linked script must do, shown under the Route choice while it is script.
  const RECIPE = `<div id="recipe-note" class="mt-3 rounded-xl bg-raised p-4 text-[13px] text-ink-2">
        <p>The script is either a Dockerfile, or <code>setup.sh</code> and <code>generate.sh</code> for a Linux machine with one GPU. <code>setup.sh</code> installs the environment and downloads the weights. <code>generate.sh</code> takes the number of attempts, the seed and the batch size, and writes <code>structures.csv</code> without network access. A Dockerfile performs the same steps in its build and its run command. Any rejection filter is applied inside the script.</p>
        <pre class="mt-3 overflow-x-auto rounded-lg border border-line bg-surface px-3 py-2 font-mono text-[13px] text-ink">generate --n ${PROTOCOL_N} --seed 0 --batch-size 256 --out structures.csv</pre>
      </div>`;
  // Marks that can sit next to any of the three in MARKS.
  const EXTRA_MARKS = [
    ["✂️", "Filtered", "Generated structures were discarded before submission, and the run is then shown greyed and unranked."],
    ["⚛️", "MLIP in the loop", "The model calls an MLIP or DFT during generation, and the run is then ranked on relaxed scores but not on raw scores."],
  ];
  const fieldsets = FIELD_GROUPS.map(
    ([g, note]) => `<fieldset class="min-w-0 border-t border-line pt-5 first:border-0 first:pt-0">
      <legend class="font-display text-[15px] font-semibold">${g}</legend>${note ? `<p class="text-[13px] text-muted">${note}</p>` : ""}
      <div class="mt-3 grid gap-x-4 gap-y-3.5 sm:grid-cols-2">${Object.entries(FIELDS)
        .filter(([, f]) => f.group === g)
        .map(([k, f]) => field(k, f))
        .join("")}</div>${g === "Route" ? RECIPE : ""}</fieldset>`,
  ).join("");
  const btn = "rounded-lg border border-line-2 px-3 py-1 text-[13px] font-semibold hover:border-brand";
  const STEPS = [
    ["Generate", `${int(PROTOCOL_N)} raw attempts in one file`],
    ["Describe the run", ""],
    ["Check your files", "Not checked yet"],
  ];
  const badge = (i) => `<span data-step-badge="${i}" class="grid size-7 shrink-0 place-items-center rounded-full bg-brand text-[13px] font-bold text-on-brand">${i + 1}</span>`;
  const step = (i, body) =>
    `<div id="step-${i + 1}" class="mt-5 scroll-mt-20">${card(`<h2 class="flex items-center gap-3 font-display text-xl font-semibold">${badge(i)}${STEPS[i][0]}</h2>${body}`)}</div>`;

  app.innerHTML = `
  <section class="max-w-3xl pt-8 sm:pt-12">
    <p class="text-[15px] font-semibold text-brand-ink">Submit</p>
    <h1 class="mt-2 font-display text-3xl font-bold tracking-tight sm:text-4xl">Submit a model</h1>
    <p class="mt-3 text-[16px] text-ink-2">A submission consists of the ${int(PROTOCOL_N)} raw attempts generated by the model and a manifest that describes the run. This page writes the manifest and checks both files in the browser. No file is uploaded.</p>
    <p class="mt-3 inline-block rounded-lg bg-warn-bg px-3 py-1.5 text-[14px] font-semibold text-warn-ink">Uploads are not open yet: they open here with protocol v2.</p>
  </section>

  <div class="mt-6">${card(`<div class="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1"><h2 class="font-display text-xl font-semibold">How runs are marked</h2><p class="text-[13px] text-muted">All routes are scored on the same ${int(PROTOCOL_N)} raw attempts. The marks indicate how much of the run can be checked and how it was generated.</p></div>
    <div class="mt-4 grid gap-3 sm:grid-cols-3">${Object.values(MARKS).map(([m, title, text]) => `<div class="rounded-xl bg-raised p-4"><p class="flex items-center gap-2 font-display text-[15px] font-semibold"><span class="text-[20px] leading-none" aria-hidden="true">${m}</span>${title}</p><p class="mt-1.5 text-[13px] text-ink-2">${text}</p></div>`).join("")}</div>
    <div class="mt-3 grid gap-3 sm:grid-cols-2">${EXTRA_MARKS.map(([m, title, text]) => `<p class="flex gap-2.5 rounded-xl border border-line px-4 py-3 text-[13px] text-ink-2"><span class="text-[16px] leading-tight" aria-hidden="true">${m}</span><span><span class="font-semibold text-ink">${title}.</span> ${text}</span></p>`).join("")}</div>`)}</div>

  <ol class="mt-6 grid gap-2 sm:grid-cols-3">${STEPS.map(
    ([title, sub], i) => `<li><button type="button" data-goto="${i + 1}" class="flex w-full items-center gap-3 rounded-xl border border-line bg-surface px-4 py-3 text-left hover:border-brand">${badge(i)}
      <span class="min-w-0"><span class="block font-display text-[15px] font-semibold">${title}</span><span data-step-status="${i}" class="block truncate text-[13px] text-muted">${sub}</span></span></button></li>`,
  ).join("")}</ol>

  ${step(
    0,
    `<ul class="mt-4 space-y-3 text-[14px] text-ink-2">
        <li><strong class="text-ink">Every attempt, as generated.</strong> No MLIP or DFT relaxation, no deduplication, no filtering (if a rejection filter is used, specify it in step 2). The benchmark relaxes every structure with ORB, MACE and UMA.</li>
        <li><strong class="text-ink">Failures stay in.</strong> An attempt that produced nothing, or something that does not parse, is an empty cell or an empty <code>.cif</code>. It counts as a failed attempt.</li>
        <li><strong class="text-ink">Exactly ${int(PROTOCOL_N)} rows.</strong> A file with fewer is scored out of ${int(PROTOCOL_N)}, so the missing rows count as failed attempts. A file with more is rejected.</li>
        <li><strong class="text-ink">One file</strong>, one of:
          <ul class="mt-1 list-disc space-y-0.5 pl-5">
            <li><code class="text-ink">structures.csv</code>: a <code>structure</code> column holding one pymatgen <code>Structure.as_dict()</code> as JSON per row, and an optional <code>id</code> column;</li>
            <li><code class="text-ink">structures.csv.gz</code>: the same, gzipped;</li>
            <li><code class="text-ink">structures.zip</code>: only <code>.cif</code> files, one structure each.</li>
          </ul></li>
      </ul>`,
  )}

  ${step(
    1,
    `<p class="mt-1 text-[14px] text-ink-2">Fill in the form; <code>manifest.yaml</code> is written as you type. <span class="text-bad">*</span> marks a required field.</p>
    <div class="mt-5 grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_24rem]">
      <form id="manifest-form" class="min-w-0 space-y-6" novalidate>${fieldsets}</form>
      <aside class="space-y-4 lg:sticky lg:top-20">
        <div id="form-status" class="rounded-xl border border-line p-4" aria-live="polite"></div>
        <div class="rounded-xl border border-line p-4">
          <div class="flex items-center justify-between gap-2"><h3 class="font-mono text-[14px] font-semibold">manifest.yaml</h3>
            <span class="flex gap-2"><button type="button" id="copy-manifest" class="${btn}">Copy</button><button type="button" id="save-manifest" class="${btn}">Download</button></span></div>
          <pre id="manifest-out" class="mt-3 max-h-[22rem] overflow-auto rounded-lg bg-raised p-3 font-mono text-[12px] leading-relaxed text-ink"></pre>
        </div>
      </aside>
    </div>`,
  )}

  ${step(
    2,
    `<p class="mt-1 text-[14px] text-ink-2">Choose the structures file.</p>
    <label id="drop" class="mt-4 flex cursor-pointer flex-col items-center justify-center gap-1 rounded-xl border-2 border-dashed border-line-2 px-4 py-8 text-center text-[14px] text-ink-2 hover:border-brand">
      <span class="font-semibold text-ink">Drop the structures file here or choose it</span>
      <span class="text-[13px] text-muted">structures.csv, structures.csv.gz or structures.zip · read in this browser only</span>
      <input id="files" type="file" accept=".csv,.gz,.zip" class="sr-only">
    </label>
    <div id="check-out" class="mt-4" aria-live="polite"></div>`,
  )}`;

  const form = $("#manifest-form");
  const stepStatus = (i, html, done) => {
    $(`[data-step-status="${i}"]`).innerHTML = html;
    for (const b of $$(`[data-step-badge="${i}"]`)) {
      b.textContent = done ? "✓" : i + 1;
      for (const c of ["bg-good/15", "text-good"]) b.classList.toggle(c, !!done);
      for (const c of ["bg-brand", "text-on-brand"]) b.classList.toggle(c, !done);
    }
  };
  let files = null;
  const check = (chosen) => {
    files = chosen;
    stepStatus(2, "Checking…");
    runCheck(files, manifest).then((bad) => bad != null && stepStatus(2, bad ? `<span class="text-bad">${plural(bad, "problem", "problems")} to fix</span>` : "Ready to submit", !bad));
  };
  const name = (k) => esc(FIELDS[k]?.short ?? FIELDS[k]?.label ?? k);
  let yamlText;
  let manifest;
  const update = () => {
    const m = formManifest(form);
    manifest = m;
    $("#recipe-note").hidden = m.route !== "script";
    yamlText = () => manifestYaml(m);
    $("#manifest-out").textContent = yamlText();
    const items = [];
    checkManifest(m, (level, text, key) => items.push({ level, text, key }));
    const bad = items.filter((i) => i.level === "bad");
    // Missing fields are listed by name; a wrong value also gets a red border.
    const missing = bad.filter((i) => i.key && (m[i.key] == null || FIELDS[i.key].mustBeTrue));
    const wrong = bad.filter((i) => !missing.includes(i));
    for (const el of form.querySelectorAll("[aria-invalid]")) el.removeAttribute("aria-invalid");
    for (const i of wrong) if (i.key && FIELDS[i.key].type !== "bool") form.elements[i.key]?.setAttribute?.("aria-invalid", "true");
    const go = (k, label) => `<button type="button" data-focus="${k}" class="rounded-md border border-line-2 px-2 py-0.5 text-[13px] hover:border-brand">${label}</button>`;
    $("#form-status").innerHTML = `${
      bad.length
        ? `<p class="font-display text-[15px] font-semibold">${plural(bad.length, "field", "fields")} to go</p>`
        : `<p class="font-display text-[15px] font-semibold text-good">✓ Manifest complete</p><p class="mt-0.5 text-[13px] text-ink-2">Download it, then check your files in step 3.</p>`
    }
      ${missing.length ? `<div class="mt-2 flex flex-wrap gap-1.5">${missing.map((i) => go(i.key, name(i.key))).join("")}</div>` : ""}
      ${wrong.length ? `<ul class="mt-2 space-y-1 text-[13px]">${wrong.map((i) => `<li class="text-bad">✕ ${i.key ? `${go(i.key, name(i.key))} ` : ""}<span class="text-ink-2">${esc(i.text)}</span></li>`).join("")}</ul>` : ""}
      ${items
        .filter((i) => i.level === "warn")
        .map((i) => `<p class="mt-2 flex gap-2 text-[13px] text-ink-2"><span class="font-bold text-warn-ink">!</span><span>${esc(i.text)}</span></p>`)
        .join("")}`;
    stepStatus(1, bad.length ? `${plural(bad.length, "field", "fields")} to go` : "Manifest complete", !bad.length);
  };
  form.addEventListener("input", update);
  // A check is redone when the form changes.
  form.addEventListener("change", () => (update(), files && check(files)));
  update();
  $("#form-status").addEventListener("click", (e) => {
    const k = e.target.closest("[data-focus]")?.dataset.focus;
    const el = k && form.elements[k];
    if (!el) return;
    (el.focus ? el : el[0]).focus({ preventScroll: true });
    (el.closest?.("[data-field]") ?? el[0]).scrollIntoView({ behavior: "smooth", block: "center" });
  });
  for (const b of $$("[data-goto]")) b.addEventListener("click", () => $(`#step-${b.dataset.goto}`).scrollIntoView({ behavior: "smooth" }));
  copyOnClick($("#copy-manifest"), () => yamlText());
  $("#save-manifest").addEventListener("click", () => {
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([yamlText()], { type: "text/yaml" })), download: "manifest.yaml" });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("#files").addEventListener("change", (e) => {
    if (e.target.files.length) check([...e.target.files]);
    e.target.value = "";
  });
  const drop = $("#drop");
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("border-brand");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("border-brand"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("border-brand");
    if (e.dataTransfer.files.length) check([...e.dataTransfer.files]);
  });
}

// ---------- about page ----------

const BIBTEX = String.raw`@article{betala2025lemat,
  title   = {LeMat-GenBench: A Unified Evaluation Framework for Crystal Generative Models},
  author  = {Betala, Siddharth and Gleason, Samuel P. and Ramlaoui, Ali and Xu, Andy and
             Channing, Georgia and Levy, Daniel and Fourrier, Cl{\'e}mentine and Kazeev, Nikita and
             Joshi, Chaitanya K. and Kaba, S{\'e}kou-Oumar and Therrien, F{\'e}lix and
             Hernandez-Garcia, Alex and Mercado, Roc{\'\i}o and Krishnan, N. M. Anoop and
             Duval, Alexandre},
  journal = {arXiv preprint arXiv:2512.04562},
  year    = {2025}
}`;

// A Copy button that briefly says whether the text reached the clipboard.
function copyOnClick(button, text) {
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(text());
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy failed";
    }
    setTimeout(() => (button.textContent = "Copy"), 1500);
  });
}

function renderAbout() {
  const s = D.score;
  const paper = "https://arxiv.org/abs/2512.04562";
  const leaderboard = "https://huggingface.co/spaces/LeMaterial/LeMat-GenBench";
  app.innerHTML = `
  <article class="max-w-3xl pt-8 sm:pt-12">
    <p class="text-[15px] font-semibold text-brand-ink">About</p>
    <h1 class="mt-2 font-display text-3xl font-bold tracking-tight sm:text-4xl">What LeMat-GenBench measures</h1>
    <div class="mt-4 space-y-4 text-[15px] text-ink-2">
      <p>LeMat-GenBench is a benchmark for generative models of inorganic crystals, by <a href="https://lematerial.org">LeMaterial</a>. It asks how many generated structures are <strong class="text-ink">stable, unique and novel</strong>, and reports the energies, distribution distances, diversity and supply risk of the whole set. It is described in the <a href="${paper}" class="inline-flex items-center gap-1.5">${linkIcon(paper)}LeMat-GenBench paper</a> (spotlight at the <a href="https://openreview.net/forum?id=ZfPGcTfDWn">NeurIPS 2025 AI4Mat workshop</a>); the code is on <a href="https://github.com/LeMaterial/lemat-genbench" class="inline-flex items-center gap-1.5">${GITHUB_ICON}GitHub</a>.</p>
      <p>This board is the revamp of the <a href="${leaderboard}" class="inline-flex items-center gap-1.5">${linkIcon(leaderboard)}current leaderboard</a>: the same metrics and ranking, its runs under protocol v1 and new runs under protocol v2, with the provenance and family of each model, views by metric family, model pages, comparisons and a new submission protocol with raw structures only. New metrics and a provisional composite score are shown behind the Experimental switch.</p>
    </div>

    <h2 class="mt-10 font-display text-xl font-semibold">Ranking</h2>
    <div class="mt-3 space-y-3 text-[15px] text-ink-2">
      <p>Overview and Discovery rank by <strong class="text-ink">SUN + mSUN</strong>, the share of all submitted structures that are stable or metastable, unique and novel. Its 95% interval is binomial,</p>
      ${tex(String.raw`p \pm 1.96\sqrt{\frac{p\,(1-p)}{n}},`, true)}
      <p>and a row is marked ≈ when it is within the 95% interval of its difference from the row ranked above: ${tex(String.raw`|p_1 - p_2| < 1.96\sqrt{\mathrm{SE}_1^2 + \mathrm{SE}_2^2}`)}.</p>
      <p>Rank by, above the table, offers other orders. <strong class="text-ink">SUN only</strong> counts the stable structures alone. The overall score, described below, is hand-made and carries the flask mark.</p>
      <p>The radar draws the top five models, or the rows you pick. Every axis has a fixed scale with the better end outside, so a model's shape does not change with the models next to it.</p>
      <p>Ranks are counted among the rows the training set, family and switches keep, so hiding RL-tuned runs gives a ranking of the others. Search does not change ranks. Baselines are shown for reference and never ranked.</p>
    </div>

    <h2 class="mt-10 font-display text-xl font-semibold">Provenance</h2>
    <div class="mt-3 space-y-3 text-[15px] text-ink-2">
      <p>Protocol v2 runs carry one of three marks, from how the structures reached LeMat-GenBench.</p>
      <dl class="space-y-2">${Object.values(MARKS).map(([m, title, text]) => `<div><dt class="font-semibold text-ink">${m} ${title}</dt><dd>${text}</dd></div>`).join("")}</dl>
      <p>Protocol v1 runs keep the tiers they had on the current leaderboard. Each run has a provenance tier, from who generated the structures and what is public:</p>
      <dl class="space-y-2">${["reproduced", "open", "paper", "samples"].map((t) => `<div><dt class="font-semibold text-ink">${TIERS[t][0]}</dt><dd>${TIERS[t][1]}</dd></div>`).join("")}</dl>
      <p>Code without a paper or checkpoint does not lift a run out of “samples only”: the samples cannot be regenerated without retraining. Samples-only runs are hidden by default and shown with the “Samples-only runs” switch. A model with a public checkpoint can ask LeMat-GenBench to sample it, from the “Reproduce this run” box on its page; the result is then marked as sampled by LeMat-GenBench.</p>
      <p>Protocol v1 runs were submitted before the protocol recorded who sampled them. Most protocol v2 runs were sampled by LeMat-GenBench itself; each model page says how its structures were made. Paper, code and checkpoint links were curated from public sources.</p>
    </div>

    <h2 class="mt-10 font-display text-xl font-semibold">Family and post-training</h2>
    <dl class="mt-3 space-y-2 text-[15px] text-ink-2">${KINDS.filter((k) => k !== "unknown")
      .map((k) => `<div><dt class="font-semibold text-ink">${KIND_LABEL[k]}</dt><dd>${KIND_TIP[k]}</dd></div>`)
      .join("")}</dl>
    <p class="mt-3 text-[15px] text-ink-2">Models tuned with a reward after pretraining (PPO, GRPO, DPO on rewards) optimise the very quantities the benchmark measures. They carry an <span class="${chipCls} border-warn-ink/40 bg-warn-bg text-warn-ink">RL</span> chip with the method in its tooltip, and the RL-tuned switch removes them from the ranking.</p>

    <h2 class="mt-10 font-display text-xl font-semibold">Protocols</h2>
    <div class="mt-3 space-y-3 text-[15px] text-ink-2">
      <p>Each protocol is ranked on its own: the v2 | v1 switch at the top of the page picks one, v2 by default. A model with runs under both links one from the other on its page.</p>
      <p><strong class="text-ink">Protocol v1</strong>, the runs of the current leaderboard: ${int(D.protocols.v1)} structures, submitted raw or pre-relaxed.</p>
      <p><strong class="text-ink">Protocol v2</strong>: ${int(D.protocols.v2)} raw attempts, failures counted. Nothing is relaxed, filtered or deduplicated before submission, apart from a disclosed rejection filter; the benchmark relaxes every structure with ORB, MACE and UMA. Submissions disclose rejection sampling, sampling settings and compute. A row with another count than its protocol asks for shows that count next to its name.</p>
      ${D.protocol_caveats?.v2 ? `<p>${esc(D.protocol_caveats.v2)}</p>` : ""}
    </div>

    <h2 class="mt-10 font-display text-xl font-semibold">Structures are anonymous by default</h2>
    <p class="mt-3 text-[15px] text-ink-2">Submitted structures are used for scoring and audit only, unless the submitter agrees to show them. They then appear under the model's name in the leaderboard's structure viewer, with the outcome of each attempt. Aggregate results and the run record are always public.</p>

    <h2 class="mt-10 flex items-center gap-2 font-display text-xl font-semibold">${FLASK} Experimental metrics</h2>
    <div class="mt-3 space-y-3 text-[15px] text-ink-2">
      <p>The Experimental switch at the top of every page shows numbers that are not agreed benchmark results: the provisional score below, its quality grades, and new metrics as their data lands. Each carries the flask mark in its header and tooltip.</p>
    </div>
    <div class="mt-3 overflow-x-auto"><table class="w-full min-w-[30rem] text-[14px]">
      <thead><tr class="text-left text-[12px] text-muted"><th class="pb-1.5 pr-4 font-semibold">Metric</th><th class="pb-1.5 font-semibold">Status</th></tr></thead>
      <tbody>${[
        ["Provisional score v" + D.score.version + " and quality grades", "on this board, under Experimental or Rank by"],
        ["Space-group Jensen–Shannon distance to LeMat-Bulk", "computed today inside the averaged distance; reported on its own in v2 results"],
        ["Space-group retention after relaxation", "v2: the share of structures whose space group survives relaxation by each energy model"],
        ["Relaxed view of validity, uniqueness, novelty, distribution and diversity", "v2: the same metrics on the relaxed structures"],
        ["Looks pre-relaxed", "v2: the median largest force on the submitted structures is below 0.35 eV/Å for all three energy models; flagged for review"],
        ["Disagreement between energy models per structure", "later"],
        ["DFT check of a sample of SUN structures", "later"],
      ]
        .map(([m, st]) => `<tr class="border-t border-line align-top"><td class="py-2 pr-4 text-ink">${m}</td><td class="py-2 text-ink-2">${st}</td></tr>`)
        .join("")}</tbody></table></div>

    <h2 class="mt-10 font-display text-xl font-semibold">How each structure is evaluated</h2>
    <dl class="mt-3 space-y-3 text-[15px] text-ink-2">
      ${[
        ["Validity", "Charge neutrality from oxidation-state and bond-valence analysis, minimum interatomic distances from atomic radii, and physical plausibility: density, lattice parameters, file format and symmetry."],
        ["Uniqueness and novelty", "BAWL structure fingerprints compare each structure with the others in the set and with about 5 million known materials in LeMat-Bulk."],
        ["Stability", "Three machine-learned energy models, ORB, MACE and UMA, relax each structure and give its energy above a convex hull built from LeMat-Bulk with the same model. The ensemble mean decides: stable at ≤ 0 eV/atom, metastable at ≤ 0.1 eV/atom."],
        ["SUN and mSUN", "Stable, unique and novel structures; metastable ones (0 < E ≤ 0.1 eV/atom) that are unique and novel count as mSUN."],
        ["Distribution", "Jensen–Shannon distance on categorical properties, maximum mean discrepancy on volume and density against a 15,000-structure reference sample, and Fréchet distance between energy-model embeddings."],
        ["Diversity", "Coverage of elements and space groups, a Vendi score of the number of sites per cell, and the entropy of physical size."],
        ["Supply risk", "Herfindahl–Hirschman index of the countries producing the elements and holding their reserves, on a 0–10 scale."],
      ]
        .map(([k, v]) => `<div><dt class="font-semibold text-ink">${k}</dt><dd>${v}</dd></div>`)
        .join("")}
    </dl>

    <h2 class="mt-10 flex flex-wrap items-center gap-2 font-display text-xl font-semibold">${FLASK} How the score is computed <span class="text-[14px] font-normal text-muted">v${s.version}, provisional, experimental</span></h2>
    <div class="mt-3 space-y-3 text-[15px] text-ink-2">
      <p>The <strong class="text-ink">yield</strong> gives ${s.points.sun} points per SUN structure and ${s.points.msun} per mSUN structure, averaged over all ${tex("n")} submitted structures and multiplied by ten, so it reads as percent:</p>
      ${tex(String.raw`Y = 100\,\frac{N_{\mathrm{SUN}} + \tfrac12 N_{\mathrm{mSUN}}}{n}`, true)}
      <p>The <strong class="text-ink">quality</strong> ${tex("Q")} is a weighted mean of four family grades, each a weighted mean of metric grades ${tex(String.raw`g_m \in [0, 1]`)}:</p>
      ${tex(String.raw`Q = \sum_f w_f\, G_f, \qquad G_f = \sum_{m \in f} v_m\, g_m`, true)}
      <p>The score keeps half of the yield whatever the quality and scales the other half by it, with ${tex(String.raw`\lambda = ${s.lambda}`)}:</p>
      ${tex(String.raw`T = Y\,\bigl(1 - \lambda + \lambda Q\bigr)`, true)}
      <p>Metric grades use fixed anchors, so a model's score does not change when other models are added. Lower-is-better metrics use ${tex(String.raw`g = 1/(1 + \max(x, 0)/h)`)}, which is 1 at zero and ½ at the anchor ${tex("h")}; diversity uses ${tex(String.raw`g = \min(1, x/a)`)}; supply risk uses ${tex(String.raw`g = \max(0, 1 - x/10)`)}. A missing metric grades 0.</p>
    </div>
    <div class="mt-4 overflow-x-auto"><table class="w-full min-w-[30rem] text-[14px]">
      <thead><tr class="text-left text-[12px] text-muted"><th class="pb-1.5 pr-4 font-semibold">Family</th><th class="pb-1.5 pr-4 text-right font-semibold">${tex("w_f")}</th><th class="pb-1.5 pr-4 font-semibold">Metric</th><th class="pb-1.5 pr-4 text-right font-semibold">${tex("v_m")}</th><th class="pb-1.5 font-semibold">Grade</th></tr></thead>
      <tbody>${s.families
        .map((f) =>
          f.metrics
            .map(
              (m, i) => `<tr class="${i ? "" : "border-t border-line"}">
              <td class="py-1.5 pr-4">${i ? "" : `<span class="mr-2 inline-block size-2.5 rounded-sm align-middle" style="background:${famColor(f.id)}"></span>${f.label}`}</td>
              <td class="num py-1.5 pr-4 text-right">${i ? "" : nf(f.weight, 2)}</td>
              <td class="py-1.5 pr-4">${esc(COL[m.key].label)} <span class="text-muted">${esc(COL[m.key].unit)} ${arrow(COL[m.key].dir)}</span></td>
              <td class="num py-1.5 pr-4 text-right">${nf(m.weight, 2)}</td>
              <td class="py-1.5 text-ink-2">${TRANSFORM[m.transform](m.anchor)}</td></tr>`,
            )
            .join(""),
        )
        .join("")}</tbody></table></div>

    <h2 class="mt-10 flex items-center gap-2 font-display text-xl font-semibold">${FLASK} The score's interval</h2>
    <div class="mt-3 space-y-3 text-[15px] text-ink-2">
      <p>Each structure earns 100, 50 or 0 points, and the yield is their mean, so its standard error follows from the SUN and mSUN shares ${tex(String.raw`p_{\mathrm{SUN}}`)} and ${tex(String.raw`p_{\mathrm{mSUN}}`)}. The quality is treated as fixed:</p>
      ${tex(String.raw`\mathrm{SE}(Y) = \sqrt{\frac{10^4\, p_{\mathrm{SUN}} + 2500\, p_{\mathrm{mSUN}} - Y^2}{n}}, \qquad \mathrm{SE}(T) = (1 - \lambda + \lambda Q)\,\mathrm{SE}(Y)`, true)}
      <p>The board shows ${tex(String.raw`\pm 1.96\,\mathrm{SE}(T)`)}. Under Experimental the board ranks by the score, and two rows are marked ≈ when ${tex(String.raw`|T_1 - T_2| < 1.96\sqrt{\mathrm{SE}_1^2 + \mathrm{SE}_2^2}`)}.</p>
    </div>

    <h2 class="mt-10 font-display text-xl font-semibold">Columns</h2>
    <p class="mt-2 text-[15px] text-ink-2">↑ higher is better, ↓ lower is better. Columns without an arrow have no better direction and are read with the others.</p>
    ${D.groups
      .map((g) => {
        const cols = D.columns.filter((c) => c.group === g.id);
        return cols.length
          ? `<h3 class="mt-6 font-display text-[15px] font-semibold">${g.label}</h3><p class="text-[14px] text-muted">${esc(g.description)}</p>
             <dl class="mt-2 divide-y divide-line border-y border-line text-[14px]">${cols
               .map(
                 (c) => `<div class="grid gap-1 py-2 sm:grid-cols-[12rem_1fr] sm:gap-4"><dt class="font-semibold">${c.experimental ? `${FLASK} ` : ""}${esc(c.label)} <span class="font-normal text-muted">${esc(c.unit)} ${arrow(c.dir)}</span></dt><dd class="text-ink-2">${esc(c.def)}</dd></div>`,
               )
               .join("")}</dl>`
          : "";
      })
      .join("")}

    <div class="mt-10 flex items-center justify-between gap-3"><h2 class="font-display text-xl font-semibold">How to cite</h2>
      <button type="button" id="copy-bibtex" class="rounded-lg border border-line-2 px-3 py-1 text-[13px] font-semibold hover:border-brand">Copy</button></div>
    <p class="mt-2 text-[15px] text-ink-2">If you use LeMat-GenBench or this leaderboard, please cite <a href="${paper}" class="inline-flex items-center gap-1.5">${linkIcon(paper)}the paper</a>:</p>
    <pre class="mt-3 overflow-x-auto rounded-lg bg-raised p-4 font-mono text-[13px] leading-relaxed text-ink">${esc(BIBTEX)}</pre>
  </article>`;
  copyOnClick($("#copy-bibtex"), () => BIBTEX);
  typeset();
}

function notFound() {
  app.innerHTML = `<div class="py-24 text-center"><h1 class="font-display text-2xl font-semibold">Page not found</h1><p class="mt-2"><a href="#/">Back to the leaderboard</a></p></div>`;
}

// ---------- structure viewer ----------

// One page per public v2 run: every attempt and its outcome, with filters, sorting and the
// selected attempt kept in the hash. Data: data/structures/<id>.json.gz, atoms in <id>.geo.json.gz,
// relaxed cells in <id>.geo-<model>.json.gz.
const fetched = {};
const getJson = (url) =>
  (fetched[url] ??= fetch(url)
    .then(async (res) => {
      if (!res.ok) throw new Error(`${res.status} ${url}`);
      // Per-run files are gzipped. A server that sends them with Content-Encoding has already
      // inflated them, so check the gzip magic bytes rather than the name.
      const bytes = new Uint8Array(await res.arrayBuffer());
      if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(bytes));
      return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
    })
    .catch((e) => {
      delete fetched[url];
      throw e;
    }));

const OUTCOMES = [
  ["valid", "Valid", "Passes every validity check: the charges balance, no atoms are too close and the cell is plausible."],
  ["unique", "Unique", "No other attempt in this run is the same structure."],
  ["novel", "Novel", "Not in LeMat-Bulk, about 5 million known materials."],
  ["stable", "Stable", "Energy above hull ≤ 0 eV/atom, averaged over the three energy models."],
  ["metastable", "Metastable", "Energy above hull between 0 and 0.1 eV/atom."],
  ["sun", "SUN", "Stable, unique and novel. These make up the board's SUN."],
  ["msun", "mSUN", "Metastable, unique and novel. These make up the board's mSUN."],
  ["failed", "Failed", "Not scored: unreadable, not valid, or no energy from the models."],
];
// Toggles in one group are alternatives (SUN or mSUN). A row must match every group.
const OUTCOME_GROUP = { stable: "stability", metastable: "stability", sun: "sun", msun: "sun" };
const STATUS_TEXT = {
  parse_failed: ["unreadable", "Could not be read as a structure."],
  invalid: ["invalid", "Not valid."],
  preprocess_failed: ["dropped", "Valid, but dropped before the energy step."],
  model_failed: ["no energy", "Valid, but fewer than two of the three energy models returned an energy."],
};
const CHECKS = [
  ["charge_neutral", "Charges balance", "charge", "the charges do not balance"],
  ["min_distance_ok", "No atoms too close", "distance", "some atoms are too close"],
  ["plausible", "Plausible cell", "cell", "the cell is not plausible"],
];
const listText = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}` : xs[0] ?? "");
const SV_COLS = [
  ["i", "#", "Attempt number in the submission, from 0.", 1],
  ["formula", "Formula", "Reduced formula.", 1],
  ["n_sites", "Sites", "Atoms in the cell.", 1],
  ["space_group", "Space group", "Space group of the submitted structure at a 0.1 Å tolerance, as in the distribution metrics.", 1],
  ["ehull", "E above hull", "Energy above the LeMat-Bulk convex hull in eV/atom, the mean of three energy models (ORB, MACE, UMA). ± is their spread.", 1],
  ["outcome", "Outcome", "V valid, U unique, N novel, then S stable or mS metastable. Filled marks count towards SUN or mSUN. Outlined marks passed. Faded marks did not pass.", -1],
];
// Relaxed scores leave room in the outcome column for one dot per energy model.
const svGrid = "grid grid-cols-[minmax(0,1fr)_3.75rem_var(--outcome-width)] items-center gap-x-2 px-3 sm:grid-cols-[2.5rem_minmax(0,1fr)_2.75rem_5rem_5.75rem_var(--outcome-width)] lg:grid-cols-[3rem_minmax(0,3fr)_minmax(3rem,.75fr)_minmax(5rem,1fr)_minmax(6rem,1.25fr)_var(--outcome-width)]";
const ROW_H = 36;
const SV = { id: null, pick: new Set(), data: null, C: null, relaxed: false, geo: null, order: [], pos: null, sel: null, view: null, bonds: true, repeat: 1, geom: "raw", hull: "orb", active: false };
const svToggle = (on) => `rounded-md border px-2 py-0.5 text-[12px] font-semibold backdrop-blur ${on ? "border-brand bg-brand-soft/90 text-brand-ink" : "border-line-2 bg-surface/80 text-ink-2 hover:border-brand"}`;

// Protocol v2 runs carry each energy model's verdict on its own relaxed cell (r_<flag>_<model>). With
// relaxed scores, which the board uses unless the Raw switch is on, an outcome is the share of the three
// models that give it (0, 1/3, 2/3 or 1), so the chips add up to the board's relaxed counts, and the energy
// above hull is the mean of the relaxed energies. Raw scores, or a run without the columns, keep the
// submitted structures' outcome as 0 or 1.
const SV_MODELS = ["orb", "mace", "uma"];
function svColumns(d) {
  const C = d.columns;
  if (S.relax === false || !C.r_sun_orb) return C;
  const R = { ...C };
  for (const k of ["valid", "unique", "novel", "stable", "metastable", "sun", "msun"]) R[k] = C.status.map((_, i) => SV_MODELS.reduce((s, m) => s + C[`r_${k}_${m}`][i], 0) / 3);
  const vals = (k, i) => SV_MODELS.map((m) => C[`r_${k}_${m}`][i]).filter((x) => x != null);
  const avg = (xs) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : null);
  R.ehull = C.status.map((_, i) => avg(vals("ehull", i)));
  R.ehull_std = C.status.map((_, i) => {
    const xs = vals("ehull", i);
    return xs.length > 1 ? Math.sqrt(avg(xs.map((x) => (x - R.ehull[i]) ** 2))) : null;
  });
  R.formation = C.status.map((_, i) => avg(vals("formation", i)));
  return R;
}
// Each energy model's relaxed verdict on attempt i: "sun", "msun" or null.
const svModelVerdict = (m, i) => (SV.C[`r_sun_${m}`][i] ? "sun" : SV.C[`r_msun_${m}`][i] ? "msun" : null);
const SV_CREDIT_TIP =
  "Relaxed: ORB, MACE and UMA each relax the attempt and judge their own cell. The count is the mean of the three, as on the board, so an attempt two of them credit adds 2/3. Showing these lists every attempt at least one model credits.";

// SUN credit first, then mSUN credit, stability and the rest; the shares are 0 or 1 with raw scores.
const svRank = (C, failed, i) => {
  const v = (k) => C[k][i] ?? 0;
  return failed[i] ? 0 : 1 + 0.5 * (v("unique") > 0 && v("novel") > 0) + v("metastable") + 2 * v("stable") + 4 * v("msun") + 8 * v("sun");
};
const svValue = {
  i: (C, f, i) => i,
  formula: (C, f, i) => C.formula[i],
  n_sites: (C, f, i) => C.n_sites[i],
  space_group: (C, f, i) => C.space_group[i],
  ehull: (C, f, i) => C.ehull[i],
  outcome: svRank,
};

function svParse(query) {
  const p = new URLSearchParams(query || "");
  const num = (k) => (p.get(k) == null || p.get(k) === "" || !Number.isFinite(+p.get(k)) ? null : +p.get(k));
  const list = (k) => (p.get(k) || "").split(",").filter(Boolean);
  SV.f = {
    o: list("o").filter((k) => OUTCOMES.some(([o]) => o === k.replace(/^!/, ""))),
    q: p.get("q") || "",
    el: list("el").filter((e) => ELEMENT[e]),
    smin: num("smin"),
    smax: num("smax"),
    emin: num("emin"),
    emax: num("emax"),
  };
  SV.sort = { key: svValue[p.get("sort")] ? p.get("sort") : "i", dir: p.get("desc") ? -1 : 1 };
  SV.sel = num("at");
  SV.geom = ["orb", "mace", "uma"].includes(p.get("g")) ? p.get("g") : "raw";
}

function svHash() {
  const p = new URLSearchParams();
  const f = SV.f;
  if (f.o.length) p.set("o", f.o.join(","));
  if (f.q) p.set("q", f.q);
  if (f.el.length) p.set("el", f.el.join(","));
  for (const k of ["smin", "smax", "emin", "emax"]) if (f[k] != null) p.set(k, f[k]);
  if (SV.sort.key !== "i") p.set("sort", SV.sort.key);
  if (SV.sort.dir < 0) p.set("desc", 1);
  if (SV.sel != null) p.set("at", SV.sel);
  if (SV.geom !== "raw") p.set("g", SV.geom);
  if (S.relax === false) p.set("scores", "raw");
  const q = p.toString().replace(/%2C/g, ",").replace(/%21/g, "!");
  history.replaceState(null, "", `#/s/${SV.id}${q ? `?${q}` : ""}`);
}

function svApply() {
  const d = SV.data;
  const C = SV.C;
  const f = SV.f;
  // "!k" hides the attempts that have k.
  const groups = {};
  const not = [];
  for (const k of f.o) k[0] === "!" ? not.push(k.slice(1)) : (groups[OUTCOME_GROUP[k] ?? k] ??= []).push(k);
  const tests = Object.values(groups);
  const has = (k, i) => (k === "failed" ? d.failed[i] : C[k][i] > 0);
  const q = f.q.trim().toLowerCase();
  const inRange = (v, lo, hi) => (lo == null && hi == null) || (v != null && v >= (lo ?? -Infinity) && v <= (hi ?? Infinity));
  const order = [];
  for (let i = 0; i < d.n; i++) {
    if (!tests.every((keys) => keys.some((k) => has(k, i))) || not.some((k) => has(k, i))) continue;
    if (q && !(C.formula[i] || "").toLowerCase().includes(q)) continue;
    if (f.el.length && !f.el.every((e) => d.elements[i].has(e))) continue;
    if (!inRange(C.n_sites[i], f.smin, f.smax) || !inRange(C.ehull[i], f.emin, f.emax)) continue;
    order.push(i);
  }
  const get = svValue[SV.sort.key];
  const dir = SV.sort.dir;
  if (SV.sort.key !== "i" || dir < 0)
    order.sort((a, b) => {
      const x = get(C, d.failed, a);
      const y = get(C, d.failed, b);
      if (x == null || y == null) return x == null && y == null ? a - b : x == null ? 1 : -1;
      return (x < y ? -1 : x > y ? 1 : 0) * dir || a - b;
    });
  SV.order = order;
  SV.pos = new Int32Array(d.n).fill(-1);
  order.forEach((i, k) => (SV.pos[i] = k));
}

const svEhull = (v) => (v == null ? "—" : nf(v, 3));
const ehullCls = (v) => (v == null ? "text-muted" : v <= 0 ? "text-good font-semibold" : v <= 0.1 ? "text-brand-ink" : "");
const checkWords = (C, i) => CHECKS.filter(([k]) => C[k][i] === 0).map(([, , short]) => short);

// One dot per energy model, filled when that model's relaxed cell counts towards SUN or mSUN.
const svDot = (v) =>
  `<span class="size-2 rounded-full ${v ? "" : "border border-line-2"}"${v ? ` style="${v === "sun" ? "background:var(--f-yield)" : `${MSUN_FILL};box-shadow:inset 0 0 0 1.5px var(--f-yield)`}"` : ""}></span>`;

function svOutcome(i) {
  const d = SV.data;
  const C = SV.C;
  const status = d.statuses[C.status[i]];
  if (d.failed[i]) {
    const what = status === "invalid" ? checkWords(C, i).join(", ") : "";
    return `<span class="truncate text-[12px] font-semibold text-bad">${STATUS_TEXT[status]?.[0] ?? esc(status)}${what ? `<span class="font-normal"> · ${what}</span>` : ""}</span>`;
  }
  // With relaxed scores a slot is on when any model passes it, and the fill follows the larger credit.
  const fill = C.sun[i] > 0 && C.sun[i] >= C.msun[i] ? SUN_FILL + ";color:#fff" : C.msun[i] > 0 ? MSUN_FILL : null;
  const slot = (on, text) =>
    `<span class="grid h-5 w-[1.375rem] place-items-center rounded text-[10.5px] font-bold ${on ? (fill ? "" : "border border-brand/80 text-brand-ink") : "text-muted/50"}"${on && fill ? ` style="${fill}"` : ""}>${text}</span>`;
  const energy = C.stable[i] > 0 ? "S" : C.metastable[i] > 0 ? "mS" : "S";
  const dots = SV.relaxed
    ? `<span class="ml-1.5 flex items-center gap-0.5"${tipAttr(SV_MODELS.map((m) => `${GEOMETRY_LABEL[m]}: ${{ sun: "SUN", msun: "mSUN" }[svModelVerdict(m, i)] ?? "neither"}`).join("\n"))}>${SV_MODELS.map((m) => svDot(svModelVerdict(m, i))).join("")}</span>`
    : "";
  // SUN and mSUN take uniqueness among the stable (metastable) attempts, so a counted copy of a repeated structure passes.
  return `<span class="flex items-center gap-[3px]">${slot(C.valid[i] > 0, "V")}${slot(C.unique[i] > 0 || fill, "U")}${slot(C.novel[i] > 0, "N")}${slot(C.stable[i] > 0 || C.metastable[i] > 0, energy)}${dots}</span>`;
}

function svRow(i, top) {
  const C = SV.C;
  const sel = SV.sel === i;
  const std = C.ehull_std[i];
  const formula = C.formula[i] || "no formula";
  return `<div id="sv-attempt-${i}" data-i="${i}" role="option" aria-selected="${sel}" aria-posinset="${SV.pos[i] + 1}" aria-setsize="${SV.order.length}" aria-label="Attempt ${i}, ${esc(formula)}" tabindex="-1" class="${svGrid} absolute inset-x-0 h-9 cursor-pointer border-b border-line text-[14px] ${sel ? "bg-brand-soft" : "hover:bg-track/70"}" style="top:${top}px">
    <span class="num hidden text-muted sm:block">${i}</span>
    <span class="flex min-w-0 items-center gap-2"><button type="button" data-pick="${i}" aria-pressed="${SV.pick.has(i)}" aria-label="Select attempt ${i}" class="${svBox(SV.pick.has(i))}">${SV.pick.has(i) ? "✓" : ""}</button><span class="truncate font-semibold">${C.formula[i] ? formulaHtml(esc(C.formula[i])) : '<span class="font-normal text-muted">—</span>'}</span></span>
    <span class="num hidden text-right text-ink-2 sm:block">${C.n_sites[i] ?? "—"}</span>
    <span class="hidden truncate text-ink-2 sm:block">${C.space_group[i] ? sgHtml(C.space_group[i]) : "—"}</span>
    <span class="num whitespace-nowrap text-right ${ehullCls(C.ehull[i])}">${svEhull(C.ehull[i])}${std != null ? `<span class="hidden text-[12px] font-normal text-muted sm:inline"> ±${nf(std, 3)}</span>` : ""}</span>
    <span class="flex min-w-0 justify-end">${svOutcome(i)}</span>
  </div>`;
}

let svFrame = 0;
function svDraw() {
  svFrame = 0;
  const box = $("#sv-scroll");
  if (!box) return;
  const first = Math.max(0, Math.floor(box.scrollTop / ROW_H) - 10);
  const last = Math.min(SV.order.length, Math.ceil((box.scrollTop + box.clientHeight) / ROW_H) + 10);
  const rows = $("#sv-rows");
  rows.style.height = `${SV.order.length * ROW_H}px`;
  rows.innerHTML = SV.order.length
    ? SV.order
        .slice(first, last)
        .map((i, k) => svRow(i, (first + k) * ROW_H))
        .join("")
    : `<div class="px-4 py-12 text-center text-[14px] text-muted">No attempts match these filters. <button type="button" data-act="clear-filters" class="font-semibold text-brand-ink hover:underline">Clear the filters</button></div>`;
  const active = SV.sel == null ? null : rows.querySelector(`#sv-attempt-${SV.sel}`);
  if (active) box.setAttribute("aria-activedescendant", active.id);
  else box.removeAttribute("aria-activedescendant");
}

function svUpdate({ keepScroll = false } = {}) {
  svApply();
  const total = SV.data.n;
  const credited = SV.relaxed && SV.f.o.some((k) => k[0] !== "!" && k !== "failed");
  $("#sv-count").innerHTML = `<span${credited ? ` class="cursor-help underline decoration-dotted"${tipAttr("Credited by at least one model.")}` : ""}><strong class="num font-semibold text-ink">${int(SV.order.length)}</strong> of ${int(total)} shown</span>`;
  svPickBar();
  for (const b of $$("[data-o]")) {
    const k = b.dataset.o;
    const on = k === "*" ? !SV.f.o.length : SV.f.o.includes(k);
    const not = SV.f.o.includes(`!${k}`);
    b.setAttribute("aria-pressed", on || not);
    b.className = `${not ? "rounded-full border border-bad/60 bg-bad/10 px-3 py-1 text-[14px] font-semibold text-bad" : pillClass(on)} inline-flex items-center gap-1.5`;
    if (k === "*") continue;
    b.querySelector("[data-not]").classList.toggle("hidden", !not);
    // Excluded, a chip counts the attempts no model credits.
    b.querySelector("[data-n]").textContent = int(not ? SV.data.n - SV.any[k] : SV.counts[k]);
  }
  for (const [key] of SV_COLS) {
    const b = $(`[data-sort="${key}"]`);
    b.querySelector("[data-arrow]").textContent = SV.sort.key === key ? (SV.sort.dir > 0 ? "↑" : "↓") : "";
    b.classList.toggle("text-brand-ink", SV.sort.key === key);
  }
  if (!keepScroll) $("#sv-scroll").scrollTop = 0;
  if (SV.sel != null && SV.pos[SV.sel] < 0) svSelect(null);
  svDraw();
  svHash();
}

function svReveal(i) {
  const box = $("#sv-scroll");
  const top = SV.pos[i] * ROW_H;
  if (top < box.scrollTop) box.scrollTop = top;
  else if (top + ROW_H > box.scrollTop + box.clientHeight) box.scrollTop = top + ROW_H - box.clientHeight;
}

function svSelect(i, reveal = false) {
  SV.sel = i;
  if (i != null && reveal) svReveal(i);
  svDraw();
  svDetail();
  svHash();
}

// The cell shown and downloaded: "raw" as submitted, or an energy model whose relaxed cells the run has.
const svGeom = () => (SV.data?.relaxed_geometry?.includes(SV.geom) ? SV.geom : "raw");
const svCifLabel = () => `Download CIF${svGeom() === "raw" ? "" : ` (${GEOMETRY_LABEL[svGeom()]}-relaxed)`}`;

// Attempt i's atoms in cell g, or null when it has none (unreadable, or not relaxed by that model).
async function svCells(g) {
  const geo = await getJson(`data/structures/${SV.id}.geo.json.gz`);
  const cell = g === "raw" ? geo : await getJson(`data/structures/${SV.id}.geo-${g}.json.gz`);
  return (i) => (cell.lattice[i] ? { lattice: cell.lattice[i], species: geo.species[i].map((k) => geo.elements[k]), frac: cell.frac[i] } : null);
}

async function svCif(i) {
  const g = svGeom();
  const s = (await svCells(g))(i);
  const name = `${SV.id}_${i}${g === "raw" ? "" : `_relaxed_${g}`}`;
  if (s) saveFile(`${name}.cif`, cifBlock(name, s.lattice, s.species, s.frac), "chemical/x-cif");
}
// The selection box of a row and of "Select all".
const svBox = (on) => `grid size-4 shrink-0 place-items-center self-center rounded border text-[10px] leading-none ${on ? "border-brand bg-brand text-on-brand" : "border-line-2 bg-surface hover:border-brand"}`;
// The selection and its downloads, above the list.
function svPickBar() {
  const n = SV.pick.size;
  const all = SV.order.length > 0 && SV.order.every((i) => SV.pick.has(i));
  const some = !all && SV.order.some((i) => SV.pick.has(i));
  const link = "font-semibold text-brand-ink hover:underline disabled:opacity-40";
  $("#sv-all").innerHTML = `<button type="button" data-act="pick-all" class="inline-flex items-baseline gap-2 font-semibold text-ink"><span class="${svBox(all || some)}">${all ? "✓" : some ? "−" : ""}</span>Select all</button>`;
  $("#sv-pick").innerHTML = `${n ? `<span class="num text-muted">${int(n)} selected</span>` : ""}
    <button type="button" data-act="csv" class="${link}"${n ? "" : " disabled"}${tipAttr("Values and outcome flags of the selected attempts. No structures.")}>↓ Data (CSV)</button>
    <button type="button" data-act="zip" class="${link}"${n ? "" : " disabled"}${tipAttr("One CIF file per selected structure, in a zip, as the cell shown: submitted, or relaxed by the selected energy model.")}>↓ CIFs (zip)</button>`;
}
// One CIF per selected attempt, in a zip, as the cell shown.
async function svZip() {
  const g = svGeom();
  const tag = g === "raw" ? "" : `_relaxed_${g}`;
  const [cell, JSZip] = await Promise.all([svCells(g), lib("zip")]);
  const zip = new JSZip();
  for (const i of SV.pick) if (cell(i)) zip.file(`${SV.id}_${i}${tag}.cif`, cifBlock(`${SV.id}_${i}${tag}`, cell(i).lattice, cell(i).species, cell(i).frac));
  saveFile(`${SV.id}${tag}_${SV.pick.size}.zip`, await zip.generateAsync({ type: "blob" }), "application/zip");
}
// The selected attempts, in attempt order; with relaxed scores a flag is the share of the energy models that give it.
function svCsv() {
  const C = SV.C;
  const ks = ["valid", "unique", "novel", "stable", "metastable", "sun", "msun"];
  const r3 = (v) => (v == null ? null : +v.toFixed(3));
  saveCsv(`lemat-genbench_${SV.id}_${SV.relaxed ? "relaxed" : "raw"}_attempts.csv`, [
    ["attempt", "formula", "sites", "space_group", "e_above_hull (eV/atom)", "e_above_hull_spread (eV/atom)", ...ks],
    ...[...SV.pick].sort((a, b) => a - b).map((i) => [i, C.formula[i], C.n_sites[i], C.space_group[i], C.ehull[i], C.ehull_std[i], ...ks.map((k) => r3(C[k][i]))]),
  ]);
}

const svModelButton = "rounded-md px-2.5 py-1 font-semibold text-muted hover:text-ink aria-pressed:bg-brand-soft aria-pressed:text-brand-ink";

function svGeomBar() {
  const models = SV.data.relaxed_geometry ?? [];
  if (!models.length) return "";
  const g = svGeom();
  const seg = (k, tip) =>
    `<button type="button" data-act="geom" data-geom="${k}" aria-pressed="${g === k}" class="${svModelButton}"${tipAttr(tip)}>${GEOMETRY_LABEL[k]}</button>`;
  return `<div id="sv-geom" role="group" aria-label="Cell shown" class="mt-3 inline-flex flex-wrap items-center rounded-lg border border-line-2 bg-raised p-0.5 text-[12px]">
      ${seg("raw", "As submitted")}
      <span class="ml-2 mr-1 text-muted">Relaxed by</span>
      ${models.map((m) => seg(m, `After relaxing with ${GEOMETRY_LABEL[m]}: at most 150 optimizer steps, so a few cells are not fully relaxed`)).join("")}
    </div>`;
}

function svDetail() {
  const panel = $("#sv-detail");
  const focused = panel.contains(document.activeElement);
  panel.style.removeProperty("--detail-height");
  SV.view?.destroy();
  SV.view = null;
  const i = SV.sel;
  panel.hidden = i == null;
  if (i == null) {
    panel.replaceChildren();
    if (focused) $("#sv-scroll").focus({ preventScroll: true });
    return;
  }
  const d = SV.data;
  // A failed attempt was not scored, so it keeps the submitted structure's checks.
  const R = SV.relaxed && !d.failed[i];
  const C = R ? SV.C : d.columns;
  const status = d.statuses[C.status[i]];
  const reason = d.reasons[C.reason[i]];
  const e = C.ehull[i];
  const names = (ms) => listText(ms.map((m) => GEOMETRY_LABEL[m]));
  // Relaxed: the models that give attempt i flag k, and the models grouped by a per-model label.
  const pass = (k) => SV_MODELS.filter((m) => C[`r_${k}_${m}`][i]);
  const groups = (label) => {
    const g = {};
    for (const m of SV_MODELS) (g[label(m)] ??= []).push(m);
    return Object.entries(g).filter(([k]) => k !== "");
  };
  const why = (m) => (d.failed[i] ? "" : (d.reasons[C[`r_reason_${m}`][i]] ?? ""));
  const above = R ? SV_MODELS.filter((m) => C[`r_ehull_${m}`][i] > 0.1) : [];
  const missing = [
    C.unique[i] === 0 && "it duplicates another attempt in this run",
    C.novel[i] === 0 && "it is already in LeMat-Bulk",
    !R && e != null && e > 0.1 && "it is more than 0.1 eV/atom above the hull",
    !R && d.reasons[C.raw_reason[i]] && `it is ${d.reasons[C.raw_reason[i]]}`,
    above.length && `${above.length === 3 ? "every model puts" : `${names(above)} put${above.length > 1 ? "" : "s"}`} it more than 0.1 eV/atom above the hull`,
    ...(R ? groups(why).map(([w, ms]) => `${names(ms)} left it out (${w})`) : []),
  ].filter(Boolean);
  const failedChecks = CHECKS.filter(([k]) => C[k][i] === 0).map(([, , , text]) => text);
  const verdict = d.failed[i]
    ? [
        "border-bad/40 bg-bad/5 text-bad",
        status === "invalid" && failedChecks.length
          ? `Not valid: ${listText(failedChecks)}.`
          : status === "invalid" && reason
            ? `Not valid: ${esc(reason)}.`
            : (STATUS_TEXT[status]?.[1] ?? esc(status)),
      ]
    : C.sun[i] > 0 || C.msun[i] > 0
      ? null
      : ["border-line text-ink-2", `Not counted towards SUN or mSUN${R ? " by any energy model" : ""}${missing.length ? `, as ${listText(missing)}` : ""}.`];
  const pill = (style, label, tip, n) =>
    `<span class="shrink-0 rounded-md px-2 py-0.5 text-[13px] font-bold" style="${style}"${tipAttr(tip)}>${label}${n == null ? "" : `<span class="ml-1 font-semibold opacity-80">${n}/3</span>`}</span>`;
  const SUN_TIP = "a new, distinct material predicted to be stable";
  const MSUN_TIP = "a new, distinct material within 0.1 eV/atom of the hull";
  const credit = (k, label, tip) => {
    const ms = pass(k);
    return ms.length ? pill(k === "sun" ? `${SUN_FILL};color:#fff` : MSUN_FILL, label, `${names(ms)} count${ms.length > 1 ? "" : "s"} it towards ${label} after relaxing: ${tip}. The board adds ${ms.length}/3 of an attempt.`, ms.length) : "";
  };
  const badge = R
    ? credit("sun", "SUN", SUN_TIP) + credit("msun", "mSUN", MSUN_TIP)
    : C.sun[i]
      ? pill(`${SUN_FILL};color:#fff`, "SUN", `Counts towards SUN: ${SUN_TIP}.`)
      : C.msun[i]
        ? pill(MSUN_FILL, "mSUN", `Counts towards mSUN: ${MSUN_TIP}.`)
        : "";
  // ok is 0 or 1, or with relaxed scores the share of the models that pass.
  const mark = (ok) =>
    ok == null ? '<span class="text-muted">–</span>' : ok >= 1 ? '<span class="text-good">✓</span>' : ok > 0 ? '<span class="text-brand-ink">◐</span>' : '<span class="text-bad">✗</span>';
  const split = (k, yes, no) => groups((m) => (C[`r_${k}_${m}`][i] ? yes : no)).map(([w, ms]) => `${w} for ${names(ms)}`).join(", ");
  const item = (ok, label, text) => `<li class="grid grid-cols-[1rem_1fr] gap-1.5"><span class="font-bold">${mark(ok)}</span><span><span class="font-semibold text-ink">${label}</span>${text ? ` <span class="text-ink-2">${text}</span>` : ""}</span></li>`;
  const notChecked = status === "parse_failed" ? "not checked" : "not checked, as it is not valid";
  // Relaxed: each check holds for every model, for none, or for some, named.
  const byModel = (k, all, none, yes, no) => (C[k][i] >= 1 ? all : C[k][i] > 0 ? `${split(k, yes, no)} after relaxing` : none);
  const level = (m) =>
    C[`r_stable_${m}`][i] ? "stable" : C[`r_metastable_${m}`][i] ? "within 0.1 eV/atom" : C[`r_ehull_${m}`][i] == null ? "no energy" : why(m) ? `left out (${why(m)})` : "above 0.1 eV/atom";
  const levels = R ? groups(level) : [];
  const checks = [
    item(C.valid[i] ?? null, "Valid", status === "parse_failed" ? "not checked" : CHECKS.map(([k, label]) => `${mark(C[k][i])} ${label.toLowerCase()}`).join(" · ")),
    R
      ? item(C.unique[i], "Unique", byModel("unique", "no other attempt in this run is the same structure after relaxing", "duplicates another attempt in this run after relaxing", "unique", "a duplicate"))
      : C.unique[i] === 0 && (C.sun[i] || C.msun[i])
        ? item(1, "Unique", `counted once among the ${C.sun[i] ? "stable" : "metastable"} attempts, though other attempts in this run are the same structure`)
        : item(C.unique[i], "Unique", C.unique[i] == null ? notChecked : C.unique[i] ? "no other attempt in this run is the same structure" : "duplicates another attempt in this run"),
    R
      ? item(C.novel[i], "Novel", byModel("novel", "not in LeMat-Bulk after relaxing", "already in LeMat-Bulk after relaxing", "novel", "known"))
      : item(C.novel[i], "Novel", C.novel[i] == null ? notChecked : C.novel[i] ? "not in LeMat-Bulk" : "already in LeMat-Bulk"),
    R
      ? item(e == null ? null : C.stable[i] + C.metastable[i], "Stability", levels.length === 1 ? `${levels[0][0]} for every model after relaxing` : `${levels.map(([w, ms]) => `${w} for ${names(ms)}`).join(", ")} after relaxing`)
      : item(
          e == null ? null : e <= 0.1,
          C.stable[i] ? "Stable" : C.metastable[i] ? "Metastable" : "Stability",
          e == null ? "no energy" : C.stable[i] ? `on or below the hull (${svEhull(e)} eV/atom)` : C.metastable[i] ? `${svEhull(e)} eV/atom above the hull, within 0.1` : `${svEhull(e)} eV/atom above the hull`,
        ),
  ].join("");
  const mean = (ks) => {
    const xs = ks.map((k) => C[k][i]).filter((x) => x != null);
    return xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : null;
  };
  const energyRow = (label, unit, ks, avg, extra = "") =>
    `<tr class="border-t border-line"><td class="py-1.5 pr-2">${label} <span class="text-[11px] text-muted">${unit}</span></td>${ks.map((k) => `<td class="num py-1.5 text-right">${svEhull(C[k][i])}</td>`).join("")}<td class="num py-1.5 pl-2 text-right font-semibold">${svEhull(avg)}${extra}</td></tr>`;
  const energies =
    e == null && C.formation[i] == null && C.rmsd_orb[i] == null
      ? `<p class="mt-2 text-[13px] text-muted">No energies: ${d.failed[i] ? "the attempt was not scored" : "the models returned none"}.</p>`
      : `<table class="mt-1 w-full text-[13px]"><thead><tr class="text-[11px] uppercase tracking-wide text-muted"><th></th><th class="py-1 text-right font-semibold">ORB</th><th class="py-1 text-right font-semibold">MACE</th><th class="py-1 text-right font-semibold">UMA</th><th class="py-1 pl-2 text-right font-semibold">Mean</th></tr></thead><tbody>
        ${
          R && SV_MODELS.some((m) => svModelVerdict(m, i)) // when none counts it, the verdict above says why
            ? `<tr class="border-t border-line"><td class="py-1.5 pr-2">Counts as</td>${SV_MODELS.map((m) => {
                const v = svModelVerdict(m, i);
                return `<td class="py-1.5 text-right">${v ? `<span class="rounded px-1 py-px text-[11px] font-bold" style="${v === "sun" ? `${SUN_FILL};color:#fff` : MSUN_FILL}">${v === "sun" ? "SUN" : "mSUN"}</span>` : `<span class="text-muted">${why(m) ? esc(why(m)) : "—"}</span>`}</td>`;
              }).join("")}<td class="num py-1.5 pl-2 text-right font-semibold"${tipAttr("The share of the attempt the board counts towards SUN + mSUN.")}>${SV_MODELS.filter((m) => svModelVerdict(m, i)).length}/3</td></tr>`
            : ""
        }
        ${energyRow("E above hull", "eV/atom", SV_MODELS.map((m) => (R ? `r_ehull_${m}` : `ehull_${m}`)), e, C.ehull_std[i] != null ? `<span class="block text-[11px] font-normal text-muted">± ${nf(C.ehull_std[i], 3)}</span>` : "")}
        ${energyRow("Formation", "eV/atom", SV_MODELS.map((m) => (R ? `r_formation_${m}` : `formation_${m}`)), C.formation[i])}
        ${energyRow("Relaxation RMSD", "Å", ["rmsd_orb", "rmsd_mace", "rmsd_uma"], mean(["rmsd_orb", "rmsd_mace", "rmsd_uma"]))}
      </tbody></table>`;
  panel.innerHTML = `
    <div class="flex items-start justify-between gap-3">
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-x-2.5 gap-y-1">
          <h2 class="min-w-0 break-words font-display text-2xl font-bold tracking-tight">${C.formula[i] ? formulaHtml(esc(C.formula[i])) : '<span class="text-muted">No formula</span>'}</h2>
          ${badge}
        </div>
        <p class="mt-0.5 text-[14px] text-ink-2">${[C.space_group[i] ? `${sgHtml(C.space_group[i])} <span class="text-muted">(${C.space_group[i]})</span>` : null, C.n_sites[i] != null ? `${C.n_sites[i]} sites` : null].filter(Boolean).join(" · ") || "&nbsp;"}</p>
      </div>
      <button type="button" data-act="close" class="-mr-1 grid size-8 shrink-0 place-items-center rounded-md text-xl leading-none text-muted hover:bg-track" aria-label="Close">×</button>
    </div>
    ${d.geometry ? `${svGeomBar()}<div id="sv-3d" class="mt-2"></div>` : ""}
    ${verdict ? `<p class="mt-3 rounded-xl border px-3 py-2 text-[14px] font-semibold ${verdict[0]}">${verdict[1]}</p>` : ""}
    <h3 class="mt-4 text-[12px] font-semibold uppercase tracking-wide text-muted">Checks</h3>
    <ul class="mt-1.5 space-y-1 text-[14px]">${checks}</ul>
    <h3 class="mt-4 text-[12px] font-semibold uppercase tracking-wide text-muted">Energy models${R ? ", after relaxing" : ""}</h3>
    ${energies}
    ${
      C.formula[i]
        ? `<div class="mt-4 flex flex-wrap items-center justify-between gap-2"><h3 class="text-[12px] font-semibold uppercase tracking-wide text-muted">Convex hull${R ? ", after relaxing" : ""}</h3>${svHullModels()}</div>
    <div id="sv-hull" class="mt-2"></div>`
        : ""
    }
    ${d.geometry ? `<button type="button" data-act="cif" class="mt-4 rounded-lg bg-brand px-3 py-1.5 text-[13px] font-semibold text-on-brand hover:opacity-90">${svCifLabel()}</button>` : `<p class="mt-4 rounded-xl bg-raised p-3 text-[13px] text-ink-2">The atoms of this run are not available yet, so there is no 3D view or CIF download.</p>`}`;
  panel.scrollTop = 0;
  if (d.geometry) svAtoms(i);
  if (C.formula[i]) svHull(i);
}

async function svAtoms(i) {
  const box = $("#sv-3d");
  const g = svGeom();
  const note = (cls, text) => {
    SV.view?.destroy();
    SV.view = null;
    box.innerHTML = `<div class="grid aspect-[4/3] place-items-center rounded-xl border border-line bg-raised p-4 text-center text-[13px] xl:max-h-[min(32rem,55dvh)] ${cls}">${text}</div>`;
  };
  if (!SV.view) note("text-muted", "Loading the atoms…");
  let s;
  try {
    s = (await svCells(g))(i);
  } catch (e) {
    if (SV.sel === i && svGeom() === g && box.isConnected) note("text-bad", `Could not load the atoms: ${esc(e.message)}`);
    return;
  }
  if (SV.sel !== i || svGeom() !== g || !box.isConnected) return;
  if (!s) {
    note("text-ink-2", g === "raw" ? "No atoms for this attempt: it could not be read." : `${GEOMETRY_LABEL[g]} did not relax this attempt. Only valid attempts that reached the energy step are relaxed.`);
    return;
  }
  // Same atoms in another cell: keep the camera, so raw and relaxed can be compared.
  if (SV.view) return SV.view.show(s);
  const counts = {};
  for (const x of s.species) counts[x] = (counts[x] ?? 0) + 1;
  box.innerHTML = `<div data-viewer class="flex flex-col overflow-hidden rounded-xl border border-line bg-raised">
      <div class="relative aspect-[4/3] max-h-[min(32rem,55dvh)] [:fullscreen_&]:aspect-auto [:fullscreen_&]:min-h-0 [:fullscreen_&]:max-h-none [:fullscreen_&]:flex-1">
        <canvas class="block size-full cursor-grab touch-none active:cursor-grabbing focus:outline-none focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-inset" tabindex="0" aria-label="Interactive 3D view of the cell" aria-describedby="sv-3d-help" aria-keyshortcuts="ArrowLeft ArrowRight ArrowUp ArrowDown Shift+ArrowLeft Shift+ArrowRight Shift+ArrowUp Shift+ArrowDown + - Home R"></canvas>
        <p id="sv-3d-help" class="sr-only">Drag to rotate, right-drag to pan, and scroll or pinch to zoom. With the 3D view focused, use the arrow keys to rotate, Shift plus an arrow key to pan, plus or minus to zoom, and Home or R to reset.</p>
        <div class="absolute right-2 top-2 z-10 flex gap-1.5">
          <button type="button" data-act="bonds" aria-pressed="${SV.bonds}" class="${svToggle(SV.bonds)}">Bonds</button>
          <button type="button" data-act="repeat" aria-pressed="${SV.repeat > 1}" class="${svToggle(SV.repeat > 1)}"${tipAttr("Show 2 × 2 × 2 cells")}>2×2×2</button>
          <button type="button" data-act="reset" class="${svToggle(false)}"${tipAttr("Reset the view (or double-click)")}>Reset</button>
          <button type="button" data-act="full" class="${svToggle(false)} grid place-items-center px-1" aria-label="Full screen"${tipAttr("Full screen")}><svg viewBox="0 0 24 24" class="size-4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg></button>
        </div>
      </div>
      <div class="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-t border-line px-3 py-2 text-[12px]">
        ${Object.entries(counts)
          .map(([s, n]) => `<span class="inline-flex items-center gap-1"><span class="size-3 rounded-full border border-black/20" style="background:${ELEMENT[s]?.color ?? "#ff1493"}"></span><span class="font-semibold">${esc(s)}</span><span class="text-muted">${n}</span></span>`)
          .join("")}
      </div>
    </div>`;
  const canvas = box.querySelector("canvas");
  let view;
  try {
    view = await crystalView(canvas, s, { repeat: SV.repeat, bonds: SV.bonds });
  } catch (e) {
    if (canvas.isConnected) canvas.parentElement.innerHTML = `<p class="p-3 text-[13px] text-bad">Could not start the 3D view: ${esc(e.message)}</p>`;
    return;
  }
  if (SV.sel !== i || svGeom() !== g || !canvas.isConnected) return view.destroy();
  SV.view = view;
}

// ---------- convex hull of the selected attempt ----------

// The phases on each energy model's LeMat-Bulk convex hull (build_data.py), in data/hull/<element>.json.gz as
// [immutable_id, reduced formula, E_f ORB, E_f MACE, E_f UMA] in eV/atom, null where the phase is not on that
// model's hull. A phase is in the file of one of its elements, so a chemical system needs the file of each of
// its elements. Formation energies use the evaluator's PBE elemental energies, as in the energy table.
const formulaPlain = (f) => String(f).replace(/\d/g, (k) => "₀₁₂₃₄₅₆₇₈₉"[k]);
const formulaSvg = (f) => esc(f).replace(/(\d+(?:\.\d+)?)/g, '<tspan baseline-shift="sub" font-size="80%">$1</tspan>');
// Atom counts of a formula, with groups as in Sr(CuO2)2.
function svComp(formula) {
  const stack = [{}];
  const add = (c, el, n) => (c[el] = (c[el] ?? 0) + n);
  for (const [, open, close, k, el, n] of formula.matchAll(/(\()|(\))(\d*(?:\.\d+)?)|([A-Z][a-z]?)(\d*(?:\.\d+)?)/g))
    if (open) stack.push({});
    else if (close) for (const [e, v] of Object.entries(stack.length > 1 ? stack.pop() : {})) add(stack.at(-1), e, v * (k ? +k : 1));
    else add(stack.at(-1), el, n ? +n : 1);
  return stack[0];
}
// Atom fractions of a formula over the elements els.
const svFractions = (formula, els) => {
  const c = svComp(formula);
  const n = Object.values(c).reduce((a, b) => a + b, 0);
  return els.map((el) => (c[el] ?? 0) / n);
};
async function svHullPhases(els, m) {
  const k = SV_MODELS.indexOf(m);
  const files = await Promise.all(els.map((el) => getJson(`data/hull/${el}.json.gz`)));
  return files.flat().flatMap(([id, f, ...efs]) => (efs[k] != null && elementsOf(f).every((el) => els.includes(el)) ? [{ id, f, ef: efs[k], x: svFractions(f, els) }] : []));
}
// Solves A z = b by Gauss-Jordan elimination with partial pivoting.
function svSolve(A, b) {
  const k = b.length;
  const M = A.map((row, r) => [...row, b[r]]);
  for (let col = 0; col < k; col++) {
    let p = col;
    for (let r = col + 1; r < k; r++) if (Math.abs(M[r][col]) > Math.abs(M[p][col])) p = r;
    [M[col], M[p]] = [M[p], M[col]];
    for (let r = 0; r < k; r++) {
      const f = r === col ? 0 : M[r][col] / M[col][col];
      if (f) for (let s = col; s <= k; s++) M[r][s] -= f * M[col][s];
    }
  }
  return M.map((row, r) => row[k] / row[r]);
}
// The hull at composition c (atom fractions): the lowest energy of a mix of the phases, min Σ λe subject to
// Σ λx = c and λ ≥ 0, by the simplex method from the elemental phases with Bland's rule. Returns the energy
// and the phases of the mix with their atom fractions, or null when an element has no phase.
function svHullAt(phases, c) {
  const basis = c.map((_, r) => phases.reduce((best, p, j) => (p.x[r] === 1 && (best < 0 || p.ef < phases[best].ef) ? j : best), -1));
  if (basis.includes(-1)) return null;
  let lam = [...c];
  for (let it = 0; it < 1000; it++) {
    const y = svSolve(basis.map((j) => phases[j].x), basis.map((j) => phases[j].ef));
    const q = phases.findIndex((p, j) => !basis.includes(j) && p.ef - p.x.reduce((s, v, r) => s + v * y[r], 0) < -1e-9);
    if (q < 0) break;
    const M = c.map((_, r) => basis.map((j) => phases[j].x[r]));
    const dir = svSolve(M, phases[q].x);
    let out = -1;
    for (let s = 0; s < basis.length; s++)
      if (dir[s] > 1e-12 && (out < 0 || lam[s] / dir[s] < lam[out] / dir[out] - 1e-15 || (Math.abs(lam[s] / dir[s] - lam[out] / dir[out]) <= 1e-15 && basis[s] < basis[out]))) out = s;
    const t = lam[out] / dir[out];
    lam = lam.map((v, s) => (s === out ? t : Math.max(0, v - t * dir[s])));
    basis[out] = q;
  }
  const parts = basis.map((j, s) => ({ ...phases[j], w: lam[s] })).filter((p) => p.w > 1e-9);
  return { e: parts.reduce((s, p) => s + p.w * p.ef, 0), parts: parts.sort((a, b) => b.w - a.w) };
}
// A step of about n ticks over [lo, hi].
const svStep = (lo, hi, n = 5) => [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5].find((s) => (hi - lo) / s <= n) ?? 10;
const svTicks = (lo, hi, step) => Array.from({ length: Math.floor(hi / step) - Math.ceil(lo / step) + 1 }, (_, k) => (Math.ceil(lo / step) + k) * step || 0);
const svTick = (t, step) => minus(nf(t, step < 0.1 ? 2 : 1));
const meV = (e) => `${minus(nf(1000 * e, 0))} meV/atom`;
const svShare = (w) => `${pc(w, w < 0.01 ? 1 : 0)}%`;
const svPhaseTip = (p, w) => [formulaPlain(p.f), w != null && `${svShare(w)} of the atoms in the mix`, `Formation energy ${minus(nf(p.ef, 3))} eV/atom`, p.id].filter(Boolean).join("\n");
// A phase: a hollow dot with a wider hover target.
const svPhaseDot = (px, py, p, w) =>
  `<g${tipAttr(svPhaseTip(p, w))}><circle cx="${px}" cy="${py}" r="9" class="fill-transparent hover:fill-ink/[.06]"/><circle cx="${px}" cy="${py}" r="3.5" fill="var(--surface)" stroke="var(--ink-2)" stroke-width="1.5" class="pointer-events-none"/></g>`;
// The attempt: a brand dot edged in the surface color, so it stays apart from a phase under it.
const svMeDot = (px, py, tip) =>
  `<g${tipAttr(tip)}><circle cx="${px}" cy="${py}" r="10" class="fill-transparent"/><circle cx="${px}" cy="${py}" r="5" fill="var(--brand)" stroke="var(--surface)" stroke-width="2" class="pointer-events-none"/></g>`;
const svSvg = (w, h, label, body) => `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="block h-auto max-w-full select-none" role="img" aria-label="${esc(label)}">${body}</svg>`;

// Two elements: formation energy against composition, the hull through the phases, and the attempt's drop to it.
function svHullBinary(w, els, phases, me) {
  const h = 240;
  const m = { l: 44, r: 14, t: 34, b: 38 };
  const pw = w - m.l - m.r;
  const ph = h - m.t - m.b;
  const vs = [...phases.map((p) => p.ef), ...(me.ef == null ? [] : [me.ef, me.at.e])];
  let lo = Math.min(...vs);
  let hi = Math.max(...vs);
  const pad = Math.max(0.02, 0.08 * (hi - lo));
  lo -= 2.2 * pad; // room for the labels under the hull
  hi += pad;
  const x = (t) => m.l + t * pw;
  const y = (v) => m.t + ((hi - v) / (hi - lo)) * ph;
  const step = svStep(lo, hi);
  const out = [`<text x="${m.l}" y="11" class="fill-muted text-[11px]">Formation energy, eV/atom</text>`];
  for (const t of svTicks(lo, hi, step))
    out.push(`<line x1="${m.l}" x2="${w - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="var(${t ? "--line" : "--line-2"})"/><text x="${m.l - 6}" y="${y(t)}" text-anchor="end" dominant-baseline="central" class="fill-muted text-[11px]">${svTick(t, step)}</text>`);
  out.push(`<line x1="${m.l}" x2="${w - m.r}" y1="${m.t + ph}" y2="${m.t + ph}" stroke="var(--line-2)"/>`);
  for (const t of [0, 0.25, 0.5, 0.75, 1])
    out.push(`<text x="${x(t)}" y="${m.t + ph + 14}" text-anchor="middle" class="${t % 1 ? "fill-muted" : "fill-ink-2 font-semibold"} text-[11px]">${t % 1 ? t : esc(els[t])}</text>`);
  out.push(`<text x="${x(0.5)}" y="${h - 4}" text-anchor="middle" class="fill-muted text-[11px]">x in ${esc(els[0])}₁₋ₓ${esc(els[1])}ₓ</text>`);
  const hull = [...phases].sort((a, b) => a.x[1] - b.x[1]);
  out.push(`<polyline points="${hull.map((p) => `${x(p.x[1])},${y(p.ef)}`).join(" ")}" fill="none" stroke="var(--ink-2)" stroke-width="1.5" stroke-linejoin="round"/>`);
  if (me.ef != null) out.push(`<line x1="${x(me.x[1])}" x2="${x(me.x[1])}" y1="${y(me.ef)}" y2="${y(me.at.e)}" stroke="var(--brand)" stroke-width="1.5" stroke-dasharray="3 2"/>`);
  const w0 = new Map(me.at.parts.map((p) => [p.id, p.w]));
  for (const p of hull) {
    out.push(svPhaseDot(x(p.x[1]), y(p.ef), p, w0.get(p.id)));
    if (w0.has(p.id) && p.x[1] % 1) out.push(`<text x="${x(p.x[1])}" y="${y(p.ef) + 16}" text-anchor="middle" class="pointer-events-none fill-ink-2 text-[11px]">${formulaSvg(p.f)}</text>`);
  }
  if (me.ef != null) {
    // Above the attempt when it is above the hull, where no phase is, else below it.
    const t = me.x[1];
    const up = me.ef >= me.at.e;
    if (me.e != null) out.push(`<text x="${x(t)}" y="${y(me.ef) + (up ? -10 : 18)}" text-anchor="${t < 0.12 ? "start" : t > 0.88 ? "end" : "middle"}" paint-order="stroke" stroke="var(--surface)" stroke-width="3" stroke-linejoin="round" class="pointer-events-none fill-ink text-[11px] font-semibold">${meV(me.e)}</text>`);
    out.push(svMeDot(x(t), y(me.ef), me.tip));
  }
  return svSvg(w, h, `Convex hull of ${els.join("–")}`, out.join(""));
}

// Three elements: the composition triangle with the tie-lines of the hull, the facet the attempt falls in,
// shaded, and the attempt.
function svHullTernary(w, els, phases, me) {
  const r3 = Math.sqrt(3) / 2;
  const side = Math.min(w - 64, 220 / r3);
  const h = side * r3 + 44;
  const V = [
    [w / 2, 20],
    [w / 2 - side / 2, 20 + side * r3],
    [w / 2 + side / 2, 20 + side * r3],
  ];
  const P = (x) => [0, 1].map((a) => x[0] * V[0][a] + x[1] * V[1][a] + x[2] * V[2][a]);
  // A pair of phases is a tie-line when the hull at their midpoint is the mean of their energies.
  const edges = [];
  for (let a = 0; a < phases.length; a++)
    for (let b = a + 1; b < phases.length; b++) {
      const at = svHullAt(phases, phases[a].x.map((v, r) => (v + phases[b].x[r]) / 2));
      if (at && at.e >= (phases[a].ef + phases[b].ef) / 2 - 1e-7) edges.push([a, b]);
    }
  const pt = (q) => q.map((v) => v.toFixed(1)).join(",");
  const out = [`<polygon points="${V.map(pt).join(" ")}" fill="none" stroke="var(--line-2)"/>`];
  const facet = me.at.parts.map((p) => P(p.x));
  if (facet.length > 1) out.push(`<polygon points="${facet.map(pt).join(" ")}" fill="var(--brand)" fill-opacity=".12" stroke="var(--brand)" stroke-width="1.5" stroke-linejoin="round"/>`);
  out.push(`<g stroke="var(--ink-2)" stroke-opacity=".55">${edges.map(([a, b]) => `<line x1="${P(phases[a].x)[0]}" y1="${P(phases[a].x)[1]}" x2="${P(phases[b].x)[0]}" y2="${P(phases[b].x)[1]}"/>`).join("")}</g>`);
  const corner = [
    [0, -7, "middle"],
    [-8, 12, "end"],
    [8, 12, "start"],
  ];
  V.forEach(([vx, vy], r) => out.push(`<text x="${vx + corner[r][0]}" y="${vy + corner[r][1]}" text-anchor="${corner[r][2]}" class="fill-ink-2 text-[12px] font-semibold">${esc(els[r])}</text>`));
  const w0 = new Map(me.at.parts.map((p) => [p.id, p.w]));
  const [mx, my] = P(me.x);
  for (const p of phases) {
    const [px, py] = P(p.x);
    out.push(svPhaseDot(px, py, p, w0.get(p.id)));
  }
  // Labels of the phases of the mix, pushed away from the attempt.
  for (const p of me.at.parts.filter((p) => !p.x.includes(1))) {
    const [px, py] = P(p.x);
    const d = Math.hypot(px - mx, py - my);
    const [ux, uy] = d > 1 ? [(px - mx) / d, (py - my) / d] : [0, -1];
    out.push(`<text x="${px + 11 * ux}" y="${py + 11 * uy}" text-anchor="${ux > 0.35 ? "start" : ux < -0.35 ? "end" : "middle"}" dominant-baseline="central" paint-order="stroke" stroke="var(--surface)" stroke-width="3" stroke-linejoin="round" class="pointer-events-none fill-ink text-[11px] font-semibold">${formulaSvg(p.f)}</text>`);
  }
  out.push(svMeDot(mx, my, me.tip));
  return svSvg(w, h, `Convex hull of ${els.join("–")}`, out.join(""));
}

// One element, or four and more: no plot of the composition space, but the attempt's formation energy
// against the hull's at its composition, on one axis.
function svHullLine(w, me) {
  const h = 66;
  const m = { l: 14, r: 14 };
  const base = 26;
  const vs = [me.at.e, ...(me.ef == null ? [] : [me.ef])];
  let lo = Math.min(...vs);
  let hi = Math.max(...vs);
  const pad = Math.max(0.05, 0.25 * (hi - lo));
  lo -= pad;
  hi += pad;
  const x = (v) => m.l + ((v - lo) / (hi - lo)) * (w - m.l - m.r);
  const step = svStep(lo, hi, 5);
  const out = [`<text x="${w / 2}" y="${base + 33}" text-anchor="middle" class="fill-muted text-[11px]">Formation energy, eV/atom</text><line x1="${m.l}" x2="${w - m.r}" y1="${base}" y2="${base}" stroke="var(--line-2)"/>`];
  for (const t of svTicks(lo, hi, step))
    out.push(`<line x1="${x(t)}" x2="${x(t)}" y1="${base}" y2="${base + 4}" stroke="var(--line-2)"/><text x="${x(t)}" y="${base + 17}" text-anchor="middle" class="fill-muted text-[11px]">${svTick(t, step)}</text>`);
  out.push(`<g${tipAttr(`Hull at this composition\n${minus(nf(me.at.e, 3))} eV/atom`)}><rect x="${x(me.at.e) - 6}" y="${base - 14}" width="12" height="20" class="fill-transparent"/><line x1="${x(me.at.e)}" x2="${x(me.at.e)}" y1="${base - 11}" y2="${base + 4}" stroke="var(--ink-2)" stroke-width="2"/></g>`);
  const hullLeft = me.ef == null || me.at.e <= me.ef;
  out.push(`<text x="${x(me.at.e) + (hullLeft ? -6 : 6)}" y="${base - 15}" text-anchor="${hullLeft ? "end" : "start"}" class="fill-ink-2 text-[11px]">Hull</text>`);
  if (me.ef != null) {
    out.push(`<line x1="${x(me.at.e)}" x2="${x(me.ef)}" y1="${base}" y2="${base}" stroke="var(--brand)" stroke-width="1.5" stroke-dasharray="3 2"/>`);
    if (me.e != null) out.push(`<text x="${x(me.ef) + (hullLeft ? 6 : -6)}" y="${base - 15}" text-anchor="${hullLeft ? "start" : "end"}" class="pointer-events-none fill-ink text-[11px] font-semibold">${meV(me.e)}</text>`);
    out.push(svMeDot(x(me.ef), base, me.tip));
  }
  return svSvg(w, h, "Formation energy of the attempt and of the hull at its composition", out.join(""));
}

function svHullModels() {
  const seg = (m) =>
    `<button type="button" data-act="hull" data-hull="${m}" aria-pressed="${SV.hull === m}" class="${svModelButton}"${tipAttr(`The hull of ${MODEL(m)}'s energies`)}>${MODEL(m)}</button>`;
  return `<div id="sv-hull-model" role="group" aria-label="Energy model of the hull" class="inline-flex rounded-lg border border-line-2 bg-raised p-0.5 text-[12px]">${SV_MODELS.map(seg).join("")}</div>`;
}

// The hull of attempt i's chemical system for the selected energy model, and where the attempt falls: its
// formation energy with relaxed scores is the model's relaxed cell's, as in the energy table.
async function svHull(i) {
  const box = $("#sv-hull");
  const m = SV.hull;
  const d = SV.data;
  const C = d.columns;
  const R = SV.relaxed && !d.failed[i];
  const els = [...new Set(elementsOf(C.formula[i]))];
  const note = (cls, text) => (box.innerHTML = `<p class="rounded-xl bg-raised p-3 text-[13px] ${cls}">${text}</p>`);
  if (!box.firstElementChild) note("text-muted", "Loading the hull…");
  let phases;
  try {
    phases = await svHullPhases(els, m);
  } catch (e) {
    if (SV.sel === i && SV.hull === m && box.isConnected) note("text-bad", `Could not load the hull: ${esc(e.message)}`);
    return;
  }
  if (SV.sel !== i || SV.hull !== m || !box.isConnected) return;
  const x = svFractions(C.formula[i], els);
  const at = svHullAt(phases, x);
  if (!at) return note("text-ink-2", `${MODEL(m)}'s hull has no phase of ${listText(els.filter((_, r) => !phases.some((p) => p.x[r] === 1)))}.`);
  const ef = C[`${R ? "r_" : ""}formation_${m}`][i];
  const e = C[`${R ? "r_" : ""}ehull_${m}`][i];
  const cell = R ? `${MODEL(m)}'s relaxed cell` : "the submitted cell";
  const me = { x, ef, e, at, tip: [`This attempt, ${cell}`, `Formation energy ${minus(nf(ef, 3))} eV/atom`, e != null && `${meV(Math.abs(e))} ${e < 0 ? "below" : "above"} the hull`].filter(Boolean).join("\n") };
  const k = els.length;
  const w = box.clientWidth;
  const plot = k === 2 ? svHullBinary(w, els, phases, me) : k === 3 ? svHullTernary(w, els, phases, me) : svHullLine(w, me);
  const key = (svg, text) => `<span class="inline-flex items-center gap-1.5"><svg viewBox="0 0 14 14" class="size-3.5 shrink-0" aria-hidden="true">${svg}</svg>${text}</span>`;
  const legend = [
    k < 4 && k > 1 && key('<circle cx="7" cy="7" r="3.5" fill="var(--surface)" stroke="var(--ink-2)" stroke-width="1.5"/>', `Phase on the hull (${phases.length})`),
    k === 2 && key('<line x1="0" y1="7" x2="14" y2="7" stroke="var(--ink-2)" stroke-width="1.5"/>', "Hull"),
    k === 3 && key('<line x1="0" y1="7" x2="14" y2="7" stroke="var(--ink-2)" stroke-opacity=".55"/>', "Tie-line"),
    k === 3 && at.parts.length > 1 && key('<polygon points="1,12 7,2 13,12" fill="var(--brand)" fill-opacity=".12" stroke="var(--brand)" stroke-width="1.5"/>', "Where it falls"),
    ef != null && key('<circle cx="7" cy="7" r="5" fill="var(--brand)"/>', `This attempt, ${cell}`),
    k > 3 && `<span class="text-muted">${k} elements: the energies only, no composition plot</span>`,
  ].filter(Boolean);
  // The phases of the hull at the attempt's composition, by share of the atoms, each with its tooltip.
  const mix = listText(at.parts.map((p) => `<span class="cursor-help whitespace-nowrap"${tipAttr(svPhaseTip(p, p.w))}>${at.parts.length > 1 ? `${svShare(p.w)} ` : ""}<b class="text-ink">${formulaHtml(esc(p.f))}</b></span>`));
  const hullText = `At its composition the hull is ${minus(nf(at.e, 3))} eV/atom, ${at.parts.length > 1 ? `a mix of ${mix} by share of the atoms` : `the energy of ${mix}`}.`;
  const where =
    ef == null
      ? `${MODEL(m)} gave no energy for this attempt${R ? " after relaxing" : ""}, so it is not placed.`
      : e == null
        ? ""
        : e
          ? `<b class="text-ink">${meV(Math.abs(e))} ${e < 0 ? "below" : "above"}</b> ${MODEL(m)}'s hull.`
          : `<b class="text-ink">On ${MODEL(m)}'s hull.</b>`;
  box.innerHTML = `<div data-hull-model="${m}" data-hull-e="${at.e}" data-hull-parts="${esc(at.parts.map((p) => `${p.id}:${p.w}`).join(" "))}">
      <div class="mb-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[12px] text-ink-2">${legend.join("")}</div>
      ${plot}
      <p class="mt-2 text-[13px] text-ink-2">${where} ${hullText}</p>
    </div>`;
}

async function renderStructures(id, query, keepScroll) {
  const r = RUN[id];
  if (!r?.structures?.url) return notFound();
  let d = keepScroll ? SV.data : null;
  const listScroll = d ? $("#sv-scroll").scrollTop : null;
  const detail = d && $("#sv-detail");
  const detailScroll = detail?.scrollTop;
  const detailHeight = detail?.style.getPropertyValue("--detail-height");
  const detailHeights = detailScroll
    ? ["#sv-3d", "#sv-hull"].map((selector) => [selector, $(selector)?.getBoundingClientRect().height])
    : [];
  setProto(r.protocol);
  svParse(query);
  SV.data = null;
  if (SV.id !== id) SV.pick = new Set();
  SV.id = id;
  const head = (mode = null) => `
  <nav class="pt-6 text-[14px]"><a href="#/m/${id}" class="no-underline hover:underline">← ${esc(fullName(r))}</a></nav>
  <header class="mt-3">
    <h1 class="font-display text-3xl font-bold tracking-tight sm:text-4xl">${esc(r.model)} <span class="font-normal text-muted">structures</span></h1>
    <p class="mt-2 text-[15px] text-ink-2">${[esc(trainingText(r)), `protocol ${esc(r.protocol)}`, `${int(r.values.n)} attempts`, r.date ? `evaluated ${esc(r.date)}` : null, mode].filter(Boolean).join('<span class="px-1.5 text-muted" aria-hidden="true">·</span>')}</p>
  </header>`;
  if (!d) {
    app.innerHTML = `${head()}<p id="sv-loading" class="py-16 text-center text-muted">Loading ${int(r.values.n)} attempts…</p>`;
    try {
      d = await getJson(`data/structures/${id}.json.gz`);
    } catch (e) {
      if (SV.id === id && $("#sv-loading")) $("#sv-loading").outerHTML = `<p class="py-16 text-center text-bad">Could not load the structures: ${esc(e.message)}</p>`;
      return;
    }
    if (!$("#sv-loading") || SV.id !== id) return;
  }
  const C = d.columns;
  d.failed ??= C.status.map((s) => d.statuses[s] !== "scored");
  d.elements ??= C.formula.map((f) => new Set(elementsOf(f)));
  SV.data = d;
  SV.C = svColumns(d);
  SV.relaxed = SV.C !== C;
  // A chip counts the board's way (with relaxed scores, the sum of the shares); "any" counts the attempts it shows.
  const tally = (f) => Object.fromEntries(OUTCOMES.map(([k]) => [k, k === "failed" ? d.failed.filter(Boolean).length : SV.C[k].reduce((s, x) => s + f(x ?? 0), 0)]));
  SV.counts = tally((x) => x);
  SV.any = tally((x) => +(x > 0));
  const swatch = { sun: SUN_FILL, msun: MSUN_FILL };
  const input = "rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 text-[14px] placeholder:text-muted";
  const mode = r.protocol !== "v2" ? null : SV.relaxed ? "scored after relaxing" : C.r_sun_orb || S.relax === false ? "scored as submitted" : "scored as submitted, relaxed scores not available yet";
  const EHULL_TIP = `Energy above the LeMat-Bulk convex hull in eV/atom after relaxing: the mean of ORB, MACE and UMA, each on its own relaxed cell. ± is their spread. ${PROVISIONAL}`;
  const colTip = (k, tip) =>
    !SV.relaxed ? tip : k === "ehull" ? EHULL_TIP : k === "outcome" ? `${tip} A slot is on when any energy model passes it; the dots are ORB, MACE and UMA, filled for SUN or mSUN. Sorted by SUN credit, then mSUN.` : tip;
  app.innerHTML = `${head(mode)}
  <p id="sv-list-help" class="mt-2 text-[14px] text-ink-2">${d.geometry ? "Select a formula to see its checks, energies, and 3D cell when available." : "Select a formula to see its checks and energies."} <span class="hidden xl:inline">Use ↑ and ↓ to move between rows.</span></p>
  <div class="mt-4 flex flex-wrap gap-1.5" role="group" aria-label="Show only">
    <button type="button" data-o="*"${tipAttr("Every attempt, failed ones included.")}>All <span class="num font-normal">${int(d.n)}</span></button>
    ${OUTCOMES.map(
      ([k, label, tip]) =>
        `<button type="button" data-o="${k}"${tipAttr(`${tip}${SV.relaxed && k !== "failed" ? `\n${SV_CREDIT_TIP}` : ""}\nClick to show only these, right-click (or Shift-click) to hide them. SUN and mSUN together show either, as do Stable and Metastable.`)}>${swatch[k] ? `<span class="inline-block size-2.5 rounded-sm" style="${swatch[k]}"></span>` : k === "failed" ? '<span class="inline-block size-2.5 rounded-sm bg-bad/70"></span>' : ""}<span data-not class="hidden">Not</span>${label} <span data-n class="num font-normal">${int(SV.counts[k])}</span></button>`,
    ).join("")}
  </div>
  <div class="mt-3 grid grid-cols-2 gap-2 sm:flex sm:flex-wrap sm:items-center sm:gap-x-4">
    <input id="sv-q" type="search" placeholder="Formula, e.g. LiFePO4" aria-label="Search formulas" value="${esc(SV.f.q)}" class="${input} col-span-2 sm:w-52">
    <label class="col-span-2 flex flex-col sm:w-60"><input id="sv-el" placeholder="Has elements, e.g. Li O" aria-label="Contains all of these elements" value="${esc(SV.f.el.join(" "))}" class="${input}"><span id="sv-el-note" class="hidden text-[12px] text-bad"></span></label>
    <span class="col-span-2 flex min-w-0 sm:col-auto items-center gap-1.5 text-[14px]"><span class="text-muted">Sites</span><input id="sv-smin" type="number" min="1" step="1" placeholder="min" value="${SV.f.smin ?? ""}" class="${input} min-w-0 flex-1 sm:w-16 sm:flex-none"><span class="text-muted">–</span><input id="sv-smax" type="number" min="1" step="1" placeholder="max" value="${SV.f.smax ?? ""}" class="${input} min-w-0 flex-1 sm:w-16 sm:flex-none"></span>
    <span class="col-span-2 flex min-w-0 sm:col-auto items-center gap-1.5 text-[14px]"><span class="cursor-help text-muted"${tipAttr("Energy above hull, eV/atom")}>E hull</span><input id="sv-emin" type="number" step="0.01" placeholder="min" value="${SV.f.emin ?? ""}" class="${input} min-w-0 flex-1 sm:w-20 sm:flex-none"><span class="text-muted">–</span><input id="sv-emax" type="number" step="0.01" placeholder="max" value="${SV.f.emax ?? ""}" class="${input} min-w-0 flex-1 sm:w-20 sm:flex-none"></span>
    <button type="button" data-act="clear-filters" class="col-span-2 justify-self-start text-[13px] font-semibold text-brand-ink hover:underline">Clear filters</button>
  </div>
  <div class="mt-4 grid items-start gap-5 xl:has-[aside:not([hidden])]:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] ${SV.relaxed ? "[--outcome-width:8.25rem]" : "[--outcome-width:6.25rem]"}">
    <section class="flex min-w-0 flex-col overflow-hidden rounded-2xl border border-line bg-surface xl:h-[94rem]">
      <div class="flex flex-wrap items-baseline gap-x-4 gap-y-1 px-3 py-2 text-[13px] text-ink-2"><span id="sv-all"></span><span id="sv-count"></span><span id="sv-pick" class="ml-auto flex flex-wrap items-center gap-x-4 gap-y-1"></span></div>
      <div class="${svGrid} h-9 border-y border-line bg-bg text-[12px] font-semibold text-ink-2">
        ${SV_COLS.map(
          ([k, label, tip]) =>
            `<button type="button" data-sort="${k}" class="${k === "i" || k === "n_sites" || k === "space_group" ? "hidden sm:flex" : "flex"} items-center gap-0.5 ${["n_sites", "ehull", "outcome"].includes(k) ? "justify-end text-right" : "text-left"} whitespace-nowrap hover:text-ink"${tipAttr(`${colTip(k, tip)}\nClick to sort.`)}>${label}<span data-arrow class="w-2.5"></span></button>`,
        ).join("")}
      </div>
      <div id="sv-scroll" class="relative h-[min(68vh,44rem)] overflow-y-auto xl:h-auto xl:min-h-0 xl:flex-1 overscroll-contain [scrollbar-width:none] [&::-webkit-scrollbar]:hidden focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-inset" tabindex="0" role="listbox" aria-label="Attempts" aria-describedby="sv-list-help"><div id="sv-rows" class="relative"></div></div>
    </section>
    <aside id="sv-detail" hidden tabindex="0" aria-label="Selected structure details" class="fixed z-40 min-w-0 max-h-[80dvh] overflow-y-auto overscroll-contain rounded-t-2xl border border-line-2 bg-surface p-4 shadow-2xl max-xl:inset-x-0 max-xl:bottom-0 max-xl:h-(--detail-height) sm:p-5 xl:sticky xl:top-16 xl:z-auto xl:max-h-[calc(100dvh-5rem)] xl:rounded-2xl xl:border-line xl:shadow-none"></aside>
  </div>`;

  const debounce = (fn, ms = 120) => {
    let t;
    return (...a) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...a), ms);
    };
  };
  const numberOf = (el) => (el.value === "" || !Number.isFinite(+el.value) ? null : +el.value);
  const onFilter = debounce(() => {
    SV.f.q = $("#sv-q").value.trim();
    const tokens = $("#sv-el").value.split(/[\s,;\-]+/).filter(Boolean).map((t) => t[0].toUpperCase() + t.slice(1).toLowerCase());
    const unknown = tokens.filter((t) => !ELEMENT[t]);
    SV.f.el = [...new Set(tokens.filter((t) => ELEMENT[t]))];
    const note = $("#sv-el-note");
    note.textContent = unknown.length ? `Not an element: ${unknown.join(", ")}` : "";
    note.classList.toggle("hidden", !unknown.length);
    for (const k of ["smin", "smax", "emin", "emax"]) SV.f[k] = numberOf($(`#sv-${k}`));
    svUpdate();
  });
  for (const el of $$("#app input")) el.addEventListener("input", onFilter);
  const box = $("#sv-scroll");
  box.addEventListener("scroll", () => (svFrame ||= requestAnimationFrame(svDraw)));
  svUpdate({ keepScroll: true });
  if (listScroll != null) box.scrollTop = listScroll;
  if (SV.sel != null && SV.pos[SV.sel] >= 0) svSelect(SV.sel, listScroll == null);
  else svSelect(null);
  const panel = $("#sv-detail");
  if (detailHeight && SV.sel != null) panel.style.setProperty("--detail-height", detailHeight);
  if (detailScroll) {
    for (const [selector, height] of detailHeights) {
      const el = $(selector);
      if (el && height) el.style.minHeight = `${height}px`;
    }
    panel.scrollTop = detailScroll;
  }
}

// A chip shows only the attempts that have it; excluded ("!k", right-click or Shift-click), it hides them.
// Clicking a chip in the same state again clears it.
function svChip(k, exclude) {
  const want = exclude ? `!${k}` : k;
  const rest = SV.f.o.filter((x) => x.replace(/^!/, "") !== k);
  SV.f.o = k === "*" ? [] : SV.f.o.includes(want) ? rest : [...rest, want];
  svUpdate();
}

app.addEventListener("contextmenu", (e) => {
  const o = SV.active && SV.data && e.target.closest("[data-o]");
  if (!o || o.dataset.o === "*") return;
  e.preventDefault();
  svChip(o.dataset.o, true);
});

app.addEventListener("click", (e) => {
  if (!SV.active || !SV.data) return;
  const t = e.target;
  const o = t.closest("[data-o]");
  if (o) {
    svChip(o.dataset.o, e.shiftKey);
    return;
  }
  const sort = t.closest("[data-sort]");
  if (sort) {
    const key = sort.dataset.sort;
    const dir = SV_COLS.find(([k]) => k === key)[3];
    SV.sort = SV.sort.key === key ? { key, dir: -SV.sort.dir } : { key, dir };
    return svUpdate();
  }
  const pick = t.closest("[data-pick]");
  if (pick) {
    const i = +pick.dataset.pick;
    SV.pick.has(i) ? SV.pick.delete(i) : SV.pick.add(i);
    svDraw();
    return svPickBar();
  }
  const row = t.closest("#sv-rows [data-i]");
  if (row) {
    svSelect(SV.sel === +row.dataset.i && innerWidth < 1280 ? null : +row.dataset.i);
    $("#sv-scroll")?.focus({ preventScroll: true });
    return;
  }
  const act = t.closest("[data-act]")?.dataset.act;
  if (act === "clear-filters") {
    SV.f = { o: [], q: "", el: [], smin: null, smax: null, emin: null, emax: null };
    for (const el of $$("#app input")) el.value = "";
    $("#sv-el-note").classList.add("hidden");
    svUpdate();
  } else if (act === "pick-all") {
    const all = SV.order.every((i) => SV.pick.has(i));
    for (const i of SV.order) all ? SV.pick.delete(i) : SV.pick.add(i);
    svDraw();
    svPickBar();
  } else if (act === "csv") svCsv();
  else if (act === "zip") svZip();
  else if (act === "close") svSelect(null);
  else if (act === "cif") svCif(SV.sel);
  else if (act === "bonds" || act === "repeat") {
    if (act === "bonds") SV.view?.bonds((SV.bonds = !SV.bonds));
    else SV.view?.repeat((SV.repeat = 3 - SV.repeat));
    const on = act === "bonds" ? SV.bonds : SV.repeat > 1;
    t.closest("button").setAttribute("aria-pressed", on);
    t.closest("button").className = svToggle(on);
  } else if (act === "geom" || act === "hull") {
    const b = t.closest("button");
    for (const option of $$("button", b.parentElement)) option.setAttribute("aria-pressed", option === b);
    // Keep the drawer in place and reserve space if a plot or cell becomes a short message.
    const panel = $("#sv-detail");
    panel.style.setProperty("--detail-height", `${panel.getBoundingClientRect().height}px`);
    const content = $(act === "geom" ? "#sv-3d" : "#sv-hull");
    content.style.minHeight = `${content.getBoundingClientRect().height}px`;
    if (act === "geom") {
      SV.geom = b.dataset.geom;
      svHash();
      $('#sv-detail [data-act="cif"]').textContent = svCifLabel();
      svAtoms(SV.sel);
    } else {
      SV.hull = b.dataset.hull;
      svHull(SV.sel);
    }
  } else if (act === "reset") SV.view?.reset();
  else if (act === "full") {
    const viewer = t.closest("[data-viewer]");
    document.fullscreenElement ? document.exitFullscreen() : viewer.requestFullscreen?.();
  }
});

addEventListener("keydown", (e) => {
  if (!SV.active || !SV.data || e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.("input, textarea, select, canvas")) return;
  const list = e.target.closest?.("#sv-scroll");
  if (list && ["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) {
    if (!SV.order.length) return;
    e.preventDefault();
    const at = SV.sel == null ? -1 : SV.pos[SV.sel];
    const next = e.key === "Home" ? 0 : e.key === "End" ? SV.order.length - 1 : at < 0 ? 0 : Math.min(SV.order.length - 1, Math.max(0, at + (e.key === "ArrowDown" ? 1 : -1)));
    svSelect(SV.order[next], true);
  } else if (e.key === "Escape" && SV.sel != null) svSelect(null);
});

// ---------- router ----------

let lastPage = null;
// ---------- statistics page ----------

// #/m/<id>?f=<filter>&vs=<id>: one run's statistics from its per-attempt columns and summary: values
// of the relaxed structures by energy model, sample-size curves, distributions (optionally against a
// second run), where the attempts went, attempts by status, the run record and every summary value.
// The last entry is the flags a filter keeps; null keeps every scored attempt.
const ST_FILTERS = [
  ["scored", "All scored", "Valid, preprocessed and with an ensemble energy.", null],
  ["valid", "Valid", "Passed every validity check.", ["valid"]],
  ["novel", "Novel", "Matches no known material.", ["novel"]],
  ["hits", "Discovered", "SUN or mSUN: stable or metastable, unique and novel.", ["sun", "msun"]],
];
// Weight of attempt i for flags ks, judged on structures g: 0 or 1 for "raw" or one energy model, the models' share for "mean", as on the board.
function stWeight(d, i, ks, g = "mean") {
  if (!ks) return +(d.statuses[d.C.status[i]] === "scored");
  if (S.relax === false || !d.C.r_sun_orb) g = "raw";
  const one = (m) => ks.reduce((s, k) => s + (d.C[m === "raw" ? k : `r_${k}_${m}`][i] ?? 0), 0);
  return g === "mean" ? SV_MODELS.reduce((s, m) => s + one(m), 0) / 3 : one(g);
}
const SYSTEMS = [["triclinic", 2, "tri"], ["monoclinic", 15, "mono"], ["orthorhombic", 74, "ortho"], ["tetragonal", 142, "tetra"], ["trigonal", 167, "trig"], ["hexagonal", 194, "hex"], ["cubic", 230, "cub"]];
const systemOf = (g) => SYSTEMS.findIndex(([, last]) => g <= last);
const firstOf = (k) => (k ? SYSTEMS[k - 1][1] + 1 : 1);
const SYMBOLS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr".split(" ");
// Row and column of each element; the lanthanides and actinides go in rows 9 and 10.
const PT = (() => {
  const span = (a, b) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
  const at = {};
  let z = 0;
  for (const [row, cols] of [[1, [1, 18]], [2, [1, 2, ...span(13, 18)]], [3, [1, 2, ...span(13, 18)]], [4, span(1, 18)], [5, span(1, 18)], [6, [1, 2]], [9, span(3, 17)], [6, span(4, 18)], [7, [1, 2]], [10, span(3, 17)]])
    for (const col of cols) at[SYMBOLS[z++]] = [row, col];
  return at;
})();
const MODEL = (m) => m.toUpperCase();
const minus = (s) => String(s).replace(/^-/, "−");
const pc = (share, digits) => nf(100 * share, digits ?? (share && share < 0.01 ? 2 : 1));
// Space-group symbols as plain text, for SVG labels and tooltips: a bar over the digit, subscript digits.
const sgPlain = (g) => sgText(g).replace(/-(\d)/g, "$1̅").replace(/_(\d)/g, (_, k) => "₀₁₂₃₄₅₆₇₈₉"[k]);
const sgSvg = (g) => esc(sgText(g)).replace(/-(\d)/g, '<tspan text-decoration="overline">$1</tspan>').replace(/_(\d)/g, '<tspan baseline-shift="sub" font-size="80%">$1</tspan>');
const CURVE_RATES = [["unique", "Unique", "var(--c4)"], ["novel", "Novel", "var(--c5)"], ["un", "Unique and novel", "var(--c3)"]];
const SUN_CURVE = [["sun_msun", "SUN + mSUN", "var(--c1)"]];
const GEOMETRY_LABEL = { raw: "Raw", relaxed_mean: "Relaxed, mean", orb: "ORB", mace: "MACE", uma: "UMA" };
const PROVISIONAL =
  "Provisional: the reference hull was built from unrelaxed structures, which can affect counts at the hull itself (0 eV/atom).";
const ATTEMPT_CLASSES = [
  ["sun", "SUN", SUN_FILL, "Scored; stable, unique and novel."],
  ["msun", "mSUN", MSUN_FILL, "Scored; metastable (above 0, at most 0.1 eV/atom), unique and novel."],
  ["novel", "Novel, not discovered", "background:color-mix(in oklab, var(--f-yield) 16%, var(--surface))", "Scored, unique and novel, but neither stable nor metastable."],
  ["known", "Known", "background:var(--peer)", "Scored, unique and not discovered; matches a known material."],
  ["duplicate", "Duplicate", "background:color-mix(in oklab, var(--peer) 45%, var(--surface))", "Scored and not discovered; repeats another attempt."],
  ["unknown", "Unknown", "background:var(--track)", "Scored, but a flag needed to classify it is missing."],
  ["failed", "Invalid or failed", "", "Did not parse, failed validity, or was not scored."],
];
const ST_DEFAULTS = { ty: "proto", tys: "orb", th: "0", cell: "prim", hm: "orb", hh: "all", curve: "raw", el: "share", sg: "raw", tol: "0.1", scale: "sqrt", zoom: "all", hits: "0", ehull: "mean", form: "mean", rmsd: "orb" };
const ST = { id: null, vs: "", f: "scored", A: null, B: null, F: null, hide: new Set(), o: { ...ST_DEFAULTS }, active: false, token: 0, charts: [] };

async function stLoad(id) {
  const [d, s] = await Promise.all([getJson(`data/structures/${id}.json.gz`), getJson(`data/stats/${id}.json.gz`)]);
  d.els ??= d.columns.formula.map((f) => [...new Set(elementsOf(f))]);
  return { r: RUN[id], n: d.n, C: { ...d.columns, ...s.columns }, statuses: d.statuses, reasons: d.reasons, relaxedReasons: s.relaxed_reasons, summary: s.summary, record: s.record, curves: s.curves, els: d.els };
}

const stName = (r, other) => (other?.model === r.model ? fullName(r) : r.model);
function stRows(d, g) {
  const ks = ST_FILTERS.find(([k]) => k === ST.f)[3];
  const out = [];
  for (let i = 0; i < d.n; i++) if (stWeight(d, i, ks, g) > 0) out.push(i);
  return out;
}
const stW = (d, rows, g) => rows.map((i) => stWeight(d, i, ST_FILTERS.find(([k]) => k === ST.f)[3], g));
// Mean over the energy models that have a value, when at least two do.
function stEnsemble(C, prefix, i) {
  let s = 0;
  let k = 0;
  for (const m of ST.F.energy_models) {
    const v = C[prefix + m]?.[i];
    if (v != null) (s += v), k++;
  }
  return k >= 2 ? s / k : null;
}
// kind "ehull" or "formation"; model "mean" or an energy model; raw or relaxed structures.
const stEnergy = (d, kind, model, relaxed) => (i) =>
  relaxed ? (model === "mean" ? stEnsemble(d.C, `relaxed_${kind}_`, i) : d.C[`relaxed_${kind}_${model}`]?.[i] ?? null) : d.C[model === "mean" ? kind : `${kind}_${model}`]?.[i] ?? null;

function binFloats(values, lo, hi, nb, ws) {
  const counts = new Array(nb).fill(0);
  let n = 0;
  let below = 0;
  let above = 0;
  values.forEach((v, j) => {
    if (v == null) return;
    const w = ws ? ws[j] : 1;
    n += w;
    if (v < lo) below += w;
    else if (v >= hi) above += w;
    else counts[Math.min(nb - 1, Math.floor(((v - lo) / (hi - lo)) * nb))] += w;
  });
  return { counts, n, below, above, shares: counts.map((c) => (n ? c / n : 0)) };
}
function binInts(values, last, ws) {
  const counts = new Array(last).fill(0);
  let n = 0;
  let above = 0;
  values.forEach((v, j) => {
    if (v == null) return;
    const w = ws ? ws[j] : 1;
    n += w;
    if (v > last) above += w;
    else if (v >= 1) counts[v - 1] += w;
  });
  return { counts, n, below: 0, above, shares: counts.map((c) => (n ? c / n : 0)) };
}
const quantile = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];
function niceRange(values, qlo, qhi, step) {
  const sorted = values.filter((v) => v != null).sort((a, b) => a - b);
  if (!sorted.length) return [0, step];
  const lo = Math.floor(quantile(sorted, qlo) / step) * step;
  const hi = Math.ceil(quantile(sorted, qhi) / step) * step;
  return [lo, hi > lo ? hi : lo + step];
}

// The series of a distribution: this run's raw structures, its relaxed ones (where the card has them)
// and the other run's raw structures. Color follows the run, line style the structures.
function stSeries(raw, relaxed, other, train) {
  const a = stName(ST.A.r, ST.B?.r);
  return [
    raw && { key: "raw", label: relaxed ? `${a}, raw` : a, color: "var(--c1)", fill: true, ...raw },
    relaxed && { key: "relaxed", label: `${a}, relaxed`, color: "var(--c1)", dash: true, ...relaxed },
    other && ST.B && { key: "vs", label: relaxed ? `${stName(ST.B.r, ST.A.r)}, raw` : stName(ST.B.r, ST.A.r), color: "var(--c2)", ...other },
    train && { key: "train", label: `${ST.A.r.group} training set`, color: "var(--ink)", dash: true, outline: true, ...train },
  ].filter(Boolean);
}
// The training set of the run's group (build_training_sets.py), or null.
const stTrain = () => D.training_sets?.[ST.A.r.group] ?? null;
// Stored counts, index k for value k + 1, in the shape binInts gives, cut at last.
function binCounts(xs, last) {
  const counts = Array.from({ length: last }, (_, k) => xs[k] ?? 0);
  const n = xs.reduce((a, b) => a + b, 0);
  return { counts, n, below: 0, above: n - counts.reduce((a, b) => a + b, 0), shares: counts.map((c) => c / n) };
}
const swatch = (s) =>
  `<svg viewBox="0 0 22 10" class="inline-block h-2.5 w-[22px] shrink-0 align-[-1px]" aria-hidden="true">${s.fill && !s.bar ? `<rect x="1" y="1" width="20" height="8" rx="1.5" fill="${s.color}" fill-opacity=".16"/>` : ""}${s.bar ? `<rect x="5" y="0" width="12" height="10" rx="1.5" fill="${s.color}"/>` : `<line x1="1" y1="5" x2="21" y2="5" stroke="${s.color}" stroke-width="2.5"${s.dash ? ' stroke-dasharray="4.5 3"' : ""}/>`}</svg>`;
const keyed = (s, text) => `<div class="flex items-baseline gap-1.5">${swatch(s)}<span><span class="font-semibold text-ink">${esc(s.label)}</span> ${text}</span></div>`;
function outside(series, loText, hiText) {
  const parts = series
    .filter((s) => !ST.hide.has(s.key) && (s.below || s.above))
    .map((s) => `${esc(s.label)} ${[s.below ? `${int(s.below)} below ${loText}` : "", s.above ? `${int(s.above)} above ${hiText}` : ""].filter(Boolean).join(" and ")}`);
  return parts.length ? `<div class="text-muted">Outside the range drawn: ${parts.join("; ")}.</div>` : "";
}

// A histogram of shares at width w: steps for continuous values, side-by-side bars for counts. Every bin
// is a hover target with each series' share and count.
function histogram(w, o) {
  const series = o.series.filter((s) => !ST.hide.has(s.key) && s.n);
  const { nb, h = 230, bands, marks = [], labels = [] } = o;
  const from = o.from ?? 0;
  const to = o.to ?? nb;
  const m = { l: 44, r: 10, t: bands ? 32 : 14, b: 40 };
  const pw = w - m.l - m.r;
  const ph = h - m.t - m.b;
  const x = (b) => m.l + ((b - from) / (to - from)) * pw;
  const top = Math.max(0, ...series.flatMap((s) => s.shares.slice(from, to))) * (labels.length ? 1.14 : 1);
  const step = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1].find((s) => top / s <= 4);
  const ymax = Math.max(step, Math.ceil(top / step - 1e-9) * step);
  const f = o.sqrt ? Math.sqrt : (v) => v;
  const y = (v) => m.t + ph * (1 - f(v) / f(ymax));
  const out = [];
  if (bands)
    SYSTEMS.forEach(([label, last, short], k) => {
      const a = Math.max(from, firstOf(k) - 1);
      const b = Math.min(to, last);
      if (b <= a) return;
      const bw = x(b) - x(a);
      const text = bw > label.length * 6.6 + 8 ? label : bw > short.length * 6.6 + 6 ? short : "";
      const on = ST.o.zoom === String(k);
      out.push(`<g data-st="zoom" data-v="${on ? "all" : k}" class="cursor-pointer"${tipAttr(`${label}, space groups ${firstOf(k)}–${last}\n${on ? "Click to show every space group." : "Click to zoom in."}`)}>
        <rect x="${x(a)}" y="${m.t}" width="${bw}" height="${ph}" fill="var(--track)" fill-opacity="${k % 2 ? 0.55 : 0}"/>
        <rect x="${x(a) + 0.5}" y="4" width="${Math.max(0, bw - 1)}" height="20" rx="4" class="${on ? "fill-brand-soft" : "fill-track hover:fill-brand-soft"}"/>
        ${text ? `<text x="${(x(a) + x(b)) / 2}" y="14" text-anchor="middle" dominant-baseline="central" class="pointer-events-none fill-ink-2 text-[11px] font-semibold">${text}</text>` : ""}</g>`);
    });
  const yticks = [];
  if (o.sqrt) {
    // Round shares, top down, at least 16 px apart.
    for (const t of [ymax, 1, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
      if (t <= ymax && y(t) - y(yticks.at(-1) ?? Infinity) >= 16 && y(0) - y(t) >= 16) yticks.push(t);
    yticks.push(0);
  } else for (let t = 0; t <= ymax + 1e-9; t += step) yticks.push(t);
  for (const t of yticks)
    out.push(`<line x1="${m.l}" x2="${w - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="var(--line)"/><text x="${m.l - 6}" y="${y(t)}" text-anchor="end" dominant-baseline="central" class="fill-muted text-[11px]">${nf(100 * t, t && t < 0.01 ? 1 : 0)}%</text>`);
  if (o.zone) out.push(`<rect x="${x(o.zone[0])}" y="${m.t}" width="${x(o.zone[1]) - x(o.zone[0])}" height="${ph}" fill="var(--good-ink)" fill-opacity=".07"/>`);
  const bw = x(from + 1) - x(from);
  const stepPath = (s) => {
    const pts = [];
    for (let b = from; b < to; b++) pts.push(`${x(b)},${y(s.shares[b])} ${x(b + 1)},${y(s.shares[b])}`);
    return `M${x(from)},${y(0)} L${pts.join(" ")} L${x(to)},${y(0)}`;
  };
  if (o.bars) {
    const bars = series.filter((s) => !s.outline);
    const gap = bw > 5 ? Math.min(3, bw * 0.2) : 0;
    const sw = (bw - gap) / Math.max(1, bars.length);
    bars.forEach((s, j) => {
      const rects = [];
      for (let b = from; b < to; b++)
        if (s.shares[b] > 0) rects.push(`<rect x="${x(b) + gap / 2 + j * sw}" y="${y(s.shares[b])}" width="${Math.max(0.8, sw - (bars.length > 1 && sw > 4 ? 1 : 0))}" height="${y(0) - y(s.shares[b])}" rx="${sw > 8 ? 2 : 0}"/>`);
      out.push(`<g fill="${s.color}"${s.fill === false ? ' fill-opacity=".85"' : ""}>${rects.join("")}</g>`);
    });
  } else
    for (const s of series) {
      const d = stepPath(s);
      if (s.fill) out.push(`<path d="${d} Z" fill="${s.color}" fill-opacity=".14"/>`);
      out.push(`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"${s.dash ? ' stroke-dasharray="5 3"' : ""}/>`);
    }
  // A reference (the training set) is a dashed outline over the bars, drawn like a relaxed line.
  if (o.bars) for (const s of series.filter((x) => x.outline)) out.push(`<path d="${stepPath(s)}" fill="none" stroke="${s.color}" stroke-width="2" stroke-dasharray="5 3" stroke-linejoin="round"/>`);
  for (const mk of marks)
    out.push(`<line x1="${x(mk.pos)}" x2="${x(mk.pos)}" y1="${m.t}" y2="${y(0)}" stroke="var(--ink-2)" stroke-dasharray="3 3"/><text x="${x(mk.pos) + (mk.left ? -5 : 5)}" y="${m.t + 9}" text-anchor="${mk.left ? "end" : "start"}" class="fill-ink-2 text-[11px]">${mk.label}</text>`);
  for (const l of labels) {
    const v = Math.max(...series.map((s) => s.shares[l.bin] ?? 0));
    out.push(`<text x="${x(l.bin + 0.5)}" y="${y(v) - 5}" text-anchor="middle" class="pointer-events-none fill-ink-2 text-[10.5px]">${l.svg}</text>`);
  }
  out.push(`<line x1="${m.l}" x2="${w - m.r}" y1="${y(0)}" y2="${y(0)}" stroke="var(--line-2)"/>`);
  for (const t of o.ticks.filter((t) => t.pos >= from && t.pos <= to)) out.push(`<text x="${x(t.pos)}" y="${y(0) + 15}" text-anchor="middle" class="fill-muted text-[11px]">${t.label}</text>`);
  out.push(`<text x="${m.l + pw / 2}" y="${h - 4}" text-anchor="middle" class="fill-muted text-[12px]">${esc(o.xTitle)}</text>`);
  for (let b = from; b < to; b++)
    out.push(
      `<rect x="${x(b)}" y="${m.t}" width="${bw}" height="${ph}" class="fill-transparent hover:fill-ink/[.06]"${tipAttr(`${o.binLabel(b)}\n${series.map((s) => `${s.label}: ${pc(s.shares[b])}% (${int(s.counts[b])})`).join("\n")}`)}/>`,
    );
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="block select-none" role="img" aria-label="${esc(o.title)}">${out.join("")}</svg>`;
}

// Unique, novel, and unique-and-novel rates against the number of samples, on a log axis, with the band
// expected for a fresh batch; a hover strip per sample size.
function curveChart(w, curves, geometry, rates = CURVE_RATES) {
  const g = curves.geometries[geometry];
  const { grid } = curves;
  const series = rates.map(([key, label, color]) => ({ key, label, color, ...g[key] }));
  const h = 300;
  const m = { l: 46, r: 120, t: 12, b: 40 };
  if (w < 520) m.r = 12;
  const pw = w - m.l - m.r;
  const ln = Math.log;
  const x = (n) => m.l + ((ln(n) - ln(grid[0])) / (ln(grid.at(-1)) - ln(grid[0]))) * pw;
  // Log scale, so a drop of the same share looks the same size on every line. Band edges below the axis sit on it.
  const ticks = [0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1];
  const means = series.flatMap((s) => s.mean).filter((v) => v > 0);
  const bands = series.flatMap((s) => [...s.lo, ...s.hi]).filter((v) => v > 0);
  const lo = ticks.findLast((t) => t <= Math.max(Math.min(...bands), Math.min(...means) / 3)) ?? ticks[0];
  const hi = ticks.find((t) => t >= Math.max(...bands, ...means)) ?? 1;
  const y = (v) => m.t + (h - m.t - m.b) * (1 - (ln(Math.max(v, lo)) - ln(lo)) / (ln(hi) - ln(lo)));
  const out = [];
  // Tick labels at least 18 px apart, kept from the top down
  const shown = ticks.filter((t) => t >= lo && t <= hi).reverse().reduce((xs, t) => (xs.length && y(t) - y(xs.at(-1)) < 18 ? xs : [...xs, t]), []);
  for (const t of shown)
    out.push(`<line x1="${m.l}" x2="${m.l + pw}" y1="${y(t)}" y2="${y(t)}" stroke="var(--line)"/><text x="${m.l - 6}" y="${y(t)}" text-anchor="end" dominant-baseline="central" class="fill-muted text-[11px]">${nf(100 * t, t < 0.01 ? 1 : 0)}%</text>`);
  for (const n of curves.settings?.forced ?? [100, 1000, 10000])
    if (n >= grid[0] && n <= grid.at(-1)) out.push(`<text x="${x(n)}" y="${h - m.b + 16}" text-anchor="middle" class="fill-muted text-[11px]">${int(n)}</text>`);
  out.push(`<text x="${m.l + pw / 2}" y="${h - 4}" text-anchor="middle" class="fill-muted text-[12px]">number of samples (log scale)</text>`);
  const path = (xs) => grid.map((n, i) => (xs[i] == null ? null : `${x(n)},${y(xs[i])}`)).filter(Boolean);
  for (const s of series) {
    out.push(`<path d="M${[...path(s.hi), ...path(s.lo).reverse()].join(" L")} Z" fill="${s.color}" fill-opacity=".15"/>`);
    out.push(`<path d="M${path(s.mean).join(" L")}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`);
  }
  // Direct labels at the right end, kept 14 px apart.
  if (m.r > 100) {
    const ends = series.map((s) => ({ s, at: y(s.mean.at(-1)) })).sort((a, b) => a.at - b.at);
    ends.forEach((e, k) => k && (e.at = Math.max(e.at, ends[k - 1].at + 14)));
    for (const e of ends) out.push(`<text x="${x(grid.at(-1)) + 8}" y="${e.at}" dominant-baseline="central" class="fill-ink-2 text-[12px] font-semibold">${e.s.key === "un" ? "UN" : e.s.label}</text>`);
  }
  out.push(`<line x1="${m.l}" x2="${m.l + pw}" y1="${h - m.b}" y2="${h - m.b}" stroke="var(--line-2)"/>`);
  grid.forEach((n, i) => {
    const a = i ? (x(grid[i - 1]) + x(n)) / 2 : m.l;
    const b = i < grid.length - 1 ? (x(n) + x(grid[i + 1])) / 2 : m.l + pw;
    const tipText = `${int(n)} samples\n${series.map((s) => `${s.label}: ${pc(s.mean[i])}%, band ${pc(s.lo[i])}–${pc(s.hi[i])}%`).join("\n")}`;
    out.push(`<g class="group"${tipAttr(tipText)}><rect x="${a}" y="${m.t}" width="${b - a}" height="${h - m.t - m.b}" fill="transparent"/>
      <g class="pointer-events-none opacity-0 group-hover:opacity-100"><line x1="${x(n)}" x2="${x(n)}" y1="${m.t}" y2="${h - m.b}" stroke="var(--ink-2)" stroke-dasharray="3 3"/>
      ${series.map((s) => `<circle cx="${x(n)}" cy="${y(s.mean[i])}" r="4" fill="${s.color}" stroke="var(--surface)" stroke-width="2"/>`).join("")}</g></g>`);
  });
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="block select-none" role="img" aria-label="${esc(rates.map(([, label]) => label).join(", "))} against the number of samples">${out.join("")}</svg>`;
}

// A periodic table colored by value(el): a share (one pole, sequential) or a signed difference (two poles,
// diverging around a neutral). null leaves the element blank.
function periodic(value, tipOf, poles, short) {
  const vals = Object.fromEntries(SYMBOLS.map((el) => [el, value(el)]));
  const max = Math.max(1e-12, ...Object.values(vals).map((v) => Math.abs(v ?? 0)));
  const cell = (el) => {
    const v = vals[el];
    const [row, col] = PT[el];
    if (v == null) return `<div class="grid aspect-square place-content-center rounded-[3px] border border-line text-[9px] text-muted/70 sm:text-[11px]" style="grid-area:${row}/${col}">${el}</div>`;
    const t = Math.sqrt(Math.abs(v) / max);
    const bg = poles.length > 1 ? `color-mix(in oklab, ${v >= 0 ? poles[0] : poles[1]} ${Math.round(100 * t)}%, var(--track))` : `color-mix(in oklab, ${poles[0]} ${Math.round(8 + 92 * t)}%, var(--surface))`;
    return `<div class="grid aspect-square min-w-0 cursor-default place-content-center rounded-[3px] text-center leading-none hover:outline-2 hover:outline-ink" style="grid-area:${row}/${col};background:${bg};color:${t > 0.62 ? "#fff" : "var(--ink)"}"${tipAttr(tipOf(el))}><span class="text-[9px] font-semibold sm:text-[12px]">${el}</span><span class="mt-0.5 hidden text-[9px] opacity-80 md:block">${short(v)}</span></div>`;
  };
  const scale =
    poles.length > 1
      ? `linear-gradient(90deg, ${poles[1]}, var(--track), ${poles[0]})`
      : `linear-gradient(90deg, color-mix(in oklab, ${poles[0]} 8%, var(--surface)), ${poles[0]})`;
  return {
    max,
    html: `<div class="mx-auto grid max-w-[54rem] grid-cols-[repeat(18,minmax(0,1fr))] grid-rows-[repeat(7,auto)_0.5rem_auto_auto] gap-[2px]">${SYMBOLS.map(cell).join("")}
      <div class="grid place-content-center text-center text-[8px] text-muted sm:text-[10px]" style="grid-area:6/3">57–71</div><div class="grid place-content-center text-center text-[8px] text-muted sm:text-[10px]" style="grid-area:7/3">89–103</div></div>`,
    scale,
  };
}

const stSeg = (key, options, label) =>
  `<div class="inline-flex flex-wrap rounded-lg border border-line-2 bg-surface p-0.5 text-[12px]" role="group" aria-label="${esc(label)}">${options
    .map(([v, text, disabled]) => {
      const on = ST.o[key] === String(v);
      return `<button type="button" data-st="${key}" data-v="${v}" aria-pressed="${on}"${disabled ? " disabled" : ""} class="rounded-md px-2 py-0.5 font-semibold ${on ? "bg-brand-soft text-brand-ink" : "text-ink-2 hover:text-ink disabled:opacity-40 disabled:hover:text-ink-2"}">${text}</button>`;
    })
    .join("")}</div>`;
const stCard = ({ title, explain, controls = "", body, note = "", wide = false }) =>
  `<section class="min-w-0 rounded-2xl border border-line bg-surface p-4 sm:p-5${wide ? " lg:col-span-2" : ""}" aria-label="${esc(title)}">
    <div class="flex flex-wrap items-center justify-between gap-2"><h3 class="font-display text-[16px] font-semibold">${title}</h3><div class="flex flex-wrap gap-1.5">${controls}</div></div>
    ${explain ? `<p class="mt-1 text-[13px] text-ink-2">${explain}</p>` : ""}
    <div class="mt-3">${body}</div>
    ${note ? `<div class="mt-3 space-y-1 text-[12.5px] text-ink-2">${note}</div>` : ""}
  </section>`;
const hitsSeg = () => (ST.f === "hits" ? "" : stSeg("hits", [["0", "All"], ["1", "+ SUN, mSUN"]], "Discovered structures"));
// Every scored structure of d weighted by its SUN and mSUN flags under energy model g, whatever the filter.
const hitWeights = (d, g) => {
  const rows = [];
  const ws = [];
  for (let i = 0; i < d.n; i++) {
    const w = stWeight(d, i, ["sun", "msun"], g);
    if (w > 0) rows.push(i), ws.push(w);
  }
  return [rows, ws];
};
const HITS_NOTE = (what = "bars") => ` The SUN and mSUN ${what} are shares of each run's discovered structures, whatever the filter.`;
// With the SUN and mSUN toggle on, each run keeps its own colour: pale for all its structures, solid for the discovered ones.
const tint = (c) => `color-mix(in oklab, ${c} 50%, var(--surface))`;
const withHits = (series, foundOf, suffix = "") =>
  ST.o.hits !== "1" || ST.f === "hits"
    ? series
    : series.flatMap((s) => {
        const f = ["raw", "vs"].includes(s.key) && !ST.hide.has(s.key) ? foundOf(s.key === "vs" ? ST.B : ST.A) : null;
        return f?.n ? [{ ...s, color: tint(s.color), label: `${s.label}, all structures` }, { ...f, key: `found-${s.key}`, label: `${s.label}, SUN and mSUN${suffix}`, color: s.color }] : [s];
      });
const hasHits = (series) => series.some((s) => s.key.startsWith("found"));
const cardLegend = (series) =>
  `<div class="flex flex-wrap gap-x-4 gap-y-1">${series
    .filter((s) => !ST.hide.has(s.key) && s.n)
    .map((s) => `<span class="inline-flex items-center gap-1.5">${swatch(s)}<span class="text-ink">${esc(s.label)}</span></span>`)
    .join("")}</div>`;
const chart = (fn) => `<div data-chart="${ST.charts.push(fn) - 1}" class="min-w-0 overflow-hidden"></div>`;
const modelSeg = (key, label, mean = true) => stSeg(key, [...(mean ? [["mean", "Mean"]] : []), ...ST.F.energy_models.map((m) => [m, MODEL(m)])], label);

// ---- the cards

function elementShares(d, rows, ws) {
  const counts = {};
  let n = 0;
  rows.forEach((i, j) => {
    if (!d.C.formula[i]) return;
    const w = ws ? ws[j] : 1;
    n += w;
    for (const el of d.els[i]) counts[el] = (counts[el] ?? 0) + w;
  });
  return { n, counts, share: (el) => (n ? (counts[el] ?? 0) / n : 0) };
}

function elementsCard(rowsA, rowsB) {
  const A = ST.A;
  const main = elementShares(A, rowsA, stW(A, rowsA));
  const other = ST.B ? elementShares(ST.B, rowsB, stW(ST.B, rowsB)) : null;
  const T = stTrain();
  const train = T && { n: T.n, counts: T.elements, share: (el) => (T.elements[el] ?? 0) / T.n };
  if ((ST.o.el === "vs" && !other) || (ST.o.el === "train" && !train)) ST.o.el = "share";
  const nameA = stName(A.r, ST.B?.r);
  const pts = (v) => `${v >= 0 ? "+" : "−"}${pc(Math.abs(v))} points`;
  const extremes = (diff, present) => {
    const list = SYMBOLS.filter(present).map((el) => [el, diff(el)]);
    const fmt = (xs) => xs.map(([el, v]) => `${el} ${v >= 0 ? "+" : "−"}${pc(Math.abs(v))}`).join(", ") || "none";
    return [fmt(list.filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]).slice(0, 5)), fmt(list.filter(([, v]) => v < 0).sort((a, b) => a[1] - b[1]).slice(0, 5))];
  };
  let table;
  let explain;
  let note;
  let ends;
  if (ST.o.el === "share") {
    explain = "How often each element appears: the share of the structures that contain it.";
    table = periodic(
      (el) => (main.share(el) ? main.share(el) : null),
      (el) => `${el}\n${nameA}: ${pc(main.share(el))}% (${int(main.counts[el] ?? 0)})${other ? `\n${stName(ST.B.r, A.r)}: ${pc(other.share(el))}%` : ""}${train ? `\n${A.r.group} training set: ${pc(train.share(el))}%` : ""}`,
      ["var(--c1)"],
      (v) => pc(v, v < 0.1 ? 1 : 0),
    );
    ends = ["rare", `${pc(table.max)}%`];
    const top = Object.entries(main.counts).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([el, k]) => `${el} ${pc(k / main.n, 0)}%`);
    note = main.n ? `${int(main.n)} structures with a formula; ${Object.keys(main.counts).length} distinct elements. Most common: ${top.join(", ")}.` : "No structure in this selection has a formula.";
  } else if (ST.o.el === "vs" || ST.o.el === "train") {
    const vsTrain = ST.o.el === "train";
    const ref = vsTrain ? train : other;
    const nameB = vsTrain ? `the ${A.r.group} training set` : stName(ST.B.r, A.r);
    const diff = (el) => main.share(el) - ref.share(el);
    explain = `Frequency in ${esc(nameA)} minus frequency in ${esc(nameB)}, in percentage points: which elements ${vsTrain ? "the run uses more or less often than the data it learned from" : "each run uses more often"}.`;
    table = periodic(
      (el) => (main.share(el) || ref.share(el) ? diff(el) : null),
      (el) => `${el}\n${nameA}: ${pc(main.share(el))}%\n${nameB}: ${pc(ref.share(el))}%\nDifference: ${pts(diff(el))}`,
      ["var(--c1)", vsTrain ? "var(--ink-2)" : "var(--c2)"],
      (v) => `${v >= 0 ? "+" : "−"}${pc(Math.abs(v), 0)}`,
    );
    ends = [`more in ${esc(nameB)}`, `more in ${esc(nameA)}`];
    const [over, under] = extremes(diff, (el) => main.share(el) || ref.share(el));
    note = `<div><strong>More in ${esc(nameA)}:</strong> ${over}</div><div><strong>More in ${esc(nameB)}:</strong> ${under.replaceAll("−", "")}</div>`;
  } else {
    const scored = [];
    for (let i = 0; i < A.n; i++) if (A.statuses[A.C.status[i]] === "scored") scored.push(i);
    const hits = elementShares(A, scored, scored.map((i) => stWeight(A, i, ["sun", "msun"])));
    const all = elementShares(A, scored);
    const enrich = (el) => (hits.n ? hits.share(el) - all.share(el) : 0);
    explain = "Frequency among the discovered structures (SUN or mSUN) minus frequency among all scored ones: which elements discovery favours. Ignores the structure filter.";
    table = periodic(
      (el) => (hits.n && all.share(el) ? enrich(el) : null),
      (el) =>
        `${el}\nDiscovered: ${pc(hits.share(el))}% (${int(hits.counts[el] ?? 0)})\nAll scored: ${pc(all.share(el))}% (${int(all.counts[el] ?? 0)})\nDifference: ${pts(enrich(el))}\nDiscovery rate with ${el}: ${pc((hits.counts[el] ?? 0) / (all.counts[el] || 1))}%`,
      ["var(--f-energy)", "var(--f-diversity)"],
      (v) => `${v >= 0 ? "+" : "−"}${pc(Math.abs(v), 0)}`,
    );
    ends = ["less in discovered", "more in discovered"];
    const [over, under] = extremes(enrich, (el) => all.share(el) > 0);
    note = hits.n
      ? `<div>${int(hits.n)} discovered among ${int(all.n)} scored structures.</div><div><strong>More in discovered:</strong> ${over}</div><div><strong>Less in discovered:</strong> ${under}</div>`
      : "This run has no discovered structures.";
  }
  return stCard({
    title: "Elements",
    explain,
    controls: stSeg("el", [["share", "Frequency"], ["hits", "In discovered"], ["vs", "Versus the other run", !other], ["train", "Versus the training set", !train]], "Element map"),
    body: `${table.html}<div class="mt-3 flex items-center justify-center gap-2 text-[12px] text-muted"><span>${ends[0]}</span><span class="h-2 w-36 rounded-full" style="background:${table.scale}"></span><span>${ends[1]}</span></div>`,
    note,
    wide: true,
  });
}

function spaceGroupCard(rowsA, rowsB) {
  const { sg, tol } = ST.o;
  const col = sg === "raw" ? (tol === "0.1" ? "space_group" : "space_group_001") : tol === "0.1" ? `relaxed_space_group_${sg}` : `relaxed_space_group_001_${sg}`;
  const of = (d, rows, ws) => binInts(rows.map((i) => d.C[col]?.[i] ?? null), 230, ws);
  const pick = (d) => {
    const rows = stRows(d, sg);
    return of(d, rows, stW(d, rows, sg));
  };
  const raw = pick(ST.A);
  const T = stTrain();
  const series = withHits(stSeries(raw, null, ST.B && pick(ST.B), T && binCounts(T[tol === "0.1" ? "space_group" : "space_group_001"], 230)), (d) => of(d, ...hitWeights(d, sg)));
  for (const s of series) s.bar = true;
  const zoom = ST.o.zoom === "all" ? null : +ST.o.zoom;
  const from = zoom == null ? 0 : firstOf(zoom) - 1;
  const to = zoom == null ? 230 : SYSTEMS[zoom][1];
  const shown = series.filter((s) => !ST.hide.has(s.key));
  const which = sg === "raw" ? "raw structures" : `structures relaxed by ${MODEL(sg)}`;
  const top = raw.counts.map((c, k) => [k + 1, c]).filter(([, c]) => c).sort((a, b) => b[1] - a[1]).slice(0, 3);
  const systems = (s) => SYSTEMS.map(([, last], k) => s.counts.slice(firstOf(k) - 1, last).reduce((a, b) => a + b, 0) / (s.n || 1));
  const sys = shown.map((s) => [s, systems(s)]);
  return stCard({
    title: "Space groups",
    explain: `Share of the ${which} per space group, at ${tol} Å symmetry tolerance, with the crystal systems along the top. Click a crystal system to zoom in.`,
    controls: `${stSeg("sg", [["raw", "Raw"], ...ST.F.energy_models.map((m) => [m, MODEL(m)])], "Structures")}${stSeg("tol", [["0.1", "0.1 Å"], ["0.01", "0.01 Å"]], "Symmetry tolerance")}${stSeg("scale", [["sqrt", "√"], ["linear", "Linear"]], "Scale")}${hitsSeg()}`,
    body: chart((w) => {
      const bin = (w - 54) / (to - from);
      const labels = [];
      const apart = Math.max(zoom == null ? 12 : 1, Math.ceil((zoom == null ? 76 : 58) / bin));
      const pick = (s, count) => {
        if (!s || ST.hide.has(s.key)) return;
        const order = s.shares.map((_, k) => k).filter((k) => k >= from && k < to && s.shares[k] > 0).sort((a, b) => s.shares[b] - s.shares[a]);
        let added = 0;
        for (const k of order) {
          if (added === count) break;
          if (labels.every((l) => Math.abs(l.bin - k) > apart)) labels.push({ bin: k, svg: zoom == null ? `${k + 1} ${sgSvg(k + 1)}` : sgSvg(k + 1) }), added++;
        }
      };
      pick(series[0], zoom == null ? 4 : 4);
      pick(series.find((s) => s.key === "found"), 2);
      const every = Math.max(1, Math.ceil(28 / bin));
      return histogram(w, {
        title: "Histogram of space groups",
        nb: 230,
        from,
        to,
        h: 300,
        bars: true,
        sqrt: ST.o.scale === "sqrt",
        series,
        bands: true,
        labels,
        binLabel: (k) => `${k + 1} ${sgPlain(k + 1)} · ${SYSTEMS[systemOf(k + 1)][0]}`,
        ticks:
          zoom == null
            ? [1, 16, 75, 143, 168, 195, 230].map((g) => ({ pos: g - 0.5, label: g }))
            : Array.from({ length: to - from }, (_, k) => from + k).filter((k) => (k - from) % every === 0).map((k) => ({ pos: k + 0.5, label: k + 1 })),
        xTitle: zoom == null ? "space group number" : `space group number, ${SYSTEMS[zoom][0]}`,
      });
    }),
    note: `<div class="flex flex-wrap gap-x-4 gap-y-1">${shown.map((s) => `<span class="inline-flex items-center gap-1.5">${swatch(s)}${esc(s.label)}</span>`).join("")}</div>
      <div class="mt-1 grid gap-x-6 gap-y-1 sm:grid-cols-[auto_1fr]">${SYSTEMS.map(
      ([label], k) =>
        `<span class="text-ink-2">${label}</span><span class="flex flex-col gap-0.5">${sys
          .map(([s, v]) => `<span class="flex items-center gap-2"${tipAttr(`${label}\n${s.label}: ${pc(v[k])}%`)}><span class="h-2 rounded-full" style="width:${Math.max(0.5, 60 * v[k])}%;background:${s.color}"></span><span class="num text-[12px] text-ink-2">${pc(v[k])}%</span></span>`)
          .join("")}</span>`,
    ).join("")}</div>
      <div>${raw.n ? `${int(raw.n)} structures in the selection have a space group; most common ${top.map(([g, c]) => `${g} ${esc(sgPlain(g))} (${pc(c / raw.n)}%)`).join(", ")}.` : "No structure in this selection has a space group."}${hasHits(series) ? HITS_NOTE() : ""}</div>${hasHits(series) ? cardLegend(series) : ""}`,
    wide: true,
  });
}

// The run's 15 most common structure types, by anonymous formula or Wyckoff prototype (labelled by build_data.py), with the
// other run, the discovered structures and the training set on the same types.
function typesCard(rowsA, rowsB) {
  const { ty, tys, th } = ST.o;
  const col = ty === "anon" ? "type_anon" : `type_${tys}`;
  if (!ST.A.C[col]) return "";
  const T = stTrain();
  const ref = T?.[ty === "anon" ? "formula_types" : "prototypes"];
  const tally = (d, rows) => {
    const k = {};
    let n = 0;
    for (const i of rows) {
      const x = d.C[col]?.[i];
      if (x) (k[x] = (k[x] ?? 0) + 1), n++;
    }
    return { k, n };
  };
  const share = (t) => (x) => (t.n ? (t.k[x] ?? 0) / t.n : 0);
  const a = tally(ST.A, rowsA);
  const top = Object.entries(a.k).sort((x, y) => y[1] - x[1]).slice(0, 15).map(([x]) => x);
  const series = stSeries({ share: share(a) }, null, ST.B && { share: share(tally(ST.B, rowsB)) }, ref && { share: share({ k: ref, n: T.n }) });
  if (th === "1") {
    const found = tally(ST.A, rowsA.filter((i) => ST.A.C.sun[i] === 1 || ST.A.C.msun[i] === 1));
    if (found.n) series.splice(1, 0, { key: "found", label: `${stName(ST.A.r, ST.B?.r)}: SUN and mSUN`, color: "var(--c5)", share: share(found) });
  }
  const shown = series.filter((s) => !ST.hide.has(s.key));
  const max = Math.max(0, ...top.flatMap((x) => shown.map((s) => s.share(x)))) || 1;
  // The training set is a dashed outline on the run's own line, as over the histogram bars.
  const train = shown.find((s) => s.outline);
  const width = (s, x) => Math.max(0.5, (100 * s.share(x)) / max);
  const bar = (s, x, first) =>
    `<span class="flex items-center gap-2"${tipAttr(`${x}\n${[s, ...(first && train ? [train] : [])].map((t) => `${t.label}: ${pc(t.share(x))}%`).join("\n")}`)}><span class="relative flex h-3 shrink-0 items-center" style="width:75%"><span class="h-2 rounded-full" style="width:${width(s, x)}%;background:${s.color}"></span>${first && train ? `<span class="pointer-events-none absolute top-0 left-0 h-3 rounded-sm" style="width:${width(train, x)}%;border:1.5px dashed ${train.color}"></span>` : ""}</span><span class="num text-[12px] text-ink-2">${pc(s.share(x))}%${first && train ? ` <span class="text-muted">vs ${pc(train.share(x))}%</span>` : ""}</span></span>`;
  const unseen = ref && a.n ? Object.entries(a.k).reduce((c, [x, v]) => c + (ref[x] ? 0 : v), 0) / a.n : null;
  const which = tys === "raw" ? "raw structures" : `structures relaxed by ${MODEL(tys)}`;
  return stCard({
    title: "Structure types",
    explain:
      ty === "anon"
        ? "The run's 15 most common anonymous formulas as shares of its structures, so ABC2 is any compound of three elements in a 1 to 1 to 2 ratio."
        : `The run's 15 most common Wyckoff prototypes of the ${which} at 0.1 Å, as shares of those structures, so 225:a.b.c is space group 225 with one element on each of the a, b and c sites.`,
    controls: `${stSeg("ty", [["proto", "Prototype"], ["anon", "Anonymous formula"]], "Structure type")}${ty === "proto" ? stSeg("tys", [["raw", "Raw"], ...ST.F.energy_models.map((m) => [m, MODEL(m)])], "Structures") : ""}${stSeg("th", [["0", "All"], ["1", "+ SUN, mSUN"]], "Discovered structures")}`,
    body: `<div class="grid gap-x-6 gap-y-1.5 sm:grid-cols-[auto_1fr]">${top.map((x) => `<code class="text-[12px] text-ink-2">${esc(x)}</code><span class="flex flex-col gap-0.5">${shown.filter((s) => !s.outline).map((s, j) => bar(s, x, j === 0)).join("")}</span>`).join("")}</div>`,
    note: `${int(Object.keys(a.k).length)} distinct types over ${int(a.n)} structures.${unseen == null ? "" : ` ${pc(unseen)}% of them have a type that is not in the ${esc(ST.A.r.group)} training set.`}`,
    wide: true,
  });
}

function energyCard(kind, rowsA, rowsB) {
  const isHull = kind === "ehull";
  const model = ST.o[isHull ? "ehull" : "form"];
  const values = (d, rows, relaxed) => rows.map(stEnergy(d, kind, model, relaxed));
  const ra = stRows(ST.A, model);
  const rb = ST.B ? stRows(ST.B, model) : [];
  const wa = stW(ST.A, ra, model);
  const wb = ST.B ? stW(ST.B, rb, model) : null;
  const raw = values(ST.A, ra, false);
  const rel = values(ST.A, ra, true);
  const hasRel = rel.some((v) => v != null);
  const other = ST.B ? values(ST.B, rb, false) : null;
  const [lo, hi] = isHull ? [-0.2, 1.0] : niceRange([...raw, ...(hasRel ? rel : []), ...(other ?? [])], 0.005, 0.995, 0.5);
  const nb = isHull ? 60 : 50;
  const series = stSeries(binFloats(raw, lo, hi, nb, wa), hasRel && binFloats(rel, lo, hi, nb, wa), other && binFloats(other, lo, hi, nb, wb));
  const pos = (v) => ((v - lo) / (hi - lo)) * nb;
  const lists = { raw: [raw, wa], relaxed: [rel, wa], vs: [other, wb] };
  const summary = ([vals, ws]) => {
    let n = 0;
    let s = 0;
    let st = 0;
    let ms = 0;
    vals.forEach((x, j) => {
      if (x == null) return;
      n += ws[j];
      s += ws[j] * x;
      if (x <= 0) st += ws[j];
      else if (x <= 0.1) ms += ws[j];
    });
    if (!n) return "no structure in the selection has a value";
    if (!isHull) return `mean ${minus(nf(s / n, 3))} eV/atom over ${int(n)} structures`;
    return `${pc(st / n)}% stable · ${pc(ms / n)}% metastable · ${pc((n - st - ms) / n)}% above 0.1, of ${int(n)} with a value`;
  };
  const step = isHull ? 0.2 : hi - lo > 6 ? 1 : 0.5;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push({ pos: pos(v), label: minus(nf(v, step < 1 ? 1 : 0)) });
  return stCard({
    title: isHull ? "Energy above hull" : "Formation energy",
    explain: isHull ? "Distance from the reference convex hull: stable at or below 0, metastable up to 0.1 eV/atom." : "Lower is more strongly bound relative to the elements.",
    controls: modelSeg(isHull ? "ehull" : "form", "Energy model"),
    body: chart((w) =>
      histogram(w, {
        title: `Histogram of the ${isHull ? "energy above hull" : "formation energy"}`,
        nb,
        series,
        binLabel: (b) => `${minus(nf(lo + (b * (hi - lo)) / nb, 2))} to ${minus(nf(lo + ((b + 1) * (hi - lo)) / nb, 2))} eV/atom`,
        ticks,
        xTitle: `${isHull ? "energy above hull" : "formation energy"} (eV/atom)${model === "mean" ? "" : `, ${MODEL(model)}`}`,
        marks: isHull ? [{ pos: pos(0), label: "stable ≤ 0", left: true }, { pos: pos(0.1), label: "≤ 0.1 metastable" }] : [],
        zone: isHull ? [pos(0), pos(0.1)] : null,
      }),
    ),
    note: `${series.filter((s) => !ST.hide.has(s.key)).map((s) => keyed(s, summary(lists[s.key]))).join("")}
      ${outside(series, isHull ? "−0.2" : minus(nf(lo, 1)), isHull ? "1.0" : minus(nf(hi, 1)))}
      ${isHull ? `<div class="text-muted">Shares of the structures with a value; metastable here leaves out the stable ones. The leaderboard's metastable rate includes them and counts all attempts. ${model === "mean" ? "Mean: over the energy models, when at least two have a value." : ""}</div>` : `<div class="text-muted">Range drawn: the central 99% of every series' values.</div>`}`,
  });
}

function countCard(kind, rowsA, rowsB) {
  const sites = kind === "sites";
  if (!ST.A.C.n_sites_primitive) ST.o.cell = "sub";
  const prim = sites && ST.o.cell === "prim";
  const of = (d) => (i) => (sites ? d.C[prim ? "n_sites_primitive" : "n_sites"]?.[i] ?? null : d.C.formula[i] ? d.els[i].length : null);
  const a = rowsA.map(of(ST.A));
  const b = ST.B ? rowsB.map(of(ST.B)) : null;
  const present = [...a, ...(b ?? [])].filter((v) => v != null).sort((x, y) => x - y);
  const last = sites ? Math.min(80, Math.max(4, present.length ? quantile(present, 0.995) : 4)) : Math.min(12, Math.max(5, present.at(-1) ?? 5));
  const wa = stW(ST.A, rowsA);
  const T = stTrain();
  const base = stSeries(binInts(a, last, wa), null, b && binInts(b, last, stW(ST.B, rowsB)), T && binCounts(T[sites ? (prim ? "sites_primitive" : "sites") : "n_elements"] ?? T.sites, last));
  const series = withHits(base, (d) => {
    const [rows, ws] = hitWeights(d);
    return binInts(rows.map(of(d)), last, ws);
  });
  for (const s of series) s.bar = true;
  const step = sites ? [1, 2, 5, 10, 20].find((s) => last / s <= 10) : 1;
  let n = 0;
  let sum = 0;
  a.forEach((v, j) => {
    if (v != null) (n += wa[j]), (sum += wa[j] * v);
  });
  const NAMES = ["unary", "binary", "ternary", "quaternary", "quinary", "senary", "septenary", "octonary"];
  return stCard({
    title: sites ? "Sites per cell" : "Elements per structure",
    explain: sites ? `Atoms in the ${prim ? "primitive" : "unit"} cell of the raw structure.` : "Distinct elements in the formula.",
    controls: `${sites ? stSeg("cell", [["prim", "Primitive cell", !ST.A.C.n_sites_primitive], ["sub", "As submitted"]], "Cell") : ""}${hitsSeg()}`,
    body: chart((w) =>
      histogram(w, {
        title: `Histogram of ${sites ? "sites per cell" : "elements per structure"}`,
        nb: last,
        bars: true,
        series,
        h: 210,
        binLabel: (k) => (sites ? `${k + 1} site${k ? "s" : ""}` : `${k + 1} element${k ? "s" : ""}${NAMES[k] ? `, ${NAMES[k]}` : ""}`),
        ticks: Array.from({ length: last }, (_, k) => k + 1).filter((v) => v === 1 || v % step === 0).map((v) => ({ pos: v - 0.5, label: v })),
        xTitle: sites ? "sites in the cell" : "distinct elements",
      }),
    ),
    note: `<div>${n ? (sites ? `Mean ${nf(sum / n, 1)} sites over ${int(n)} structures.` : `Mean ${nf(sum / n, 2)} elements over ${int(n)} structures with a formula.`) : "Nothing to draw in this selection."}${hasHits(series) ? HITS_NOTE() : ""}</div>${hasHits(series) ? cardLegend(series) : ""}${outside(series, "1", `${last}`)}`,
  });
}

// LeMat-Bulk reference phases in each structure's own chemical system, in one energy model's hull (build_data.py),
// against the number of elements: a grid shaded by the share of the structures, of the SUN and mSUN ones, or by the
// SUN and mSUN rate inside the cell. Weighted as the page filter judges energy model m's structures, relaxed or raw.
const HULL_BINS = ["0", "1", "2–3", "4–7", "8–15", "16–31", "32+"];
const HULL_ROWS = [6, 5, 4, 3, 2, 1];
const HULL_MIN = 20;
const HULL_NOTES = {
  all: "Each cell is the share of all the structures that fall in it.",
  found: "Each cell is the share of the SUN and mSUN structures that fall in it.",
  rate: `Each cell is the share of the structures in that cell that are SUN or mSUN, e.g. 90% means 9 in 10 of them were discovered. Cells with fewer than ${HULL_MIN} structures are left blank.`,
};
function hullCard() {
  const m = ST.o.hm;
  const key = `hull_refs_${m}`;
  if (!ST.A.C[key]) return "";
  const filter = ST_FILTERS.find(([k]) => k === ST.f);
  const mode = ST.f !== "hits" && ["found", "rate"].includes(ST.o.hh) ? ST.o.hh : "all";
  const tally = (d) => {
    const t = { all: Array(42).fill(0), found: Array(42).fill(0), n: 0, h: 0 };
    for (const i of stRows(d, m)) {
      const v = d.C[key][i];
      if (v == null || !d.els[i].length) continue;
      const k = 7 * (Math.min(6, d.els[i].length) - 1) + (v === 0 ? 0 : Math.min(6, Math.floor(Math.log2(v)) + 1));
      const [w, h] = [stWeight(d, i, filter[3], m), stWeight(d, i, ["sun", "msun"], m)];
      t.all[k] += w;
      t.n += w;
      t.found[k] += h;
      t.h += h;
    }
    return t;
  };
  const sum = (xs, ks) => ks.reduce((s, k) => s + xs[k], 0);
  const value = (t, ks) => {
    const [all, found] = [sum(t.all, ks), sum(t.found, ks)];
    return mode === "all" ? (t.n ? all / t.n : null) : mode === "found" ? (t.h ? found / t.h : null) : all >= HULL_MIN ? found / all : null;
  };
  const A = tally(ST.A);
  const B = ST.B?.C[key] ? tally(ST.B) : null;
  const max = mode === "rate" ? 1 : Math.max(1e-12, ...[A, B].flatMap((t) => (t ? Array.from({ length: 42 }, (_, k) => value(t, [k]) ?? 0) : [])));
  const grid = (t, name, color) => {
    const cell = (k) => {
      const [e, x] = [Math.floor(k / 7) + 1, k % 7];
      const v = value(t, [k]);
      const tip = `${e === 6 ? "6 or more" : e} element${e > 1 ? "s" : ""}, ${HULL_BINS[x]} reference phase${x === 1 ? "" : "s"}\n${name}: ${pc(t.n ? t.all[k] / t.n : 0)}% of the structures (${int(t.all[k])})\nSUN and mSUN: ${pc(t.h ? t.found[k] / t.h : 0)}% of them (${int(t.found[k])})${t.all[k] ? `\nSUN and mSUN rate here: ${pc(t.found[k] / t.all[k])}%` : ""}`;
      if (!v) return `<div class="rounded-md border border-line" style="height:2.6rem"${t.all[k] ? tipAttr(tip) : ""}></div>`;
      const s = mode === "rate" ? v : Math.sqrt(v / max);
      return `<div class="grid min-w-0 cursor-default place-content-center rounded-md text-center leading-none hover:outline-2 hover:outline-ink" style="height:2.6rem;background:color-mix(in oklab, ${color} ${Math.round(8 + 92 * s)}%, var(--surface));color:${s > 0.62 ? "#fff" : "var(--ink)"}"${tipAttr(tip)}><span class="num text-[11px] font-semibold sm:text-[12px]">${v >= 0.005 ? `${pc(v, 0)}%` : ""}</span></div>`;
    };
    const total = (ks, side) => `<div class="num grid place-content-center text-[11px] text-muted ${side}">${value(t, ks) >= 0.005 ? `${pc(value(t, ks), 0)}%` : ""}</div>`;
    return `<div class="min-w-0">${B ? `<div class="mb-2 text-center text-[12px] font-semibold text-ink-2">${esc(name)}</div>` : ""}
      <div class="grid" style="grid-template-columns:auto repeat(7,minmax(0,1fr)) 2.4rem;gap:3px">
        <div></div>${HULL_BINS.map(() => "<div></div>").join("")}<div class="pl-1 text-center text-[11px] text-muted">all</div>
        ${HULL_ROWS.map((e) => `<div class="grid place-content-center pr-1 text-[11px] text-muted">${e === 6 ? "6+" : e}</div>${HULL_BINS.map((_, x) => cell(7 * (e - 1) + x)).join("")}${total(HULL_BINS.map((_, x) => 7 * (e - 1) + x), "pl-1")}`).join("")}
        <div class="grid place-content-center pr-1 pt-1 text-[11px] text-muted">all</div>${HULL_BINS.map((_, x) => total(HULL_ROWS.map((e) => 7 * (e - 1) + x), "pt-1")).join("")}<div></div>
        <div></div>${HULL_BINS.map((label) => `<div class="text-center text-[11px] text-muted" style="white-space:nowrap">${label}</div>`).join("")}<div></div>
      </div></div>`;
  };
  const zero = HULL_ROWS.map((e) => 7 * (e - 1));
  const judged = S.relax === false || !ST.A.C.r_sun_orb ? "raw" : `by ${MODEL(m)}`;
  return stCard({
    title: "Elements and reference phases",
    explain: `Each structure placed by its number of distinct elements and by the LeMat-Bulk phases in its own chemical system in the ${MODEL(m)} hull. With 0 reference phases, its hull is built from lower-order phases only, so its stability rests on how complete LeMat-Bulk is there.`,
    controls: `${modelSeg("hm", "Energy model", false)}${ST.f === "hits" ? "" : stSeg("hh", [["all", "Structures"], ["found", "Discovered"], ["rate", "Discovery rate"]], "Cell shading")}`,
    body: `<div class="mx-auto flex items-center gap-1${B ? "" : " max-w-[54rem]"}"><div class="text-[11px] text-muted" style="writing-mode:vertical-rl;transform:rotate(180deg)">distinct elements</div>
      <div class="grid min-w-0 flex-1 gap-6${B ? " sm:grid-cols-2" : ""}">${grid(A, stName(ST.A.r, ST.B?.r), "var(--c1)")}${B ? grid(B, stName(ST.B.r, ST.A.r), "var(--c2)") : ""}</div></div>
      <div class="mt-1 text-center text-[11px] text-muted">reference phases in the chemical system</div>
      <div class="mt-3 flex flex-wrap items-center justify-center gap-x-6 gap-y-1 text-[12px] text-muted">${[["var(--c1)", ST.A], ...(B ? [["var(--c2)", ST.B]] : [])]
        .map(([c, d]) => `<span class="inline-flex items-center gap-2">${B ? `<span class="text-ink">${esc(stName(d.r, d === ST.A ? ST.B?.r : ST.A.r))}</span>` : ""}<span>0%</span><span class="h-2 w-36 rounded-full" style="background:linear-gradient(90deg, color-mix(in oklab, ${c} 8%, var(--surface)), ${c})"></span><span>${pc(max, 0)}%</span></span>`)
        .join("")}</div>`,
    note: `<div>${HULL_NOTES[mode]}</div><div>${pc(A.n ? sum(A.all, zero) / A.n : 0)}% of the ${filter[1].replace("All ", "").toLowerCase()} structures${A.h && ST.f !== "hits" ? ` and ${pc(sum(A.found, zero) / A.h)}% of the SUN and mSUN ones (${judged})` : ""} are in a chemical system with no reference phase.</div>`,
    wide: true,
  });
}

function displacementCard(rowsA, rowsB) {
  const m = ST.o.rmsd;
  const ra = stRows(ST.A, m);
  const rb = ST.B ? stRows(ST.B, m) : [];
  const a = ra.map((i) => ST.A.C[`rmsd_${m}`]?.[i] ?? null);
  const b = ST.B ? rb.map((i) => ST.B.C[`rmsd_${m}`]?.[i] ?? null) : null;
  const [, hi] = niceRange([...a, ...(b ?? [])], 0, 0.99, 0.1);
  const nb = 40;
  const series = withHits(
    stSeries(binFloats(a, 0, hi, nb, stW(ST.A, ra, m)), null, b && binFloats(b, 0, hi, nb, stW(ST.B, rb, m))),
    (d) => {
      const [rows, ws] = hitWeights(d, m);
      return binFloats(rows.map((i) => d.C[`rmsd_${m}`]?.[i] ?? null), 0, hi, nb, ws);
    },
    ` by ${MODEL(m)}`,
  );
  const conv = ra.map((i) => ST.A.C[`converged_${m}`]?.[i]).filter((v) => v != null);
  const un = conv.filter((v) => v === 0).length;
  const step = hi > 1.2 ? 0.5 : hi > 0.5 ? 0.2 : 0.1;
  const ticks = [];
  for (let v = 0; v <= hi + 1e-9; v += step) ticks.push({ pos: (v / hi) * nb, label: nf(v, 1) });
  return stCard({
    title: "Displacement",
    explain: "How far relaxation by each energy model moved the atoms (RMSD); small means the structure was already near a minimum.",
    controls: `${modelSeg("rmsd", "Energy model", false)}${hitsSeg()}`,
    body: chart((w) =>
      histogram(w, { title: `Histogram of the displacement, ${MODEL(m)}`, nb, series, binLabel: (k) => `${nf((k * hi) / nb, 3)} to ${nf(((k + 1) * hi) / nb, 3)} Å`, ticks, xTitle: `displacement on relaxation, ${MODEL(m)} (Å)` }),
    ),
    note: `<div>${conv.length ? `${pc(un / conv.length)}% of ${int(conv.length)} relaxations by ${MODEL(m)} in the selection did not converge (${int(un)}).` : "No convergence recorded for this selection."}${hasHits(series) ? HITS_NOTE("steps") : ""}</div>${hasHits(series) ? cardLegend(series) : ""}${outside(series, "0", `${nf(hi, 1)} Å`)}`,
    wide: true,
  });
}

function classOf(d, i, m = "raw") {
  const C = d.C;
  const f = (k) => C[m === "raw" ? k : `r_${k}_${m}`][i];
  if (d.statuses[C.status[i]] !== "scored" || f("valid") === 0) return "failed";
  if (f("sun") === 1) return "sun";
  if (f("msun") === 1) return "msun";
  if (f("sun") == null || f("msun") == null || f("unique") == null) return "unknown";
  if (f("unique") === 0) return "duplicate";
  if (f("novel") == null) return "unknown";
  return f("novel") === 0 ? "known" : "novel";
}
function attemptsCard() {
  const tally = (d) => {
    const k = Object.fromEntries(ATTEMPT_CLASSES.map(([c]) => [c, 0]));
    const ms = S.relax === false || !d.C.r_sun_orb ? ["raw"] : SV_MODELS;
    for (let i = 0; i < d.n; i++) for (const m of ms) k[classOf(d, i, m)] += 1 / ms.length;
    return k;
  };
  const runs = [ST.A, ST.B].filter(Boolean).map((d) => ({ d, k: tally(d) }));
  const bar = ({ d, k }) =>
    `<div class="flex h-4 w-full gap-[2px] overflow-hidden rounded-full">${ATTEMPT_CLASSES.filter(([c]) => k[c])
      .map(([c, label, style, note]) => `<div class="${style ? "" : "hatch "}h-full min-w-[2px]" style="flex:${k[c]} 1 0;${style}"${tipAttr(`${label}: ${int(k[c])} (${pc(k[c] / d.n)}%)\n${note}`)}></div>`)
      .join("")}</div>`;
  return stCard({
    title: "Every attempt, by outcome",
    explain: "Every attempt in exactly one class, the first that applies: invalid or failed, then SUN, mSUN, duplicate, known, novel but not discovered. Only SUN and mSUN earn points. Shares are of all attempts, whatever the filter. With relaxed scores each energy model sorts the attempt by its own relaxed structure, and each verdict counts a third.",
    body: `<div class="space-y-3">${runs.map((x) => `<div>${runs.length > 1 ? `<div class="mb-1 text-[13px] font-semibold">${esc(stName(x.d.r, (x.d === ST.A ? ST.B : ST.A).r))}</div>` : ""}${bar(x)}</div>`).join("")}</div>
      <ul class="mt-3 grid grid-cols-2 gap-x-6 gap-y-1.5 text-[13px] sm:grid-cols-4 lg:grid-cols-7">${ATTEMPT_CLASSES.map(
        ([c, label, style, note]) =>
          `<li class="flex items-start gap-2"${tipAttr(`${label}\n${note}`)}><span class="${style ? "" : "hatch "}mt-1 size-2.5 shrink-0 rounded-sm" style="${style}"></span><span><span class="font-semibold">${label}</span><br>${runs
            .map(({ d, k }, j) => `<span class="num ${j ? "text-muted" : "text-ink-2"}">${pc(k[c] / d.n)}%</span><span class="num text-muted"> · ${int(k[c])}</span>`)
            .join("<br>")}</span></li>`,
      ).join("")}</ul>`,
    wide: true,
  });
}

// ---- sections

// Each relaxed metric: its raw value, the relaxed mean and each energy model's, rates in percent of all attempts.
function stRelaxedRows(d) {
  const S = d.summary;
  const rate = (keys, den) => (keys.some((k) => S[k] == null) || !S[den] ? null : (100 * keys.reduce((s, k) => s + S[k], 0)) / S[den]);
  const val = (c, key) => (S[key] == null ? null : c.kind === "rate" ? 100 * S[key] : S[key]);
  return ST.F.relaxed.map((c) => [c, c.kind === "rate" ? rate(c.keys, c.denominator) : S[c.keys[0]], val(c, c.key), ...ST.F.energy_models.map((m) => val(c, c.models[m]))]);
}
function stRelaxed(d) {
  if (!ST.F.relaxed.some((c) => d.summary[c.key] != null)) return `<p class="text-[14px] text-muted">This run has no values of relaxed structures.</p>`;
  const text = (c, v) => (v == null ? '<span class="text-muted">—</span>' : c.kind === "rate" ? `${nf(v, 2)}%` : minus(nf(v, 3)));
  const th = "px-3 py-2 text-right font-semibold whitespace-nowrap";
  return `<div class="overflow-x-auto"><table class="w-full min-w-[36rem] text-[14px]">
    <thead class="border-b border-line text-[12px] text-ink-2"><tr><th scope="col" class="py-2 pr-3 text-left font-semibold">Metric</th><th scope="col" class="${th}">Raw</th><th scope="col" class="${th} text-ink">Relaxed, mean</th>${ST.F.energy_models.map((m) => `<th scope="col" class="${th}">${MODEL(m)}</th>`).join("")}</tr></thead>
    <tbody>${stRelaxedRows(d)
      .map(
        ([c, raw, mean, ...ms]) => `<tr class="border-b border-line last:border-0">
      <th scope="row" class="py-2 pr-3 text-left font-normal">${esc(c.label)}${c.provisional ? `<sup class="cursor-help pl-0.5 text-brand-ink"${tipAttr(PROVISIONAL)}>†</sup>` : ""}${c.kind === "rate" ? "" : ` <span class="text-[12px] text-muted">${esc(c.unit)}</span>`}</th>
      <td class="num px-3 text-right text-ink-2">${text(c, raw)}</td>
      <td class="num px-3 text-right font-semibold">${text(c, mean)}</td>
      ${ms.map((v) => `<td class="num px-3 text-right text-ink-2">${text(c, v)}</td>`).join("")}</tr>`,
      )
      .join("")}</tbody></table></div>
    <p class="mt-3 text-[12.5px] text-muted">Rates are shares of all attempts. <span class="text-brand-ink">†</span> ${PROVISIONAL}</p>`;
}

function stCurves(d) {
  const c = d.curves;
  const geos = Object.keys(GEOMETRY_LABEL).filter((g) => c.geometries[g]);
  if (!geos.includes(ST.o.curve)) ST.o.curve = geos[0];
  const at = c.grid.length - 1;
  const g = c.geometries[ST.o.curve];
  const rates = g.sun_msun ? [...CURVE_RATES, ...SUN_CURVE] : CURVE_RATES;
  const legend = (rates) => `<div class="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-[13px]">${rates.map(([k, label, color]) => `<span class="inline-flex items-center gap-1.5">${swatch({ color, fill: true })}<span class="font-semibold">${label}</span> <span class="num text-ink-2">${pc(g[k].mean[at])}% at ${int(c.grid[at])}</span></span>`).join("")}</div>`;
  return card(
    `<div class="flex flex-wrap items-start justify-between gap-2"><div>${h2("Sample size", "How the rates change with the number of samples drawn.")}</div>${stSeg("curve", geos.map((k) => [k, GEOMETRY_LABEL[k]]), "Structures")}</div>
    ${legend(rates)}
    <div class="mt-2">${chart((w) => curveChart(w, c, ST.o.curve, rates))}</div>
    <p class="mt-2 text-[12.5px] text-muted">Rates are shares of all attempts. Each point averages exactly over every subset of that size drawn from the ${int(c.n_attempts)} evaluated attempts; the band is the spread to expect from a fresh batch of that size, ±${c.settings?.z ?? 1.96} standard deviations. Novel is flat because each sample's novelty is decided on its own, against a fixed reference. Rates are on a log scale, so a line that loses a tenth of its value drops by the same height wherever it sits.${g.sun_msun ? " SUN + mSUN falls with more samples only when the run repeats its own discoveries." : ""}</p>`,
    "mt-5",
  );
}

function stStatus(d) {
  const { C, n } = d;
  const S = d.summary;
  const out = [];
  const warn = [];
  const row = (label, k, sub) =>
    `<tr class="${sub ? "" : "border-t border-line"}"><th scope="row" class="py-1.5 pr-3 text-left ${sub ? "pl-5 font-normal text-ink-2" : "font-semibold"}">${label}</th><td class="num px-3 text-right">${int(k)}</td><td class="num px-3 text-right text-ink-2">${pc(k / n)}%</td><td class="w-2/5 min-w-24 py-1.5"><div class="h-2 rounded-full bg-track"><div class="h-full rounded-full ${sub ? "bg-peer" : "bg-brand"}" style="width:${(100 * k) / n}%"></div></div></td></tr>`;
  const tally = (col, names, only = () => true) => {
    const t = new Map();
    for (let i = 0; i < n; i++) if (col[i] && only(i)) t.set(names[col[i]], (t.get(names[col[i]]) ?? 0) + 1);
    return [...t].sort((a, b) => b[1] - a[1]);
  };
  const reasons = (t) => t.forEach(([r, k]) => out.push(row(esc(r), k, true)));
  for (const s of [...new Set([...Object.keys(ST.F.statuses), ...d.statuses])]) {
    const idx = d.statuses.indexOf(s);
    let k = 0;
    if (idx >= 0) for (let i = 0; i < n; i++) k += C.status[i] === idx;
    if (S[`n_${s}`] != null && S[`n_${s}`] !== k) warn.push(`${s}: ${int(k)} attempts, summary ${int(S[`n_${s}`])}`);
    out.push(row(`<code class="text-[13px]">${esc(s)}</code> <span class="font-normal text-muted">${esc(ST.F.statuses[s] ?? "")}</span>`, k));
    if (idx >= 0) reasons(tally(C.reason, d.reasons, (i) => C.status[i] === idx));
  }
  const groups = [...ST.F.energy_models.map((m) => [C[`relaxed_reason_${m}`], d.relaxedReasons, `Left out of the relaxed metrics, ${MODEL(m)}`]), [C.raw_reason, d.reasons, "Submitted, beyond the plausibility limits"]];
  for (const [col, names, label] of groups) {
    if (!col) continue;
    const t = tally(col, names);
    if (!t.length) continue;
    out.push(row(`<span class="font-normal text-ink-2">${label}</span>`, t.reduce((s, [, k]) => s + k, 0)));
    reasons(t);
  }
  return fold(
    "Attempts by status",
    `${int(n)} attempts, with the recorded reasons`,
    `${warn.length ? `<p class="mb-2 text-[13px] text-bad">Counts differ from the summary: ${warn.join("; ")}.</p>` : ""}<p class="mb-2 text-[13px] text-muted">Indented rows are the recorded reasons. Shares are of all attempts.</p>
    <div class="overflow-x-auto"><table class="w-full min-w-[32rem] text-[14px]"><thead class="text-[12px] text-ink-2"><tr><th scope="col" class="py-1.5 text-left font-semibold">Status</th><th scope="col" class="px-3 text-right font-semibold">Attempts</th><th scope="col" class="px-3 text-right font-semibold">Share</th><th scope="col"><span class="sr-only">Bar</span></th></tr></thead><tbody>${out.join("")}</tbody></table></div>`,
  );
}

function stRecord(d) {
  const rec = d.record;
  const code = (v) => (v == null ? null : `<code class="break-all text-[13px]">${esc(v)}</code>`);
  const ts = /^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/.exec(rec.timestamp ?? "");
  const th = rec.sun_thresholds ?? {};
  const items = [
    ["Protocol version", code(rec.protocol_version)],
    ["Bundle schema version", code(rec.schema_version)],
    ["Model checkpoint", rec.model_checkpoint ? String(rec.model_checkpoint).split(/;\s*/).map(code).join("<br>") : null],
    ["Energy models", rec.energy_models?.map(MODEL).join(", ")],
    ["Energy model checkpoints", rec.energy_model_checkpoints && Object.entries(rec.energy_model_checkpoints).map(([m, c]) => `${MODEL(m)} ${code(c)}`).join(", ")],
    ["Energy model settings", rec.energy_model_configs && `<pre class="overflow-x-auto rounded-lg bg-raised p-2 text-[12px]">${esc(JSON.stringify(rec.energy_model_configs, null, 1))}</pre>`],
    ["SUN thresholds", th.stability_threshold != null ? `stable ≤ ${th.stability_threshold} eV/atom, metastable ≤ ${th.metastability_threshold} eV/atom` : null],
    ["Run name", code(rec.run_name)],
    ["Configuration", code(rec.config_name)],
    ["Run time", ts ? `${ts[1]}-${ts[2]}-${ts[3]} ${ts[4]}:${ts[5]}:${ts[6]} <span class="text-muted">(local time of the run)</span>` : esc(rec.timestamp ?? "") || null],
    ["Benchmark families", rec.benchmark_families?.join(", ")],
    ["Families that failed", rec.benchmark_families ? (rec.failed_families?.length ? `<span class="text-bad">${esc(rec.failed_families.join(", "))}</span>` : "none") : null],
    ["Result file", code(rec.result_file_name)],
    ["Result format", code(rec.result_format)],
    ["Result sha256", code(rec.result_sha256)],
    ["Input sha256", code(rec.input_sha256)],
    ["Input rows", rec.input_row_count == null ? null : int(rec.input_row_count)],
  ].filter(([, v]) => v != null && v !== "");
  return fold(
    "Run record",
    "what was run, with which checkpoints and settings",
    items.length
      ? `<dl class="grid grid-cols-1 gap-x-4 gap-y-1 text-[14px] sm:grid-cols-[13rem_1fr] sm:gap-y-2">${items.map(([k, v]) => `<dt class="text-muted">${k}</dt><dd class="mb-2 min-w-0 sm:mb-0">${v}</dd>`).join("")}</dl>`
      : `<p class="text-[14px] text-muted">No run record for this run.</p>`,
  );
}

function stValue(field, v) {
  if (v == null) return '<span class="text-muted">—</span>';
  if (Array.isArray(v)) return esc(v.join(", "));
  if (field.dtype === "string" || typeof v === "string") return esc(v);
  if (field.dtype === "bool") return v ? "✓" : "✗";
  if (field.dtype === "int32") return int(v);
  if (field.unit === "fraction") return minus(v.toFixed(4));
  if (field.unit === "eV/atom" || field.unit === "Å") return minus(v.toFixed(3));
  return minus(String(Number(v.toPrecision(5))));
}
function stSummary(d) {
  const fields = ST.F.fields.filter((f) => f.key in d.summary);
  const groups = Map.groupBy(fields, (f) => f.group);
  const failed = new Set(d.record.failed_families ?? []);
  return fold(
    "Every summary value",
    `${fields.length} values by benchmark family`,
    `<p class="text-[13px] text-muted">As the evaluator reports them; rates here use the evaluator's own denominators, not always all attempts. <button type="button" data-csv="summary" class="ml-2 font-semibold text-brand-ink hover:underline">↓ Every value (CSV)</button></p>
    ${[...groups]
      .map(
        ([group, fs]) => `<h3 class="mt-5 font-display text-[15px] font-semibold">${esc(group)} <span class="text-[13px] font-normal text-muted">· ${fs.length} values</span></h3>
      ${failed.has(group) ? '<p class="text-[13px] text-bad">This family failed in this run.</p>' : ""}
      <div class="mt-1 overflow-x-auto"><table class="w-full min-w-[40rem] text-[13px]"><thead class="border-b border-line text-[12px] text-ink-2"><tr><th scope="col" class="py-1.5 pr-3 text-left font-semibold">Key</th><th scope="col" class="px-3 text-right font-semibold">Value</th><th scope="col" class="px-3 text-left font-semibold">Unit</th><th scope="col" class="text-left font-semibold">Meaning</th></tr></thead>
      <tbody>${fs
        .map(
          (f) =>
            `<tr class="border-b border-line align-top last:border-0"><th scope="row" class="py-1.5 pr-3 text-left font-normal"><code class="break-all text-[12px]">${esc(f.key).replaceAll("_", "_<wbr>")}</code></th><td class="num px-3 py-1.5 text-right ${f.dtype === "string" ? "text-left" : "whitespace-nowrap"}">${stValue(f, d.summary[f.key])}</td><td class="px-3 py-1.5 whitespace-nowrap text-muted">${esc(f.unit)}</td><td class="py-1.5 text-ink-2">${esc(f.description)}</td></tr>`,
        )
        .join("")}</tbody></table></div>`,
      )
      .join("")}`,
  );
}

// ---- the page

function stHash() {
  const p = new URLSearchParams();
  if (ST.f !== "scored") p.set("f", ST.f);
  if (ST.vs) p.set("vs", ST.vs);
  const q = p.toString();
  history.replaceState(null, "", `#/m/${ST.id}${q ? `?${q}` : ""}`);
}

function stDraw() {
  if (!$("#st-dist")) return;
  ST.charts = [];
  const rowsA = stRows(ST.A);
  const rowsB = ST.B ? stRows(ST.B) : [];
  if (ST.A.curves) $("#st-curves").innerHTML = stCurves(ST.A);
  for (const b of $$("[data-st=f]")) {
    const on = b.dataset.v === ST.f;
    b.setAttribute("aria-pressed", on);
    b.className = pillClass(on);
  }
  const legend = stSeries({ fill: true }, ST.A.C.relaxed_ehull_orb ? {} : null, ST.B ? {} : null, stTrain() ? {} : null);
  $("#st-legend").innerHTML = legend
    .map((s) => {
      const off = ST.hide.has(s.key);
      return `<button type="button" data-st="hide" data-v="${s.key}" aria-pressed="${!off}" class="inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 text-[13px] hover:bg-track ${off ? "opacity-45 line-through" : ""}"${tipAttr(`${off ? "Show" : "Hide"} ${s.label}`)}>${swatch(s)}<span class="font-semibold">${esc(s.label)}</span></button>`;
    })
    .join("");
  $("#st-dist").innerHTML = [
    elementsCard(rowsA, rowsB),
    spaceGroupCard(rowsA, rowsB),
    typesCard(rowsA, rowsB),
    energyCard("ehull", rowsA, rowsB),
    energyCard("formation", rowsA, rowsB),
    countCard("sites", rowsA, rowsB),
    countCard("elements", rowsA, rowsB),
    hullCard(),
    displacementCard(rowsA, rowsB),
    attemptsCard(),
  ].join("");
  for (const el of $$("[data-chart]")) el.innerHTML = ST.charts[+el.dataset.chart](Math.max(280, Math.floor(el.clientWidth)));
}

// The statistics on a run's overview, loaded after the rest of the page.
async function renderStats(r, query) {
  const p = new URLSearchParams(query || "");
  const token = ++ST.token;
  ST.id = r.id;
  ST.f = ST_FILTERS.some(([k]) => k === p.get("f")) ? p.get("f") : "scored";
  ST.vs = p.get("vs") !== r.id && RUN[p.get("vs")]?.structures?.url ? p.get("vs") : "";
  try {
    [ST.A, ST.F] = await Promise.all([stLoad(r.id), getJson("data/stats/fields.json")]);
    ST.B = ST.vs ? await stLoad(ST.vs).catch(() => ((ST.vs = ""), null)) : null;
  } catch (e) {
    if (token === ST.token && $("#st-loading")) $("#st-loading").outerHTML = `<p class="py-16 text-center text-bad">Could not load the statistics: ${esc(e.message)}</p>`;
    return;
  }
  if (token !== ST.token || !$("#st-loading")) return;
  const others = D.runs.filter((o) => o.id !== r.id && o.protocol === r.protocol && o.structures?.url);
  const groups = Map.groupBy(others, (o) => (o.baseline ? "Baselines" : `${o.group} models`));
  $("#m-stats").innerHTML = `
  ${card(`<div class="flex flex-wrap items-start justify-between gap-2"><div>${h2("Relaxed structures by energy model", "Each energy model relaxes every valid structure and scores its own endpoint; the mean over the models is what the board shows for relaxed structures.")}</div>${ST.F.relaxed.some((c) => ST.A.summary[c.key] != null) ? `<button type="button" data-csv="relaxed" class="text-[13px] font-semibold text-brand-ink hover:underline">↓ Table (CSV)</button>` : ""}</div><div class="mt-4">${stRelaxed(ST.A)}</div>`, "mt-5")}
  ${ST.A.curves ? '<div id="st-curves"></div>' : ""}
  <section class="mt-8" aria-labelledby="st-dist-title">
    <h2 id="st-dist-title" class="font-display text-xl font-semibold">Distributions</h2>
    <p class="mt-1 max-w-5xl text-[14px] text-ink-2">Computed in your browser from every attempt of this run. <span class="font-semibold">Discovered</span>: stable or metastable, unique and novel, that is SUN or mSUN. With relaxed scores an attempt counts as the share of the three energy models that give it the flag, as on the board, and a card set to one energy model counts that model's verdict.</p>
    <div class="sticky top-(--site-header-height) z-20 -mx-4 mt-3 border-y border-line bg-bg/95 px-4 py-2.5 backdrop-blur sm:mx-0 sm:rounded-xl sm:border sm:px-3">
      <div class="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div class="flex flex-wrap gap-1.5" role="group" aria-label="Structures shown">${ST_FILTERS.map(([k, label, tip, ks]) => {
          let c = 0;
          for (let i = 0; i < ST.A.n; i++) c += stWeight(ST.A, i, ks);
          return `<button type="button" data-st="f" data-v="${k}"${tipAttr(`${label}\n${tip}`)}>${label} <span class="num font-normal">${int(c)}</span></button>`;
        }).join("")}</div>
        <label class="flex items-center gap-2 text-[14px]"><span class="text-muted">Overlay</span>
          <select id="st-vs" class="max-w-[15rem] rounded-lg border border-line-2 bg-surface px-2 py-1 text-[14px]"><option value="">no other run</option>
          ${[...groups].map(([g, rs]) => `<optgroup label="${esc(g)}">${rs.map((o) => `<option value="${o.id}"${o.id === ST.vs ? " selected" : ""}>${esc(fullName(o))}</option>`).join("")}</optgroup>`).join("")}</select></label>
        <span id="st-status" class="text-[13px] text-muted" role="status"></span>
      </div>
      <div id="st-legend" class="mt-1.5 flex flex-wrap gap-x-1 gap-y-1" role="group" aria-label="Series"></div>
    </div>
    <div id="st-dist" class="mt-4 grid gap-4 lg:grid-cols-2 min-[120rem]:grid-cols-4"></div>
  </section>
  ${stStatus(ST.A)}
  ${stRecord(ST.A)}
  ${stSummary(ST.A)}`;
  stDraw();
}

app.addEventListener("click", (e) => {
  const b = ST.active && e.target.closest("[data-st]");
  if (!b || b.disabled) return;
  const { st: key, v } = b.dataset;
  const selector = `[data-st="${key}"][data-v="${v}"]`;
  const index = $$(selector, app).indexOf(b);
  const top = b.getBoundingClientRect().top;
  const focused = document.activeElement === b;
  if (key === "f") ST.f = v;
  else if (key === "hide") ST.hide.has(v) ? ST.hide.delete(v) : ST.hide.add(v);
  else ST.o[key] = v;
  stDraw();
  if (key === "f") stHash();
  // Shared chart options can change the height of cards above the clicked control.
  const replacement = $$(selector, app)[index];
  if (replacement) {
    if (focused && replacement !== b) replacement.focus({ preventScroll: true });
    const delta = replacement.getBoundingClientRect().top - top;
    if (delta) scrollBy(0, delta);
  }
});

// The statistics tables as CSV.
app.addEventListener("click", (e) => {
  const b = ST.active && e.target.closest("[data-csv]");
  if (!b) return;
  const S = ST.A.summary;
  if (b.dataset.csv === "relaxed") saveCsv(`lemat-genbench_${ST.id}_relaxed.csv`, [["metric", "unit", "raw", "relaxed_mean", ...ST.F.energy_models], ...stRelaxedRows(ST.A).map(([c, ...vs]) => [c.label, c.unit, ...vs])]);
  else saveCsv(`lemat-genbench_${ST.id}_summary.csv`, [["group", "key", "value", "unit", "description"], ...ST.F.fields.filter((f) => f.key in S).map((f) => [f.group, f.key, S[f.key], f.unit, f.description])]);
});

app.addEventListener("change", async (e) => {
  if (!ST.active || e.target.id !== "st-vs") return;
  const id = e.target.value;
  ST.vs = id;
  stHash();
  if (!id) {
    ST.B = null;
    return stDraw();
  }
  const status = $("#st-status");
  status.textContent = `Loading ${RUN[id].model}…`;
  try {
    const B = await stLoad(id);
    if (ST.vs !== id) return;
    ST.B = B;
    status.textContent = "";
  } catch (err) {
    status.innerHTML = `<span class="text-bad">Could not load ${esc(RUN[id].model)}: ${esc(err.message)}</span>`;
    ST.B = null;
  }
  stDraw();
});

let chartResize = 0;
addEventListener("resize", () => {
  clearTimeout(chartResize);
  chartResize = setTimeout(() => {
    if (ST.active && ST.A) stDraw();
    if (SV.active && $("#sv-hull")) svHull(SV.sel);
  }, 150);
});

const pagePositions = new Map();

function route({ keepScroll = false } = {}) {
  hideTip();
  const [path, query] = (location.hash.replace(/^#/, "") || "/").split("?");
  const parts = path.split("/").filter(Boolean).map(decodeURIComponent);
  const page = parts[0] || "board";
  const key = page === "board" ? "board" : parts.join("/");
  const previous = lastPage;
  const changed = key !== lastPage;
  if (changed && lastPage !== null) {
    const table = $("#table");
    pagePositions.set(lastPage, {
      y: scrollY,
      table: table && { top: table.scrollTop, left: table.scrollLeft },
      modelLink: table && (boardModelLink || document.activeElement?.closest("#table a[href]")?.getAttribute("href")),
      scoring: table && { proto: S.proto, relax: S.relax, picked: S.picked },
    });
    boardModelLink = null;
  }
  const saved = changed && pagePositions.get(key);
  let ready;
  app.dataset.page = page;
  SV.view?.destroy();
  SV.view = null;
  SV.active = page === "s";
  ST.active = page === "m";
  for (const a of $$("#nav [data-nav]")) {
    const on = a.dataset.nav === page;
    if (on) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
    a.classList.toggle("bg-brand-soft", on);
    a.classList.toggle("text-brand-ink", on);
  }
  if (page === "board") {
    const p = new URLSearchParams(query || "");
    if (p.get("set")) S.group = p.get("set");
    if (p.get("view")) S.view = p.get("view");
    const ranking = p.get("rank");
    if (p.size) {
      const protocol = p.get("protocol") || "v2";
      if (D.protocols[protocol]) setProto(protocol);
      if (S.proto === "v2") setRelax(p.get("scores") !== "raw");
    } else if (saved?.scoring) {
      setProto(saved.scoring.proto);
      setRelax(saved.scoring.relax);
    }
    if (saved?.scoring?.proto === S.proto) S.picked = saved.scoring.picked;
    if (ranking && ranking !== S.rank) {
      S.rank = ranking;
      S.sort = { key: boardKey(), dir: -1 };
    }
    renderBoard();
  } else if (page === "m") ready = renderModel(parts[1], query);
  else if (page === "s") {
    // A shared link's scores apply on arrival only: the Relaxed | Raw switch re-renders this page under the old hash.
    const scores = new URLSearchParams(query || "").get("scores");
    if (changed && ["raw", "relaxed"].includes(scores)) setRelax(scores === "relaxed");
    ready = renderStructures(parts[1], query, keepScroll && !changed);
  }
  else if (page === "stats") return location.replace(`#/m/${parts[1]}${query ? `?${query}` : ""}`);
  else if (page === "compare") renderCompare(parts.slice(1));
  else if (page === "submit") renderSubmit();
  else if (page === "about") renderAbout();
  else notFound();
  lastPage = key;
  if (changed) {
    if (saved?.table) $("#table")?.scrollTo(saved.table);
    const link = saved?.modelLink && $(`#table a[href="${CSS.escape(saved.modelLink)}"]`);
    if (previous !== null) (link || app).focus({ preventScroll: true });
    scrollTo(0, saved?.y ?? 0);
    const initialY = scrollY;
    // Model statistics and structures load after the page shell. Restore a
    // deeper position once they arrive if the reader hasn't scrolled away.
    if (ready && saved && initialY < saved.y) {
      ready.then(() => {
        if (lastPage === key && scrollY === initialY) scrollTo(0, saved.y);
      });
    }
  }
  document.title = { board: "LeMat-GenBench", m: `${RUN[parts[1]]?.model ?? "Model"} · LeMat-GenBench`, s: `${RUN[parts[1]]?.model ?? "Model"} structures · LeMat-GenBench`, compare: "Compare · LeMat-GenBench", submit: "Submit · LeMat-GenBench", about: "About · LeMat-GenBench" }[page] ?? "LeMat-GenBench";
}

async function main() {
  try {
    const snapshot = await fetch("data/board.json");
    if (snapshot.status === 404) {
      app.innerHTML = '<p class="py-24 text-center text-muted">Build the local leaderboard snapshot with <code>uv run --script leaderboard/build_data.py</code>.</p>';
      return;
    }
    if (!snapshot.ok) throw new Error(`HTTP ${snapshot.status}`);
    D = await snapshot.json();
  } catch (e) {
    app.innerHTML = `<p class="py-24 text-center text-bad">Could not load the leaderboard data: ${esc(e.message)}</p>`;
    return;
  }
  COL = Object.fromEntries(D.columns.map((c) => [c.key, c]));
  RUN = Object.fromEntries(D.runs.map((r) => [r.id, r]));
  if (!D.runs.some((r) => r.protocol === S.proto)) S.proto = "v2";
  // A run's page moves to the same model's run under the other protocol, when there is one.
  $("#proto").addEventListener("click", (e) => {
    const b = e.target.closest("[data-proto]");
    if (!b || b.dataset.proto === S.proto) return;
    setProto(b.dataset.proto, true);
    const [page, ...ids] = location.hash.replace(/^#\/?/, "").split("?")[0].split("/").filter(Boolean);
    const moved = ids.map((id) => RUN[id] && counterpart(RUN[id], S.proto)?.id).filter(Boolean);
    if (page === "m" || page === "s") location.hash = moved.length ? `#/m/${moved[0]}` : "#/";
    else if (page === "compare") location.hash = moved.length > 1 ? `#/compare/${[...new Set(moved)].join("/")}` : "#/";
    else if (!page || page === "board") renderBoard();
    else route();
  });
  setRelax(S.relax);
  $("#relax").addEventListener("click", (e) => {
    const b = e.target.closest("[data-relax]");
    if (!b || (b.dataset.relax === "relaxed") === S.relax) return;
    setRelax(b.dataset.relax === "relaxed", true);
    const page = location.hash.replace(/^#\/?/, "").split(/[/?]/)[0];
    if (!page || page === "board") renderBoard();
    else route({ keepScroll: true });
  });
  syncProto();
  const exp = $("#exp");
  const syncExp = () => {
    exp.setAttribute("aria-pressed", S.exp);
    exp.className = `ml-1 inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[13px] font-semibold ${S.exp ? "border-warn-ink/40 bg-warn-bg text-warn-ink" : "border-line-2 text-ink-2 hover:bg-track"}`;
  };
  exp.addEventListener("click", () => {
    S.exp = !S.exp;
    store.set("exp", S.exp);
    syncExp();
    route({ keepScroll: true });
  });
  syncExp();
  const header = $("body > header");
  new ResizeObserver(() => {
    document.documentElement.style.setProperty("--site-header-height", `${header.offsetHeight}px`);
  }).observe(header);
  history.scrollRestoration = "manual";
  addEventListener("hashchange", route);
  route();
}
main();
