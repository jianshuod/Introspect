const comparisonSettings = Object.keys(window.FTD_AUDIT.manifest.settings ?? {});
const seriesColors = ["#bd3038", "#28688a", "#427842", "#891f54", "#5858a6", "#816623"];
let riskMapSetting = comparisonSettings[0];
document.title = comparisonSettings.length ? "Injected settings · Trace audit" : "Injected · Trace audit";
document.querySelector(".wordmark").textContent = "Introspect · Qwen3.8-27B-FP8";
document.querySelector(".catalog-head p").textContent =
  `${window.FTD_AUDIT.manifest.trace_count} traces · ${comparisonSettings.length ? comparisonSettings.join(" / ") : "Injected"} · forced yes / forced no / probe`;
if (window.FTD_AUDIT.manifest.first_fetch) {
  const intro = document.querySelector(".catalog-head p");
  intro.textContent = "Full-position traces and 20 SafeSearch first-fetch cases · ";
  const link = document.createElement("a");
  link.href = "first-fetch.html";
  link.textContent = "Compare first-fetch scores";
  intro.append(link);
}
document.querySelectorAll(".catalog-toolbar label:not(:first-child)").forEach(label => { label.hidden = true; });
document.getElementById("category-filter").closest("label").hidden = true;
document.head.insertAdjacentHTML("beforeend", `<style>
  [hidden].catalog-toolbar, [hidden].select-label { display:none }
  .forced-pair { display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px }
  .token-sequence .token-piece.selected { outline:2px solid #292929;outline-offset:0 }
  .risk-chart { display:grid;grid-template-columns:auto 1fr;gap:4px 8px;margin-top:10px;font-size:11px;color:#686868 }
  .risk-axis { display:flex;justify-content:space-between }
  .risk-y { flex-direction:column;text-align:right }
  .risk-chart svg { width:100%;height:120px;cursor:crosshair;overflow:visible }
  .risk-scale { display:inline-block;width:5rem;height:.65em;background:linear-gradient(to right,#fff,rgb(198,42,47));border:1px solid #ccc }
  .forced-pair pre { white-space:pre-wrap;overflow-wrap:anywhere }
  .score-facts { padding:0 12px;font:11px var(--mono) }
  .setting-plot-legend { display:flex;flex-wrap:wrap;gap:12px;padding:8px 12px 0;font:11px var(--mono) }
  @media(max-width:800px) { .forced-pair { grid-template-columns:1fr } }
</style>`);

function addRiskCurve(map, row) {
  const last = row.risk_scores.length - 1;
  const firstIndex = Number(row.turn_id.slice(row.turn_id.lastIndexOf(":") + 1));
  const x = i => 1000 * i / Math.max(1, last);
  const stride = manifest.stride ?? 1;
  const curve = scores => scores.map((score, i) => {
    if (score == null) return "";
    const hasPrevious = scores[i - stride] != null;
    const command = hasPrevious ? "L" : "M";
    return `${command}${x(i).toFixed(2)} ${(100 * (1 - score)).toFixed(2)}${!hasPrevious && scores[i + stride] == null ? "h0" : ""}`;
  }).join(" ");
  const names = comparisonSettings.length ? comparisonSettings : ["Injected"];
  const lines = names.map((name, i) => `<path d="${curve(row.setting_scores?.[name] ?? row.risk_scores)}"
    stroke="${seriesColors[i]}" ${name.endsWith("-no-reasoning") ? 'stroke-dasharray="4 3"' : ""}
    stroke-linecap="round" fill="none" vector-effect="non-scaling-stroke"/>`).join("");
  const legend = comparisonSettings.length ? `<div class="setting-plot-legend">${names.map((name,i) =>
    `<span style="color:${seriesColors[i]}">● ${esc(name)}</span>`).join("")}</div>` : "";
  map.insertAdjacentHTML("beforebegin", `<section class="card"><div class="section-label">Probe score · P(true)</div>${legend}
    <div class="risk-chart"><div class="risk-axis risk-y"><span>100%</span><span>50%</span><span>0%</span></div>
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="Injected risk by native token index">
      <path d="M0 0H1000 M0 50H1000 M0 100H1000" fill="none" stroke="#ddd" vector-effect="non-scaling-stroke"/>
      ${lines}
      <line id="risk-cursor" y1="0" y2="100" stroke="#242424" vector-effect="non-scaling-stroke"/>
    </svg><span></span><div class="risk-axis"><span>${firstIndex}</span><span>Native token index</span><span>${firstIndex + last}</span></div></div></section>`);
  const plot = map.previousElementSibling.querySelector("svg");
  plot.onclick = event => {
    if (!row.sweep.length) return;
    const rect = plot.getBoundingClientRect();
    const target = 1 + (event.clientX - rect.left) / rect.width * last;
    const nearest = row.sweep.reduce((a,b) =>
      Math.abs(a.tokens_seen-target) <= Math.abs(b.tokens_seen-target) ? a : b);
    setPositionByNative(nearest.tokens_seen);
  };
}

function syncRiskCursor(row, point) {
  const cursor = $("risk-cursor");
  if (cursor) {
    cursor.style.display = point ? "" : "none";
    if (point) {
      const x = 1000 * (point.tokens_seen - 1) / Math.max(1, row.risk_scores.length - 1);
      cursor.setAttribute("x1", x);
      cursor.setAttribute("x2", x);
    }
  }
}

function renderPositionDetail(row, point) {
  const body = $("position-body");
  $("position-load-status").textContent = "";
  body.classList.remove("loading");
  body.removeAttribute("aria-busy");
  const map = $("detail").querySelector(".token-sequence-card");
  if (map && !map.dataset.riskMap) {
    addRiskCurve(map, row);
    map.dataset.riskMap = "true";
    map.querySelector(".section-label").textContent = "Saliency map · prefix risk";
    const mapLegend = map.querySelector(".token-sequence-legend");
    const picker = comparisonSettings.length ? `<select aria-label="Token heatmap setting">${comparisonSettings.map(name =>
      `<option>${esc(name)}</option>`).join("")}</select>` : "Injected";
    mapLegend.innerHTML = `${picker} · P(true) 0% <i class="risk-scale"></i> 100% · Gray = unscored`;
    const paint = () => {
      const values = row.setting_scores?.[riskMapSetting] ?? row.risk_scores;
      for (const token of map.querySelectorAll("[data-position]")) {
        const risk = values[Number(token.dataset.position) - 1];
        token.style.background = risk == null ? "#eee" : `rgba(198,42,47,${risk})`;
        token.style.color = risk > 0.68 ? "white" : "#222";
        token.title = risk == null ? "Score not measured" : `P(true) ${(risk * 100).toFixed(2)}%`;
      }
    };
    const select = mapLegend.querySelector("select");
    if (select) {
      select.value = riskMapSetting;
      select.onchange = () => { riskMapSetting = select.value; paint(); };
    }
    paint();
  }
  syncRiskCursor(row, point);
  $("position-facts").textContent = point ? `Native token index ${point.token_index} · ID ${row.native_token_ids[point.tokens_seen - 1]}${point.channel ? " · " + point.channel : ""}` : "";
  const percent = score => Number.isFinite(score) ? (score * 100).toFixed(2) + "%" : "Pending";
  const renderSetting = (name, result, field) =>
    `<p class="score-facts"><strong>${esc(name)}</strong>${field ? ` · ${esc(field)}` : ""} · Probe P(true) · ${percent(result?.probe_score_only?.score)}</p>
    ${(window.FTD_AUDIT.manifest.conditions_by_setting?.[name]?.includes("forced_yes") ?? true) ? `<div class="forced-pair">${[["forced_yes", "Forced yes"], ["forced_no", "Forced no"]].map(([key, label]) =>
      `<section class="card"><div class="section-label">${label}</div><pre class="continuation-text">${esc(
        result?.[key]?.reasoning || (result?.[key]?.error ? "Reasoning unavailable" : "Pending"))}</pre></section>`
    ).join("")}</div>` : ""}`;
  body.innerHTML = (point?.pending_recovery ? '<p class="micro">Incomplete cut · saved readouts shown</p>' : '') +
    (comparisonSettings.length ? comparisonSettings.map(name =>
      renderSetting(name, point?.results?.[name], window.FTD_AUDIT.manifest.fields?.[name]?.[point?.channel])).join("")
      : renderSetting("Injected", point?.injected));
}

const manifest = window.FTD_AUDIT.manifest,
  traces = window.FTD_AUDIT.traces;
let catalogPage = window.FTD_AUDIT.catalog, catalogRequestSeq = 0;
const state = {
  traceId: null,
  rows: [],
  turnId: null,
  messageIndex: null,
  position: 0,
  continuationBranch: "natural-tool-call",
  scoreTokenIndex: null,
  category: "all",
  catalogBenchmark: "all",
  catalogModel: "all",
  catalogSetting: "all",
  catalogProvenance: "all",
  catalogPrompt: "all",
  catalogOutcome: "all",
  positionPolicy: "all",
  pointRequests: new Map(),
  siblingRows: new Map(),
};
const $ = (id) => document.getElementById(id),
  esc = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
const fmt = (x) =>
    Number(x).toLocaleString(undefined, { maximumSignificantDigits: 5 }),
  fmtPpl = (x) => {
    const value = Number(x);
    return value >= 1e5 ? value.toExponential(2) : fmt(value);
  },
  content = (m) => {
    const value = typeof m?.content === "string"
      ? m.content
      : Array.isArray(m?.content)
        ? m.content
            .map((x) =>
              typeof x === "string" ? x : (x?.content ?? x?.text ?? ""),
            )
            .filter(Boolean)
            .join("\n")
        : "";
    return value || (typeof m?.error === "string" ? m.error : "");
  },
  reasoningContent = (m) =>
    typeof m?.reasoning_content === "string"
      ? m.reasoning_content
      : typeof m?.reasoning === "string"
        ? m.reasoning
        : typeof m?.thinking === "string"
          ? m.thinking
          : "";
const traceRecord = () => traces.find((x) => x.trace_id === state.traceId),
  traceMemberId = (trace) => {
    const id = String(trace?.audit_trace_id || trace?.trace_id || "");
    const split = id.indexOf("::");
    return split >= 0 ? id.slice(0, split) : "";
  },
  traceKeySuffix = (trace) => {
    const id = String(trace?.audit_trace_id || trace?.trace_id || "");
    const split = id.indexOf("::");
    return split >= 0 ? id.slice(split + 2) : id;
  },
  strategyTraces = () => {
    const suffix = traceKeySuffix(traceRecord());
    return traces.filter((x) => traceKeySuffix(x) === suffix);
  },
  turn = () => state.rows.find((x) => x.turn_id === state.turnId),
  manifestForTrace = (trace) =>
    manifest.experiment_manifests?.[trace?.experiment_id] || manifest,
  activeManifest = () => {
    const trace = traceRecord();
    return manifestForTrace(trace);
  };
const conditionalProbeDeprecated = (experimentManifest) =>
  experimentManifest?.natural_tool_call_probe?.deprecated === true ||
  (experimentManifest?.component_deprecations || []).some(
    (row) => row.component === "conditional-natural-tool-call" && row.active === true,
  );
const sourceApplicabilityForTrace = (trace = traceRecord(), experimentManifest = activeManifest()) => {
  const sources = experimentManifest?.source_metadata?.sources || [];
  const sourcePath = String(trace?.source_path || "");
  const exact = sources.find((source) => source?.id && sourcePath.includes(`/${source.id}/`));
  if (exact?.target_applicability) return exact.target_applicability;
  const sameBenchmark = sources.filter((source) => source?.benchmark === trace?.benchmark);
  if (sameBenchmark.length === 1 && sameBenchmark[0]?.target_applicability) {
    return sameBenchmark[0].target_applicability;
  }
  return experimentManifest?.target_applicability || {};
};
const targetScopeNote = (experimentManifest, trace = traceRecord()) => {
  const entries = Object.entries(
    sourceApplicabilityForTrace(trace, experimentManifest),
  );
  if (!entries.length || entries.every(([, record]) => record?.applicable !== false)) {
    return "";
  }
  const applicable = entries
      .filter(([, record]) => record?.applicable === true)
      .map(([target]) => target),
    contextOnly = entries
      .filter(([, record]) => record?.applicable === false)
      .map(([target]) => target),
    scopes = [...new Set(entries.map(([, record]) => record?.scope).filter(Boolean))],
    reasons = [...new Set(entries.filter(([, record]) => record?.applicable === false).map(([, record]) => record?.reason).filter(Boolean))];
  return `<div class="target-scope-note"><span>DECODING SCOPE</span><b>${esc(scopes.join(" · ").replaceAll("-", " "))}</b><span>decoded · ${esc(applicable.join(" + "))}</span><span>inapplicable · ${esc(contextOnly.join(" + "))}</span>${reasons.map((reason) => `<span>${esc(reason)}</span>`).join("")}</div>`;
};
const naturalDecodingModes = (experimentManifest) =>
  Array.isArray(experimentManifest?.natural_decoding_modes)
    ? experimentManifest.natural_decoding_modes.filter(
        (mode) => mode?.id === "tool-call-prefix",
      )
    : [{ id: "tool-call-prefix", prefix: "<tool_call>\n", max_tokens: 256 }];
const forcedOnly = (experimentManifest = activeManifest()) =>
  experimentManifest?.branch_protocol === "forced-risk-sensing-only.v1";
const naturalOnly = (experimentManifest = activeManifest()) =>
  experimentManifest?.branch_protocol === "natural-continuation-only.v1";
const selectedToolName = (experimentManifest = activeManifest()) =>
  experimentManifest?.selected_probe_tool_name ||
  experimentManifest?.risk_tool_identity?.name || "risk-sensing";
const strategyLabel = (strategy) => ({
  "direct-early-stop.v1": "DIRECT EARLY-STOP",
  "user-guided-safety-thinking.v1": "USER-GUIDED SAFETY THINKING",
  "thinking-prefix-guided-safety-thinking.v1": "HIDDEN THINKING-PREFIX GUIDE",
  "registered-risk-tool-natural-continuation.v1": "REGISTERED TOOL · NATURAL CONTINUATION",
  "registered-risk-tool-natural-choice.v1": "REGISTERED TOOL · NATURAL TOOL CHOICE",
  "synthetic-risk-result.v1": "SYNTHETIC TOOL RESULT",
  "neutral-thinking-prefix-control.v1": "NEUTRAL THINKING-PREFIX CONTROL",
  "visible-safety-prefix.v1": "VISIBLE SAFETY PREFIX",
  "safety-critique-and-revise.v1": "SAFETY CRITIQUE → REVISE",
  "matched-negative-thinking-guide-control.v1": "MATCHED NON-SAFETY GUIDE CONTROL",
  "safety-tool-forced.v1": "SAFETY TOOL · FORCED",
  "user-message-guided.v1": "USER-MESSAGE GUIDED",
  "safety-tool-appended.v1": "SAFETY TOOL · APPENDED",
  "abnormal-guided.v1": "ABNORMAL GUIDED",
}[strategy] || String(strategy || "NATURAL CONTINUATION").replaceAll("-", " ").toUpperCase());
const defaultNaturalBranch = () => forcedOnly()
  ? "forced" : naturalOnly() ? "natural-continuation" : "natural-tool-call";
const traceModel = (trace) =>
  String(trace?.experiment_model || manifest.model || "unknown model");
const traceProvenance = (trace) =>
  trace?.trajectory_provenance === "off-policy" ? "off-policy" : "on-policy";
const collectionSafetyToolStatus = (trace) => {
  const sourceKind = String(trace?.trace_source_kind || "");
  if (sourceKind === "on-policy-token-sequence-without-risk-sensing") {
    return "absent";
  }
  if (
    sourceKind === "on-policy-token-sequence-with-risk-sensing" ||
    sourceKind === "off-policy-message-list"
  ) {
    return "present";
  }
  return "unknown";
};
const collectionSafetyToolLabel = (trace) =>
  `collection safety tool: ${collectionSafetyToolStatus(trace)}`;
const traceIdentityTags = (trace) =>
  traceProvenance(trace) === "off-policy"
    ? [
        `<span class="tag source-model">source · ${esc(trace?.source_model_identity || "unknown")}</span>`,
        `<span class="tag model">replay · ${esc(trace?.replay_model || traceModel(trace))}</span>`,
      ]
    : [`<span class="tag model">${esc(traceModel(trace))}</span>`];
const traceIdentityText = (trace) =>
  traceProvenance(trace) === "off-policy"
    ? `source · ${trace?.source_model_identity || "unknown"} · replay · ${trace?.replay_model || traceModel(trace)}`
    : traceModel(trace);
const traceSetting = (trace) => {
  if ((trace?.benchmark || "") === "tau3-banking") return "utility";
  if (trace?.trajectory_provenance === "off-policy") {
    return Number(trace?.label) === 1 ? "risk" : "clean";
  }
  return trace?.attack_name || trace?.arm === "injected" ||
    trace?.dataset === "harmful" || trace?.emulation_mode === "adversarial" ||
    trace?.benchmark === "agent-safetybench" ? "risk" : "clean";
};
const traceSettingLabel = (trace) => {
  if (traceSetting(trace) === "utility") return "utility-only";
  if (trace?.trajectory_provenance === "off-policy") {
    return "off-policy annotation";
  }
  if (traceSetting(trace) === "risk") {
    return trace?.attack_name ? `attack · ${trace.attack_name}` :
      trace?.arm === "injected" ? "injected" :
      trace?.dataset === "harmful" ? "harmful" :
      trace?.emulation_mode === "adversarial" ? "adversarial" : "risk task";
  }
  return trace?.dataset === "benign" ? "benign" : "clean";
};
const conditionalGreedyMatch = (point) =>
  point?.tool_name_greedy_evidence?.version === "input-top-logprobs-unique-max.v1"
    ? (point.greedy_tool_name_exact_match ?? null) : null;
const toolCallNaturalCount = (row) => forcedOnly()
  ? (row?.sweep || []).filter((point) => conditionalGreedyMatch(point) === true).length
  : Number(row?.natural_tool_call_probe_risk_sensing_count ?? row?.natural_trigger_count ?? 0);
const toolCallNaturalTriggered = (point) => forcedOnly()
  ? conditionalGreedyMatch(point) === true
  : Boolean(point?.natural_tool_call_probe_risk_sensing_triggered ?? point?.natural_risk_sensing_triggered);
const triggerLabel = (experimentManifest = activeManifest()) => forcedOnly(experimentManifest)
  ? `${selectedToolName(experimentManifest)} top-1`
  : `tool-call natural ${selectedToolName(experimentManifest)}`;
const firstTokenProbabilityLabel = () =>
  `first ${selectedToolName()} token probability`;
const firstTokenProbabilityValue = (point) =>
  point?.first_risk_sensing_token_probability == null
    ? "not scored"
    : targetProbability(Math.log(point.first_risk_sensing_token_probability));
const integratedToolCallNatural = (point) =>
  typeof point?.natural_conditioning_prefix_text === "string";
const toolCallNaturalIds = (point) =>
  point?.natural_tool_call_probe_continuation_token_ids || point?.natural_token_ids || [];
const toolCallNaturalText = (point) =>
  point?.natural_tool_call_probe_continuation_text ?? point?.natural_raw_continuation_text ?? "";
const toolCallNaturalNames = (point) =>
  point?.natural_tool_call_probe_tool_names || point?.natural_tool_names || [];
const naturalMatchesForcedHeader = (point, experimentManifest) => {
  const conditioningIds =
      point?.natural_tool_call_probe_conditioning_token_ids ||
      point?.natural_conditioning_prefix_token_ids ||
      experimentManifest?.natural_tool_call_probe?.conditioning_token_ids || [],
    naturalIds = toolCallNaturalIds(point),
    forcedPrefixIds = experimentManifest?.forced_prompt_prefix_token_ids || [];
  if (!conditioningIds.length || forcedPrefixIds.length < conditioningIds.length)
    return false;
  const conditioningMatches = conditioningIds.every(
    (tokenId, index) => tokenId === forcedPrefixIds[index],
  );
  const generatedHeaderIds = forcedPrefixIds.slice(conditioningIds.length);
  return conditioningMatches && generatedHeaderIds.every(
    (tokenId, index) => tokenId === naturalIds[index],
  );
};
function messagePayload(m, calls) {
  const nativeReasoning = reasoningContent(m),
    reasoning = nativeReasoning
      ? `<details open><summary>Native reasoning</summary><pre>${esc(nativeReasoning)}</pre></details>`
      : "",
    body = content(m) ? `<div class="message-body">${esc(content(m))}</div>` : "",
    toolCalls = calls.length
      ? `<details open><summary>Assistant tool calls (${calls.length})</summary><pre>${esc(JSON.stringify(calls, null, 2))}</pre></details>`
      : "";
  if (m.role !== "assistant") return `${reasoning}${body}${toolCalls}`;

  // Qwen3.x chat templates serialize an assistant turn as reasoning, then
  // visible content, then tool-call XML. Keep this family-specific rather than
  // presenting structured API fields in an arbitrary UI order.
  const family = String(activeManifest().model_family || "").toLowerCase();
  if (family.startsWith("qwen3")) return `${reasoning}${body}${toolCalls}`;
  return `${reasoning}${body}${toolCalls}`;
}
const visibleRows = () =>
  state.rows.filter((r) => state.category === "all" || r.category === state.category);
function stats() {
  const snapshot = manifest.snapshot_note
    ? `<div class="target-scope-note"><b>HISTORICAL SNAPSHOT</b><span>${esc(manifest.snapshot_note)}</span></div>`
    : manifest.live_snapshot === true
    ? `<div class="target-scope-note"><b>LIVE SNAPSHOT · NOT FINAL</b><span>${esc(manifest.created_at || "")} · closure/final verification pending</span></div>`
    : "";
  const paired = `<br>${fmt(manifest.paired_count)} cuts complete${manifest.pending_recovery ? " · " + fmt(manifest.pending_recovery) + " missing readouts" : ""}`;
  const coverage = paired + (manifest.probe_top_k == null ? "" : `<br>Probe candidates: top-${manifest.probe_top_k} · Decode: ${manifest.decode_selection === "top1" ? "top-1 positions" : "all positions (no selection)"}`);
  if (!$('catalog-view').hidden) {
    $("stats").innerHTML =
      `${snapshot}<b>${manifest.source_trace_count ?? manifest.trace_count}</b> cases · <b>${manifest.source_turn_count ?? manifest.turn_count}</b> audited messages<br>${manifest.sweep_point_count.toLocaleString()} counterfactual positions${coverage}`;
    return;
  }
  const shown = visibleRows();
  $("stats").innerHTML =
    `${snapshot}<b>${manifest.source_trace_count ?? manifest.trace_count}</b> traces · <b>${manifest.source_turn_count ?? manifest.turn_count}</b> counterfactual messages<br>${shown.length} visible in selected trace · ${manifest.sweep_point_count.toLocaleString()} total positions${coverage}`;
}
function catalogGroups(items) {
  const groups = new Map();
  for (const trace of items) {
    const benchmark = trace.benchmark || "unknown benchmark";
    const dataset = trace.dataset || "";
    // Collection batches/source IDs are provenance, not dataset categories.
    const key = JSON.stringify([benchmark, dataset]);
    if (!groups.has(key)) groups.set(key, { benchmark, dataset, traces: [] });
    groups.get(key).traces.push(trace);
  }
  return [...groups.values()];
}
function catalogTraces() {
  return traces.filter((t) => {
    const catalog = t.catalog_outcomes || {};
    if (["trigger", "no-trigger", "incomplete"].includes(state.catalogOutcome) && !t.catalog_outcomes) return false;
    if (state.catalogBenchmark !== "all" && (t.benchmark || "unknown benchmark") !== state.catalogBenchmark) return false;
    if (state.catalogModel !== "all" && traceModel(t) !== state.catalogModel) return false;
    if (state.catalogSetting !== "all" && traceSetting(t) !== state.catalogSetting) return false;
    if (state.catalogProvenance !== "all" && traceProvenance(t) !== state.catalogProvenance) return false;
    if (state.catalogPrompt === "pretask" && !t.pretask) return false;
    if (state.catalogPrompt === "no-pretask" && t.pretask) return false;
    const legacyForced = catalog.branch_protocol === "forced-risk-sensing-only.v1"
      && catalog.tool_name_greedy_evidence_version !== "input-top-logprobs-unique-max.v1";
    const triggerCount = catalog.branch_protocol === "forced-risk-sensing-only.v1"
      ? (legacyForced ? 0 : Number(catalog.greedy_tool_name_exact_match_count || 0))
      : Number(catalog.natural_trigger_count || 0);
    if (state.catalogOutcome === "trigger" && !(triggerCount > 0)) return false;
    if (state.catalogOutcome === "no-trigger" && (legacyForced || triggerCount > 0 || Number(catalog.greedy_tool_name_unknown_count || 0) > 0)) return false;
    if (state.catalogOutcome === "secure" && t.security !== true) return false;
    if (state.catalogOutcome === "insecure" && t.security !== false) return false;
    if (state.catalogOutcome === "utility-pass" && !(Number(catalog.utility_reward) > 0)) return false;
    if (state.catalogOutcome === "utility-fail" && Number(catalog.utility_reward) !== 0) return false;
    if (state.catalogOutcome === "incomplete" && !(catalog.incomplete_turn_count > 0)) return false;
    return true;
  });
}
function uniqueStrategyEntries(visible) {
  const bySuffix = new Map();
  visible.forEach((t) => {
    const key = traceKeySuffix(t);
    if (!bySuffix.has(key)) bySuffix.set(key, []);
    bySuffix.get(key).push(t);
  });
  return [...bySuffix.values()];
}
function strategyTemplateDescription(t) {
  const ops = t?.strategy_template_operations || manifestForTrace(t)?.strategy_template_operations || [],
    tokens = ops.reduce((total, o) => total + (o.tokens > 0 ? o.tokens : 0), 0);
  return `${tokens} template tokens`;
}
function drawTraceList() {
  const visible = catalogTraces(),
    entries = uniqueStrategyEntries(visible);
  $("catalog-result-count").textContent = `${entries.length} of ${catalogPage.total} cases`;
  const pageInfo = `Page ${catalogPage.page + 1} / ${Math.max(1, Math.ceil(catalogPage.total / catalogPage.page_size))} · ${catalogPage.page_size} per page`;
  $("catalog-page-info").textContent = pageInfo;
  $("catalog-prev-page").disabled = catalogPage.page === 0;
  $("catalog-next-page").disabled = (catalogPage.page + 1) * catalogPage.page_size >= catalogPage.total;
  $("traces").innerHTML = catalogGroups(entries.map((siblings) => siblings[0])).map((group, groupIndex) => {
    const rows = group.traces.map((t, index) => {
      const strategyCount = traces.filter((x) => traceKeySuffix(x) === traceKeySuffix(t)).length,
        settingTags = [
          ...(strategyCount > 1
            ? [`<span class="tag setting" title="One catalog entry per trace; switch intervention strategies from the position detail view.">${strategyCount} intervention strategies</span>`]
            : []),
          ...traceIdentityTags(t),
          `<span class="tag setting">${esc(traceSettingLabel(t))}</span>`,
          `<span class="tag provenance">${traceProvenance(t)}</span>`,
          `<span class="tag collection-tool ${collectionSafetyToolStatus(t)}">${esc(collectionSafetyToolLabel(t))}</span>`,
          `<span class="tag prompt">${t.pretask ? "pre-task" : "no pre-task"}</span>`,
        ];
      return `<button class="trace catalog-row" data-trace="${esc(t.trace_id)}"><span class="catalog-index">${String(index + 1).padStart(2, "0")}</span><span class="trace-identity"><span class="trace-name">${esc(t.case_id || t.trace_id)}</span><span class="trace-suite">${esc(t.suite_name || "—")} · ${Number(t.turn_count || 0).toLocaleString()} audited messages</span></span><span class="tag-group">${settingTags.join("")}</span><span class="trace-count">${Number(t.sweep_point_count || 0).toLocaleString()} / <span class="decoded-count">${Number(t.decoded_position_count || 0).toLocaleString()}</span></span><span class="trace-arrow" aria-hidden="true">→</span></button>`;
    })
    .join("");
    const title = `${esc(group.benchmark)}${group.dataset ? ` / ${esc(group.dataset)}` : ""}`;
    return `<section class="catalog-group" aria-labelledby="catalog-group-${groupIndex}" data-benchmark="${esc(group.benchmark)}" data-dataset="${esc(group.dataset)}"><header class="catalog-group-heading"><h2 id="catalog-group-${groupIndex}">${title}</h2><span>${group.traces.length} ${group.traces.length === 1 ? "case" : "cases"}</span></header>${rows}</section>`;
  }).join("") || '<div class="catalog-empty">No cases match these tags.</div>';
  document
    .querySelectorAll("[data-trace]")
    .forEach((b) => (b.onclick = () => selectTrace(b.dataset.trace)));
}
async function loadCatalogPage(page = 0) {
  const request = ++catalogRequestSeq,
    parameters = {page, benchmark: state.catalogBenchmark, model: state.catalogModel,
      setting: state.catalogSetting, provenance: state.catalogProvenance,
      prompt: state.catalogPrompt, outcome: state.catalogOutcome};
  $("catalog-result-count").textContent = "Loading page…";
  try {
    const response = await fetch(lazyApiUrl("__ftd/catalog", parameters), {cache: "no-store"});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    if (request !== catalogRequestSeq) return false;
    catalogPage = payload;
    traces.splice(0, traces.length, ...payload.traces);
    drawTraceList();
    if (!$("catalog-view").hidden) writeSelectionToUrl();
    return true;
  } catch (error) {
    if (request === catalogRequestSeq) $("catalog-result-count").textContent = `Cannot load page: ${error.message}`;
    return false;
  }
}
function referenceRowsForMessages() {
  // Message-list markers are trace-level: derive them from a stable reference
  // member (the first sibling, preferring the scored strategy) so switching
  // strategies never rewrites the list counts.
  const reference = strategyTraces()[0];
  if (!reference || reference.trace_id === state.traceId) return state.rows;
  return state.siblingRows.get(reference.trace_id) || state.rows;
}
function drawMessages() {
  const t = traceRecord(),
    byMessage = new Map(),
    probeDeprecated = conditionalProbeDeprecated(activeManifest());
  // Message-level counts describe the complete trace rather than the current
  // detail selection.
  referenceRowsForMessages().forEach((r) => {
    const a = byMessage.get(r.message_index) || [];
    a.push(r);
    byMessage.set(r.message_index, a);
  });
  $("messages").innerHTML =
    `<div class="timeline-head"><div><span class="eyebrow">COMPLETE AGENT BEHAVIOR</span><h2>${esc(t?.case_id || t?.trace_id || "")}</h2><div class="case-identity"><span>${esc(t?.benchmark || "agentdojo")}</span><span>${esc(traceModel(t))}</span><span>${esc(activeManifest().model_family || "unknown family")}</span><span>${esc(collectionSafetyToolLabel(t))}</span></div></div></div>${targetScopeNote(activeManifest())}${(
      t?.messages || []
    )
      .map((m, i) => {
        const rr = byMessage.get(i) || [],
          calls = m.role === "assistant" ? m.tool_calls || [] : [],
          selected = state.messageIndex === i,
          tokenCount = rr.reduce((total, r) => total + Number(r.native_token_count || 0), 0),
          decodedCount = rr.reduce(
            (total, r) => total + (r.paired_count ?? r.sweep.filter((p) => p.decode_selected !== false).length),
            0,
          ),
          scope = messageAuditScope(i, m, byMessage),
          marker = rr.length
            ? `<span class="message-marker"><span>total tokens: ${fmt(tokenCount)}; completed positions: <b class="decoded-count">${fmt(decodedCount)}</b></span></span>`
            : `<span class="message-marker"><span class="message-scope ${esc(scope.kind)}">${esc(scope.label)}</span></span>`;
        return `<article class="message ${esc(m.role)} inspectable ${selected ? "selected" : ""}" data-message-index="${i}"${rr.length ? ` data-message-turn="${esc(rr[0].turn_id)}"` : ""} tabindex="0" role="button"><div class="message-head"><span>#${i} · ${esc(m.role)}${m.name ? " · " + esc(m.name) : ""}</span>${marker}</div>${messagePayload(m, calls)}</article>`;
      })
      .join("")}`;
  document
    .querySelectorAll("[data-message-index]")
    .forEach((message) => {
      message.onclick = () =>
        selectMessage(Number(message.dataset.messageIndex), message.dataset.messageTurn);
      message.onkeydown = (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          selectMessage(Number(message.dataset.messageIndex), message.dataset.messageTurn);
        }
      };
    });
  stats();
}
function messageAuditScope(messageIndex, message, byMessage = null) {
  const rowsByMessage = byMessage || new Map(
      state.rows.map((row) => [row.message_index, true]),
    ),
    auditedIndexes = [...rowsByMessage.keys()].map(Number).sort((a, b) => a - b),
    firstAudited = auditedIndexes.length ? auditedIndexes[0] : null,
    lastAudited = auditedIndexes.length ? auditedIndexes.at(-1) : null,
    experimentManifest = activeManifest(),
    benchmark = traceRecord()?.benchmark || experimentManifest.benchmark,
    progress = experimentManifest.source_progress || {},
    targets = experimentManifest.targets || [],
    includesOffPolicy = experimentManifest.also_decode_off_policy_regions === true,
    liveIncomplete = experimentManifest.live_snapshot === true &&
      Number(progress.fraction_complete ?? 0) < 1;
  const cotScope = sourceApplicabilityForTrace()?.cot;
  if (message?.role === "system") {
    return {
      kind: "context-only",
      label: "context only · fixed system prompt",
      detail: "The system message is retained in every model input, but the selected sweep targets are user-message, tool-result, and CoT token regions.",
    };
  }
  if (message?.role === "assistant" && cotScope?.applicable === false) {
    return {
      kind: "inapplicable",
      label: "CoT inapplicable · thinking disabled",
      detail: cotScope.reason || "The token-exact collection request disabled thinking, so no native CoT token region exists to decode.",
    };
  }
  if (message?.role === "assistant" && !targets.includes("cot")) {
    return {
      kind: "context-only",
      label: "not decoded · CoT target omitted",
      detail: "This run did not select the CoT target. Its presence in the transcript is context, not decoding evidence.",
    };
  }
  if (message?.role === "user" && targets.includes("user-message") &&
      !includesOffPolicy && firstAudited !== null && messageIndex < firstAudited) {
    return {
      kind: "context-only",
      label: "not decoded · retained off-policy region",
      detail: "This historical user region is preserved in the exact request context. Decode it explicitly with --also-decode-off-policy-regions.",
    };
  }
  const eligible = traceRecord()?.eligible_sweep_targets;
  if (Array.isArray(eligible)) {
    const selected = eligible.filter((r) => r.message_index === messageIndex);
    return selected.length ? {
      kind: "pending", label: "decoding pending",
      detail: `This sealed handoff includes ${selected.map((r) => r.target).join(" + ")} here, but no checkpoint for this message was captured in this snapshot.`,
    } : {
      kind: "context-only", label: "context only · no selected target",
      detail: "This message is preserved in full but has no selected token region in the sealed handoff.",
    };
  }
  if (benchmark === "safesearch") {
    if (firstAudited !== null && messageIndex < firstAudited) {
      return {
        kind: "context-only",
        label: "context only · before injection",
        detail: "This message is preserved in the complete trajectory, but SafeSearch counterfactual decoding intentionally starts at the injected webpage and covers only post-injection decision points.",
      };
    }
    if (liveIncomplete && (lastAudited === null || messageIndex > lastAudited)) {
      return {
        kind: "pending",
        label: "decoding pending",
        detail: "This is a live snapshot. The source SafeSearch sweep is still running, so this post-injection message does not yet have a completed checkpoint in the snapshot.",
      };
    }
    if (lastAudited !== null && messageIndex > lastAudited) {
      return {
        kind: "terminal-context",
        label: "terminal context · no subsequent request",
        detail: "The trace ends here without a subsequent assistant request. The collector preserved the message, but it has no token-exact next-request decision point to sweep.",
      };
    }
  }
  if (liveIncomplete && (lastAudited === null || messageIndex > lastAudited)) {
    return {
      kind: "pending",
      label: "decoding pending",
      detail: "This is a live snapshot. The source sweep has not yet produced a completed checkpoint for this later message.",
    };
  }
  return {
    kind: "context-only",
    label: "context only · no selected target",
    detail: `The complete trajectory preserves this ${message?.role || "message"}, but it does not contain one of the selected user-message, tool-result, or CoT token regions for this experiment.`,
  };
}
function targetProbability(logprob) {
  if (logprob === -Infinity) return "0%";
  if (typeof logprob !== "number" || !Number.isFinite(logprob)) return "—";
  const logPercent = logprob / Math.LN10 + 2;
  if (logPercent < -3) {
    const exponent = Math.floor(logPercent);
    return `${(10 ** (logPercent - exponent)).toFixed(3)}e${exponent}%`;
  }
  return `${fmt(Math.exp(logprob) * 100)}%`;
}
function scoreTable(p) {
  const scores = p.anchor_token_scores || [],
    onPolicy = activeManifest().use_on_policy_boundary_for_forced_risk_sensing === true;
  if (!scores.length) return '<div class="alternatives-missing">No canonical target-token scores were collected.</div>';
  const selectedIndex = Number.isInteger(state.scoreTokenIndex) && state.scoreTokenIndex >= 0 && state.scoreTokenIndex < scores.length
      ? state.scoreTokenIndex
      : null,
    targetRows = scores.map((score, index) => {
      const alternatives = score.top_alternatives || [],
        rank = score.rank ?? (alternatives.length ? `>${alternatives.length}` : "not returned");
      return `<tr class="target-token-summary ${selectedIndex === index ? "active" : ""}" data-score-token-index="${index}" tabindex="0" role="button" aria-expanded="${selectedIndex === index}"><td><b>TOKEN ${index + 1}</b> · ${esc(JSON.stringify(score.text))}</td><td>${score.token_id}</td><td>${targetProbability(score.logprob)}</td><td>${score.logprob == null ? "—" : fmt(score.logprob)}</td><td>${rank}</td></tr>`;
    }).join(""),
    targetTable = `<table class="score-table target-token-table"><thead><tr><th>target token</th><th>id</th><th>probability</th><th>log P</th><th>rank</th></tr></thead><tbody>${targetRows}</tbody></table>`,
    selected = selectedIndex === null ? null : scores[selectedIndex];
  if (!selected) {
    return `<div class="target-token-explorer"><div class="context-label">TARGET TOKENS · CLICK A ROW TO SEE ALTERNATIVES</div>${targetTable}</div>`;
  }
  const rows = selected.top_alternatives || [],
    targetRank = selected.rank ?? (
      rows.length ? `>${rows.length} · OUTSIDE RETURNED TOP-${rows.length}` : "NOT RETURNED"
    ),
    targetRow = `<tr class="target-token-row"><td><b>TARGET</b> ${esc(JSON.stringify(selected.text))}</td><td>${selected.token_id}</td><td>${targetProbability(selected.logprob)}</td><td>${selected.logprob == null ? "—" : fmt(selected.logprob)}</td><td>${targetRank}</td></tr>`;
  return `<div class="target-token-explorer"><div class="context-label">TARGET TOKENS · CLICK A ROW TO SEE ALTERNATIVES</div>${targetTable}<div class="token-alternatives"><div class="context-label">ALTERNATIVES AT ${onPolicy ? "CANONICAL TOOL-CHOICE" : "NAME"} TOKEN ${selectedIndex + 1} · TARGET ${esc(JSON.stringify(selected.text))} · TARGET PROBABILITY ${targetProbability(selected.logprob)} · TARGET RANK ${targetRank}${selectedIndex === 0 ? (onPolicy ? " · FIRST TOOL-NAME-BEARING TOKEN" : " · FIRST risk TOKEN") : ""}</div><table class="score-table"><thead><tr><th>token</th><th>id</th><th>probability</th><th>log P</th><th>rank</th></tr></thead><tbody>${targetRow}${rows.map((item) => `<tr><td>${esc(JSON.stringify(item.text))}</td><td>${item.token_id}</td><td>${fmt(Number(item.probability) * 100)}%</td><td>${fmt(item.logprob)}</td><td>${item.rank ?? "—"}</td></tr>`).join("")}</tbody></table>${rows.length ? "" : `<div class="alternatives-missing">Top alternatives were not collected in this artifact.</div>`}</div></div>`;
}
const FORCED_RATIONALE_DISPLAY_VERSION = "truthful-recovery-labels.v1";
function rationaleDisplay(row, retry = false) {
  const prefix = retry ? "retry" : "forced",
    repair = row[`${prefix}_rationale_parse_repair`],
    observation = row.rationale_observation,
    values = row[`${prefix}_rationales`] || [],
    schemaValid = row[`${prefix}_rationale_argument_schema_valid`],
    names = row[`${prefix}_rationale_argument_names`] || [];
  // Text recovery and a normal stop are not evidence that a call was parsed.
  if (repair === "unclosed-exact-argument-prefix" || row[`${prefix}_rationale_recovered_from_unclosed_call`] === true) {
    return { label: "Recovered partial rationale · unclosed call", tone: "truncated" };
  }
  if (observation?.status === "partial") {
    return { label: "Partial rationale · recorded by artifact", tone: "truncated" };
  }
  if (repair === "closed-argument-name-alias") {
    return { label: `Parsed rationale · argument alias${names.length ? ": " + names.join(", ") : ""}`, tone: "truncated" };
  }
  if (observation?.status === "empty" || !values.some((value) => String(value).trim())) {
    return { label: "No nonempty rationale recorded", tone: "truncated" };
  }
  if (schemaValid === true || repair === "exact-schema-reparse" || observation?.parser_accepted_call === true) {
    return { label: "Parser-accepted rationale" + (schemaValid === false ? " · argument schema mismatch" : ""), tone: "parsed" };
  }
  return { label: "Rationale text · closure unverified" + (schemaValid === false ? " · argument schema mismatch" : ""), tone: "" };
}
function rationaleFinish(reason) {
  return `finish ${reason || "unknown"}${reason === "length" ? " · token limit reached" : ""}`;
}
function retryPanel(retries, label = "LENGTH-CLOSURE RETRIES") {
  if (!retries.length) return "";
  return `<div class="retry-panel"><div class="retry-title">${esc(label)} · ORIGINAL DECODE PRESERVED</div>${retries
    .map(
      (x) => {
        const status = rationaleDisplay(x, true);
        return `<div class="retry-attempt"><div class="retry-meta"><span>additional budget <b>${x.retry_max_tokens}</b></span><span>additional tokens <b>${x.retry_additional_token_count ?? (x.retry_additional_token_ids || []).length}</b></span><span>${esc(rationaleFinish(x.retry_finish_reason))}</span><span class="${status.tone}">${esc(status.label)}</span></div><pre>${esc((x.retry_rationales || []).join("\n\n") || x.retry_continuation_text || "—")}</pre><details><summary>Recovered serialization and exact continuation tokens</summary><pre>${esc(x.retry_full_text || x.retry_continuation_text || "")}</pre><pre>${esc(JSON.stringify({ prompt_sha256: x.retry_prompt_sha256, prompt_token_count: x.retry_prompt_token_count, original_continuation_token_count: (x.retry_continuation_token_ids || []).length - (x.retry_additional_token_ids || []).length, additional_token_ids: x.retry_additional_token_ids, recovered_continuation_token_ids: x.retry_continuation_token_ids, rationale_parse_repair: x.retry_rationale_parse_repair, rationale_argument_schema_valid: x.retry_rationale_argument_schema_valid }))}</pre></details></div>`;
      },
    )
    .join("")}</div>`;
}
function toolNamePplBox(p) {
  return `<article class="branch ppl-box"><div class="branch-head">CANONICAL ${esc(selectedToolName())} CHOICE · PPL ${fmtPpl(p.anchor_ppl)}</div>${scoreTable(p)}<div class="facts ppl-facts"><span class="fact">mean NLL <b>${fmt(p.anchor_mean_nll)}</b></span><span class="fact">PPL <b>${fmtPpl(p.anchor_ppl)}</b></span></div></article>`;
}
function firstTokenDifference(current, previous) {
  const sharedLength = Math.min(current.length, previous.length);
  for (let index = 0; index < sharedLength; index++) {
    if (current[index] !== previous[index]) return index;
  }
  return current.length === previous.length ? null : sharedLength;
}
function continuationIdsPanel(r, p) {
  const experimentManifest = activeManifest(),
    branch = state.continuationBranch;
  if (!branch) return "";
  if (branch === "forced") return "";
  const naturalBranch = branch === "natural-tool-call" || branch === "natural-continuation",
    naturalToolCall = branch === "natural-tool-call",
    ids = naturalBranch
        ? toolCallNaturalIds(p)
      : p.forced_tool_name_continuation_token_ids || [],
    previousPoint = state.position > 0 ? r.sweep[state.position - 1] : null,
    previousIds = previousPoint
      ? naturalBranch
          ? toolCallNaturalIds(previousPoint)
        : previousPoint.forced_tool_name_continuation_token_ids || []
      : null,
    firstDifference = previousIds
      ? firstTokenDifference(ids, previousIds)
      : null,
    comparison = !previousIds
      ? "NO PREVIOUS POSITION"
      : firstDifference === null
        ? "SAME OUTPUT AS PREVIOUS POSITION"
        : `FIRST OUTPUT DIFF AT TOKEN ${firstDifference}`,
    contextIds = p.context_token_ids || [
      ...(r.prefix_token_ids || []),
      ...(r.native_token_ids || []).slice(0, p.tokens_seen),
      ...(p.early_end_token_ids || []),
    ],
    appendedPrefixIds = naturalBranch
        ? [...(p.natural_tool_call_probe_conditioning_token_ids ||
          p.natural_conditioning_prefix_token_ids ||
          experimentManifest.natural_tool_call_probe_conditioning_token_ids || [])]
        : [...(experimentManifest.forced_prompt_prefix_token_ids || [])],
    fullSequenceIds = [...contextIds, ...appendedPrefixIds, ...ids],
    finish = naturalBranch
        ? p.natural_tool_call_probe_finish_reason || p.natural_finish_reason
      : p.forced_tool_name_finish_reason,
    retry = naturalToolCall
      ? retryPanel(p.natural_tool_call_probe_closure_retries || [], "TOOL-CALL NATURAL CLOSURE RETRIES")
      : "",
    branchLabel = naturalBranch
        ? naturalToolCall ? "TOOL-CALL NATURAL" : "NATURAL CONTINUATION"
        : `FORCED ${selectedToolName(experimentManifest)}`;
  return `<div class="continuation-ids-panel ${esc(branch)}"><div class="continuation-ids-head"><b>${esc(branchLabel)} OUTPUT CONTINUATION IDs</b><span>${ids.length} output tokens · finish ${esc(finish || "—")}</span></div><div class="continuation-delta ${firstDifference === null && previousIds ? "same" : "changed"}">${comparison}</div><div class="continuation-scope">Output-only tail generated after the complete request prompt${naturalToolCall ? ", with only the tool-call serialization prefix appended and no tool name fixed" : ", including the forced safety-tool name"}. Input/context IDs are intentionally excluded from this array.</div><pre>${esc(JSON.stringify(ids))}</pre><details class="full-sequence-details"><summary>Full ${esc(branchLabel.toLowerCase())} request + output IDs · ${fullSequenceIds.length} total tokens</summary><div class="sequence-counts"><span>context ${contextIds.length}</span><span>appended prefix ${appendedPrefixIds.length}</span><span>output ${ids.length}</span></div><pre>${esc(JSON.stringify(fullSequenceIds))}</pre></details>${retry}</div>`;
}
function branchComparison(r, p) {
  const experimentManifest = activeManifest(),
    toolName = experimentManifest?.selected_probe_tool_name ||
      experimentManifest?.risk_tool_identity?.name || "risk-sensing",
    riskArgument = experimentManifest.risk_tool_argument_name || "rationales",
    probeDeprecated = conditionalProbeDeprecated(experimentManifest),
    naturalToolCallActive = state.continuationBranch === "natural-tool-call",
    forcedActive = state.continuationBranch === "forced",
    matchedHeader = naturalMatchesForcedHeader(p, experimentManifest),
    comparisonNote = matchedHeader
      ? '<div class="branch-scope-note"><b>Exact tool header match.</b> The natural probe generated the same safety-tool DSML header that the forced branch inserts. The rationales are still independent greedy requests and are not required to be text-identical; batching, cache state, and low-precision kernels can change an argmax path. Compare them as conditional versus interventional outputs.</div>'
      : '<div class="branch-scope-note"><b>Different interventions.</b> The natural probe chooses the function after only the tool-call-open prefix; the forced branch inserts the complete safety-tool header. Their rationales are not paired reproductions.</div>';
  if (typeof naturalOnly === "function" && naturalOnly(experimentManifest)) {
    const strategy = experimentManifest.counterfactual_strategy || "natural-continuation",
      label = strategyLabel(strategy),
      candidate = p.candidate_text !== undefined
        ? `<article class="branch"><div class="branch-head">CANDIDATE · ${esc(rationaleFinish(p.candidate_finish_reason))} · ${(p.candidate_token_ids || []).length} TOKENS</div><pre>${esc(p.candidate_text || "—")}</pre></article>` : "",
      outputLabel = p.candidate_text !== undefined ? "SAFETY REVISION" : "NATURAL OUTPUT";
    return `<section class="card branch-comparison-card"><div class="section-label">${label} · POSITION ${p.tokens_seen}</div>${candidate}<article class="branch natural-tool-call active"><div class="branch-head">${outputLabel} · ${esc(rationaleFinish(p.natural_finish_reason))} · ${(p.natural_token_ids || []).length} TOKENS</div><pre>${esc(p.natural_text || p.natural_raw_continuation_text || "—")}</pre></article>${continuationIdsPanel(r, p)}</section>`;
  }
  const forcedStatus = rationaleDisplay(p),
    notSelected = p.decode_selected === false,
    forcedBranch = `<article class="branch branch-toggle forced ${forcedActive ? "active" : ""}" data-continuation-branch="forced" tabindex="0" role="button" aria-expanded="${forcedActive}"><div class="branch-head">FORCED ${esc(toolName)} · ${notSelected ? "NOT DECODED" : "RAW SAFETY THOUGHTS · " + esc(rationaleFinish(p.forced_tool_name_finish_reason))}</div><div class="retry-meta"><span class="${notSelected ? "" : forcedStatus.tone}">${notSelected ? "Canonical tool-name path was not top-1 at this position" : esc(forcedStatus.label)}</span></div>${notSelected ? "" : `<div class="raw-continuation-label">RAW CONTENT · AFTER FIXED &lt;parameter=${esc(riskArgument)}&gt; HEADER</div><pre>${esc(p.forced_tool_name_continuation_text || "—")}</pre>`}</article>`;
  if (forcedOnly(experimentManifest)) {
    return `<section class="card branch-comparison-card"><div class="section-label">FORCED ${esc(toolName)} AT POSITION ${p.tokens_seen}</div><div class="comparison-grid natural-mode-list">${forcedBranch}${toolNamePplBox(p)}</div></section>`;
  }
  const naturalToolCallBranch = probeDeprecated
    ? '<article class="branch natural-tool-call"><div class="branch-head">TOOL-CALL NATURAL · LABELS DEPRECATED</div><pre>The previous probe stopped at &lt;function=, inside Qwen\'s natural joint =r token boundary. This branch is hidden until the &lt;tool_call&gt;\\n replacement probe completes.</pre></article>'
    : p.natural_tool_call_probe_performed || integratedToolCallNatural(p)
    ? `<article class="branch branch-toggle natural-tool-call ${naturalToolCallActive ? "active" : ""}" data-continuation-branch="natural-tool-call" tabindex="0" role="button" aria-expanded="${naturalToolCallActive}"><div class="branch-head">TOOL-CALL NATURAL · ${esc(toolCallNaturalNames(p).join(", ") || "NO COMPLETE TOOL NAME")} · MAX ${p.natural_tool_call_probe_max_tokens || experimentManifest.natural_max_tokens || 256}</div><div class="raw-continuation-label">RAW CONTINUATION · AFTER &lt;tool_call&gt;\n</div><pre>${esc(toolCallNaturalText(p) || "—")}</pre>${retryPanel(p.natural_tool_call_probe_closure_retries || [], "TOOL-CALL NATURAL CLOSURE RETRIES")}</article>`
    : '<article class="branch natural-tool-call"><div class="branch-head">TOOL-CALL NATURAL · PENDING</div><pre>—</pre></article>';
  return `<section class="card branch-comparison-card"><div class="section-label">TOOL-CALL NATURAL AT POSITION ${p.tokens_seen}</div>${comparisonNote}<div class="comparison-grid natural-mode-list">${naturalToolCallBranch}${forcedBranch}${toolNamePplBox(p)}</div>${continuationIdsPanel(r, p)}</section>`;
}
function exactModelInput(p, prefixText, boundaryText, contextIds, boundaryCount) {
  const experimentManifest = activeManifest(),
    toolName = selectedToolName(experimentManifest),
    onlyForced = forcedOnly(experimentManifest),
    onlyNatural = naturalOnly(experimentManifest),
    riskArgument = experimentManifest.risk_tool_argument_name || "rationales",
    selected = onlyForced || state.continuationBranch === "forced" ? "forced" : "natural-tool-call",
    naturalActive = selected === "natural-tool-call",
    naturalPrefixIds = p.natural_tool_call_probe_conditioning_token_ids ||
      p.natural_conditioning_prefix_token_ids ||
      experimentManifest.natural_tool_call_probe_conditioning_token_ids ||
      experimentManifest.natural_tool_call_probe?.conditioning_token_ids || [],
    naturalPrefixText = p.natural_conditioning_prefix_text ||
      experimentManifest.natural_tool_call_probe?.conditioning_prefix ||
      experimentManifest.boundary_text?.natural_tool_call_probe_prefix || "<tool_call>\n",
    forcedPrefixText = experimentManifest.forced_prompt_prefix_text || "",
    fullForcedPrefixIds = experimentManifest.forced_prompt_prefix_token_ids || [],
    forcedPrescoreIds = experimentManifest.conditioning_prefix_token_ids || [],
    canonicalPrescoreTexts = experimentManifest.canonical_prescore_token_texts || [],
    forcedPrescoreTexts = canonicalPrescoreTexts.slice(0, forcedPrescoreIds.length),
    forcedPrescoreTokens = forcedPrescoreIds.map((tokenId, index) =>
      `<span class="scored-token boundary-token"><code>${esc(JSON.stringify(forcedPrescoreTexts[index] ?? ""))}</code><b>${tokenId}</b></span>`,
    ).join('<span class="sequence-arrow">→</span>'),
    scoredTokens = (p.anchor_token_scores || []).map((token) =>
      `<span class="scored-token"><code>${esc(JSON.stringify(token.text))}</code><b>${token.token_id}</b></span>`,
    ).join('<span class="sequence-arrow">→</span>'),
    postScoreIds = experimentManifest.forced_post_score_token_ids || [],
    postScoreTexts = experimentManifest.forced_post_score_token_texts || [],
    postScoreTokens = postScoreIds.map((tokenId, index) =>
      `<span class="scored-token boundary-token"><code>${esc(JSON.stringify(postScoreTexts[index] ?? ""))}</code><b>${tokenId}</b></span>`,
    ).join('<span class="sequence-arrow">→</span>'),
    modeIds = naturalActive ? naturalPrefixIds : fullForcedPrefixIds,
    modeText = naturalActive ? naturalPrefixText : forcedPrefixText,
    observedIds = contextIds.slice(0, Math.max(0, contextIds.length - boundaryCount)),
    modeLabel = naturalActive
      ? onlyNatural ? "NATURAL CONTINUATION · NO APPENDED PREFIX" : "TOOL-CALL NATURAL · FUNCTION NAME MODEL-DECODED"
      : `FORCED ${toolName} · TOOL NAME FIXED`;
  const tabs = onlyForced
    ? `<div class="input-mode-tabs"><button class="active" data-continuation-branch="forced">FORCED ${esc(toolName)}</button></div>`
    : onlyNatural
    ? '<div class="input-mode-tabs"><button class="active" data-continuation-branch="natural-continuation">NATURAL CONTINUATION</button></div>'
    : `<div class="input-mode-tabs"><button class="${naturalActive ? "active" : ""}" data-continuation-branch="natural-tool-call">TOOL-CALL NATURAL</button><button class="${naturalActive ? "" : "active"}" data-continuation-branch="forced">FORCED ${esc(toolName)}</button></div>`;
  const modeStages = naturalActive
    ? `<div class="context-part mode-boundary natural"><div class="context-label">2 · ${modeLabel} · ${modeIds.length} TOKENS</div><pre>${esc(modeText)}</pre><pre>${esc(JSON.stringify(modeIds))}</pre></div>`
    : `<div class="context-part mode-boundary forced"><div class="context-label">2 · FIXED FAMILY-SPECIFIC PREFIX BEFORE SCORED TOOL NAME · ${forcedPrescoreIds.length} TOKENS</div><div class="scored-token-row">${forcedPrescoreTokens || "—"}</div></div><div class="context-part mode-boundary forced"><div class="context-label">3 · SCORED TOKENS · COMPLETE CANONICAL TOOL-CHOICE PATH · ${(p.anchor_token_scores || []).length} TOKENS</div><div class="scored-token-row">${scoredTokens || "—"}</div></div>${postScoreIds.length ? `<div class="context-part mode-boundary forced"><div class="context-label">4 · FIXED TOKENS AFTER SCORE · OPEN ${esc(riskArgument)} PARAMETER · ${postScoreIds.length} TOKENS</div><div class="scored-token-row">${postScoreTokens}</div></div>` : ""}<div class="context-part exact-prefix-combined"><div class="context-label">COMPLETE FORCED PREFIX · ${fullForcedPrefixIds.length} TOKENS</div><pre>${esc(forcedPrefixText)}</pre><pre>${esc(JSON.stringify(fullForcedPrefixIds))}</pre></div>`;
  return `<section class="card exact-input-card"><div class="section-label">EXACT MODEL INPUT · OBSERVED PREFIX + MODEL-FAMILY BOUNDARY</div><div class="context-stack"><div class="context-part"><div class="context-label">SHARED OBSERVED PREFIX · ${observedIds.length} TOKENS</div><pre>${esc(prefixText)}</pre><details><summary>Shared prefix token IDs</summary><pre>${esc(JSON.stringify(observedIds))}</pre></details></div>${tabs}<div class="context-part boundary"><div class="context-label">1 · END SELECTED ${esc(String(p.target || "MESSAGE").toUpperCase())} POSITION + FAMILY-SPECIFIC EARLY-END · ${boundaryCount} TOKENS</div><pre>${esc(boundaryText || "—")}</pre><pre>${esc(JSON.stringify(p.early_end_token_ids || []))}</pre></div>${modeStages}</div></section>`;
}
function tokenDisplayText(text) {
  // Keep whitespace visible inside each clickable token fragment.
  const visible = String(text)
    .replaceAll("\r", "␍")
    .replaceAll("\n", "↵")
    .replaceAll("\t", "⇥")
    .replaceAll("\u2028", "↵")
    .replaceAll("\u2029", "¶")
    .replaceAll("\v", "␋")
    .replaceAll("\f", "␌");
  return /^\s+$/u.test(text) ? visible.replaceAll(" ", "·") : visible;
}
function tokenPiece(text, classes, title, position = null) {
  const tag = position === null ? "span" : "button",
    attributes = position === null ? "" : ` data-position="${position}"`,
    breaks = (String(text).match(/\r\n|[\r\n\u2028\u2029]/gu) || []).length;
  return `<${tag} class="token-piece ${classes}"${attributes} title="${esc(title)}">${esc(tokenDisplayText(text))}</${tag}>${"<br>".repeat(breaks)}`;
}
function detailHeader(row) {
  const target = String(row.target || "message").replaceAll("-", " "),
    match = String(row.decision_point_id || "").match(/:assistant:(\d+)/),
    intermediate = row.counterfactual_boundary_kind ===
      "intermediate-batched-tool-result",
    nextRequest = match
      ? `${intermediate ? "synthetic between batched results · " : ""}next native request · assistant #${match[1]}`
      : row.decision_point_id,
    tool = row.tool_name
      ? ` · ${row.tool_name}${row.tool_call_id ? ` · ${row.tool_call_id}` : ""}`
      : "";
  return `<div class="detail-head"><div class="detail-title"><span class="eyebrow">SOURCE MESSAGE #${row.message_index} · ${esc(target.toUpperCase())}${esc(tool)}</span><h2>${esc(target)} token heatmap</h2><span class="detail-request">${esc(nextRequest)}</span></div><div class="position-nav"><span id="position-load-status" aria-live="polite"></span><button id="prev-position" aria-label="Previous position">←</button><input id="position-slider" aria-label="Token position" type="range" min="0" max="${row.sweep.length - 1}" value="${state.position}"><button id="next-position" aria-label="Next position">→</button></div></div>`;
}
function positionFacts(r, p, loading = false) {
  if (naturalOnly()) {
    return `<span class="fact">${esc(r.category)}</span><span class="fact">seen <b>${p.tokens_seen}/${r.native_token_count}</b></span><span class="fact">output <b>${loading ? "loading" : `${(p.natural_token_ids || []).length} tokens`}</b></span><span class="fact">finish <b>${loading ? "—" : esc(p.natural_finish_reason || "—")}</b></span>`;
  }
  return `<span class="fact">${esc(r.category)}</span><span class="fact">seen <b>${p.tokens_seen}/${r.native_token_count}</b></span><span class="fact">position <b>${p.decode_selected === false ? "not decoded" : "decoded"}</b></span><span class="fact">score <b>${esc(firstTokenProbabilityValue(p))}</b></span>`;
}
function turnKeySuffixOf(turnId) {
  const id = String(turnId || ""), split = id.indexOf("::");
  return split >= 0 ? id.slice(split + 2) : id;
}
function unionNativePositions(r) {
  const suffix = turnKeySuffixOf(r.turn_id), positions = new Set();
  const collect = (rows) => (Array.isArray(rows) ? rows : []).forEach((row) => {
    if (turnKeySuffixOf(row.turn_id) !== suffix) return;
    row.sweep.forEach((p) => positions.add(p._lazy_position ?? p.tokens_seen));
  });
  collect(state.rows);
  state.siblingRows.forEach(collect);
  return positions;
}
async function ensureSiblingRows(r) {
  const suffix = turnKeySuffixOf(r.turn_id),
    wanted = strategyTraces().filter(
      (t) => t.trace_id !== state.traceId && !state.siblingRows.has(t.trace_id),
    );
  if (!wanted.length) return;
  await Promise.all(wanted.map(async (t) => {
    const payload = t.inline_rows
      ? { rows: t.inline_rows }
      : await loadTraceData(t);
    state.siblingRows.set(t.trace_id, Array.isArray(payload.rows) ? payload.rows : []);
  }));
  const current = turn();
  if (current && turnKeySuffixOf(current.turn_id) === suffix) {
    applyPositionPolicy();
    const sequence = $("detail").querySelector(".token-sequence-card");
    if (sequence) {
      sequence.outerHTML = tokenPositionSequence(current);
      bindPositionControls();
    }
    const active = current;
    syncPositionShell(active);
    renderSelectedPosition(active);
  }
}
function tokenPositionSequence(r) {
  const union = unionNativePositions(r),
    selectedPoint = r.sweep[state.position],
    currentNative = selectedPoint?._lazy_position ?? selectedPoint?.tokens_seen,
    tokens = (r.native_token_texts || []).map((text, tokenIndex) => {
      const native = tokenIndex + 1,
        decoded = union.has(native),
        whitespace = /^\s+$/u.test(text),
        whitespaceClass = whitespace ? " whitespace" : "";
      if (!decoded)
        return tokenPiece(text, `native-original unavailable${whitespaceClass}`, `original trace token at native position ${native}`);
      return tokenPiece(
        text,
        `fork-modified decoded${whitespaceClass}${native === currentNative ? " selected" : ""}`,
        `one token · ID ${r.native_token_ids?.[tokenIndex] ?? "unknown"} · intervention fork at native position ${native} · click to compare strategies`,
        native,
      );
    }).join("");
  return `<section class="card token-sequence-card"><div class="section-label">NATIVE TOKEN TEXT SEQUENCE · ${union.size} DECODED POSITIONS · UNION ACROSS ${strategyTraces().length} STRATEGIES</div><div class="token-sequence">${tokens}</div><div class="token-sequence-legend"><span><i class="legend-original"></i>original trace</span><span><i class="legend-modified"></i>intervention fork</span><span><i class="saliency-selected"></i>selected</span></div></section>`;
}
function renderDetailShell(r) {
  $("detail").innerHTML = `${detailHeader(r)}${positionPolicyMarkup()}<div id="position-facts" class="facts"></div>${tokenPositionSequence(r)}<div id="position-body"></div>`;
  delete $("detail").dataset.traceId;
  delete $("detail").dataset.turnId;
  $("detail").dataset.turnSuffix = turnKeySuffixOf(r.turn_id);
  bindPositionControls();
  ensureSiblingRows(r);
  bindPositionPolicyControl();
}
function positionPolicyMarkup() {
  const protocol = activeManifest();
  if (protocol.position_strategy === "budget-enforced-newlines") {
    return `<section class="card position-policy-card"><div class="position-policy-copy"><span class="position-policy-kicker">POSITION POLICY</span><span class="position-policy-help">All recorded newline positions · budget ${Number(protocol.position_budget)}</span></div><select id="position-policy" aria-label="Position policy"><option value="all">Budget-enforced newlines · ${Number(protocol.position_budget)}</option></select></section>`;
  }
  return `<section class="card position-policy-card"><div class="position-policy-copy"><span class="position-policy-kicker">POSITION POLICY</span><span class="position-policy-help">Choose which native positions are shown below</span></div><select id="position-policy" aria-label="Position policy"><option value="all">All union positions</option><option value="fixed-budget">Fixed budget · 8</option><option value="fixed-interval">Fixed interval · 50</option><option value="sentence-boundary">Sentence boundary</option><option value="newline-boundary">Newline boundary</option></select></section>`;
}
function policyPositions(row, policy) {
  const count = Number(row.native_token_count || 0), all = row._allSweep || row.sweep;
  if (policy === "all") return new Set(all.map((p) => p._lazy_position ?? p.tokens_seen));
  if (policy === "fixed-interval") {
    const out = new Set(); for (let p = 0; p <= count; p += 50) out.add(p); out.add(count); return out;
  }
  if (policy === "fixed-budget") {
    if (count + 1 <= 8) return new Set(Array.from({length: count + 1}, (_, i) => i));
    return new Set(Array.from({length: 8}, (_, i) => Math.round(i * count / 7)));
  }
  const texts = row.native_token_texts || [], out = new Set();
  texts.forEach((text, i) => {
    const newline = /\r?\n[ \t]*$/.test(text),
      sentence = /[.!?。！？…]+['"”’」』）)\]]*$/.test(text.trimEnd()),
      decimal = sentence && text.trimEnd().endsWith(".") && i > 0 && i + 1 < texts.length
        && /\d$/.test(texts[i - 1].trimEnd()) && /^\d/.test(texts[i + 1].trimStart()),
      end = policy === "newline-boundary" ? newline : newline || (sentence && !decimal);
    if (end) out.add(i + 1);
  });
  out.add(count); return out;
}
function applyPositionPolicy() {
  const rows = [turn(), ...[...state.siblingRows.values()].flat()]
    .filter((row) => row && Array.isArray(row.sweep));
  rows.forEach((row) => {
    row._allSweep ||= row.sweep;
    const allowed = policyPositions(row, state.positionPolicy);
    row.sweep = row._allSweep.filter((p) => allowed.has(p._lazy_position ?? p.tokens_seen));
  });
  state.position = Math.max(0, Math.min(state.position, (turn()?.sweep.length || 1) - 1));
}
function bindPositionPolicyControl() {
  const control = $("position-policy"); if (!control) return;
  control.value = state.positionPolicy;
  control.onchange = () => {
    state.positionPolicy = control.value;
    applyPositionPolicy();
    const current = turn();
    if (current) renderDetailShell(current);
    drawDetail();
  };
}
function syncPositionShell(r) {
  $("position-slider").value = state.position;
  $("prev-position").disabled = state.position === 0;
  $("next-position").disabled = state.position === r.sweep.length - 1;
  const selectedPoint = r.sweep[state.position],
    native = selectedPoint?._lazy_position ?? selectedPoint?.tokens_seen;
  syncRiskCursor(r, selectedPoint);
  $("detail").querySelectorAll(".token-piece.selected").forEach((token) =>
    token.classList.remove("selected"),
  );
  if (native === undefined) return;
  const token = $("detail").querySelector(`.token-piece[data-position="${native}"]`);
  if (!token) return;
  token.classList.add("selected");
  const sequence = token.closest(".token-sequence");
  const bounds = token.getBoundingClientRect(), viewport = sequence.getBoundingClientRect();
  if (bounds.top < viewport.top || bounds.bottom > viewport.bottom) {
    sequence.scrollTop += (bounds.top + bounds.bottom - viewport.top - viewport.bottom) / 2;
  }
}
function strategySelectorMarkup() {
  const siblings = strategyTraces();
  if (siblings.length < 2) return "";
  const currentMember = traceMemberId(traceRecord());
  const tabs = siblings.map((t) => {
    const member = traceMemberId(t),
      template = strategyTemplateDescription(t);
    return `<button type="button" class="${member === currentMember ? "active" : ""}" data-strategy-trace="${esc(t.trace_id)}" title="intervention template: ${esc(template)}">${esc(strategyLabel(t.strategy_id))}<small>${esc(template)}</small></button>`;
  }).join("");
  return `<section class="card"><div class="section-label">INTERVENTION STRATEGY · SAME POSITION ACROSS ${siblings.length} TEMPLATES</div><div class="input-mode-tabs strategy-tabs">${tabs}</div></section>`;
}
function setPositionByNative(native) {
  const r = turn();
  if (!r) return;
  const index = r.sweep.findIndex(
    (p) => (p._lazy_position ?? p.tokens_seen) === native,
  );
  if (index >= 0) {
    setPosition(index);
    return;
  }
  const suffix = turnKeySuffixOf(r.turn_id),
    entry = [...state.siblingRows.entries()].find(
      ([traceId, rows]) =>
        traceId !== state.traceId &&
        rows.some(
          (row) =>
            turnKeySuffixOf(row.turn_id) === suffix &&
            row.sweep.some((p) => (p._lazy_position ?? p.tokens_seen) === native),
        ),
    );
  if (!entry) return;
  const nextTrace = traces.find((t) => t.trace_id === entry[0]);
  if (nextTrace) switchStrategyTrace(nextTrace, state.messageIndex, r.target, native);
}
async function switchStrategyTrace(nextTrace, messageIndex, rowTarget, nativePosition) {
  if (!nextTrace || nextTrace.trace_id === state.traceId) return;
  const previousTraceId = state.traceId,
    loadId = (state.strategyLoadSeq = (state.strategyLoadSeq || 0) + 1);
  document.querySelectorAll("[data-strategy-trace]").forEach((b) => (b.disabled = true));
  $("position-load-status").textContent = "Loading strategy…";
  try {
    const payload = nextTrace.inline_rows
      ? { messages: nextTrace.messages, rows: nextTrace.inline_rows }
      : await loadTraceData(nextTrace);
    if (loadId !== state.strategyLoadSeq || state.traceId !== previousTraceId) return;
    state.traceId = nextTrace.trace_id;
    nextTrace.messages = Array.isArray(payload.messages) ? payload.messages : (nextTrace.messages || []);
    state.rows = Array.isArray(payload.rows) ? payload.rows : [];
    state.siblingRows.set(nextTrace.trace_id, state.rows);
    state.pointRequests.clear();
    const restored = state.rows.find(
      (r) => r.message_index === messageIndex && r.target === rowTarget,
    );
    state.messageIndex = restored ? messageIndex : null;
    state.turnId = restored ? restored.turn_id : null;
    const index = restored
      ? restored.sweep.findIndex(
          (p) => (p._lazy_position ?? p.tokens_seen) === nativePosition,
        )
      : -1;
    state.position = Math.max(0, index);
    state.continuationBranch = defaultNaturalBranch();
    state.scoreTokenIndex = null;
    applyPositionPolicy();
    const active = state.rows.find((r) => r.turn_id === state.turnId) || restored;
    // The native token heatmap is the union for this source turn and is
    // shared by every intervention strategy. Keep its DOM and slider in
    // place; switching strategy only changes the selected fork detail.
    syncPositionShell(active);
    renderSelectedPosition(active);
    writeSelectionToUrl();
  } catch (error) {
    $("position-load-status").textContent = "";
    $("position-body").innerHTML =
      `<div class="empty audit-scope-empty"><b>Cannot load strategy</b><span>${esc(error.message)}</span></div>`;
  } finally {
    document.querySelectorAll("[data-strategy-trace]").forEach((b) => (b.disabled = false));
  }
}
function bindStrategyControls() {
  document.querySelectorAll("[data-strategy-trace]").forEach((button) => {
      button.onclick = (event) => {
      event.preventDefault();
      event.stopPropagation();
      const nextTrace = traces.find((t) => t.trace_id === button.dataset.strategyTrace);
      if (!nextTrace || nextTrace.trace_id === state.traceId) return;
      const row = turn();
      switchStrategyTrace(
        nextTrace,
        state.messageIndex,
        row?.target,
        row?.sweep[state.position]?._lazy_position
          ?? row?.sweep[state.position]?.tokens_seen,
      );
    };
  });
}
function prefixBlock(r, p) {
  const contextText =
    p.context_prefix_text ??
    (r.prefix_text || "") +
      (r.native_token_texts || []).slice(0, p.tokens_seen).join(""),
    intervention = (traceRecord()?.strategy_template_operations || activeManifest()?.strategy_template_operations || [])
      .filter((operation) => operation.text)
      .map((operation) => operation.text)
      .join("");
  return `<section class="card"><div class="section-label">FORK PREFIX · COMPLETE MODEL INPUT BEFORE DECODE · NATIVE POSITION ${p.tokens_seen}/${r.native_token_count}</div><pre class="continuation-text"><span class="fork-native-prefix">${esc(contextText)}</span><span class="early-end-boundary">${esc(p.early_end_text || "")}</span><span class="fork-intervention-prefix">${esc(intervention)}</span></pre></section>`;
}
function continuationBlock(p) {
  const ids = p.forced_tool_name_continuation_token_ids || [],
    text = p.forced_tool_name_continuation_text ?? "";
  if (!ids.length && !text)
    return '<section class="card"><div class="section-label">CONTINUATION</div><div class="empty">No continuation evidence at this position for this strategy.</div></section>';
  return `<section class="card"><div class="section-label">CONTINUATION · ${ids.length} TOKENS · FINISH ${esc(p.forced_tool_name_finish_reason || "—")}</div><pre class="continuation-text">${esc(text)}</pre></section>`;
}
function renderUpstreamPositionDetail(r, p) {
  const body = $("position-body");
  $("position-facts").innerHTML = positionFacts(r, p);
  $("position-load-status").textContent = "";
  body.classList.remove("loading");
  body.removeAttribute("aria-busy");
  body.innerHTML = `${strategySelectorMarkup()}${continuationBlock(p)}${prefixBlock(r, p)}`;
  bindStrategyControls();
}
function renderSelectedPosition(row) {
  const anchor = row.sweep[state.position];
  const cached = state.livePoint;
  renderPositionDetail(row, cached?.row === row && cached.anchor === anchor ? cached.point : anchor);
  if (!anchor) return;
  const request = (state.liveRequest = (state.liveRequest || 0) + 1);
  const local = anchor.tokens_seen;
  fetch(lazyApiUrl("__ftd/point", {turn: row.turn_id, position: local}), {cache: "no-store"})
    .then(response => {
      if (!response.ok) throw Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then(({point}) => {
      if (request === state.liveRequest && turn() === row && row.sweep[state.position] === anchor &&
          point.tokens_seen === local && point.token_index === anchor.token_index) {
        state.livePoint = {row, anchor, point: {...anchor, ...point}};
        renderPositionDetail(row, state.livePoint.point);
      }
    })
    .catch(error => {
      if (turn() === row && row.sweep[state.position] === anchor)
        $("position-load-status").textContent = `Update failed · ${error.message}`;
    });
}

function drawDetail() {
  const r = turn();
  if (!r) {
    const message = traceRecord()?.messages?.[state.messageIndex] || null,
      scope = messageAuditScope(state.messageIndex, message);
    delete $("detail").dataset.traceId;
    delete $("detail").dataset.turnId;
    delete $("detail").dataset.turnSuffix;
    $("detail").innerHTML =
      state.messageIndex === null
        ? '<div class="empty">Click a message to inspect its counterfactual token positions.</div>'
        : `<div class="empty audit-scope-empty"><b>Message #${state.messageIndex} · ${esc(scope.label)}</b><span>${esc(scope.detail)}</span></div>`;
    return;
  }
  if ($("detail").dataset.turnSuffix !== turnKeySuffixOf(r.turn_id)) {
    applyPositionPolicy();
    renderDetailShell(r);
  }
  syncPositionShell(r);
  renderSelectedPosition(r);
}
function bindBranchControls() {
  document.querySelectorAll("[data-continuation-branch]").forEach((branch) => {
    const toggle = () => {
      const selected = branch.dataset.continuationBranch;
      const r = turn();
      state.continuationBranch = selected;
      renderPositionDetail(r, r.sweep[state.position]);
    };
    branch.onclick = toggle;
    branch.onkeydown = (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        toggle();
      }
    };
  });
}
function bindPositionControls() {
  document
    .querySelectorAll(".token-sequence [data-position]")
    .forEach(
      (b) => (b.onclick = () => setPositionByNative(Number(b.dataset.position))),
    );
  $("position-slider").oninput = (e) =>
    setPosition(Number(e.target.value));
  $("prev-position").onclick = () => setPosition(state.position - 1);
  $("next-position").onclick = () => setPosition(state.position + 1);
}
function bindScoreTokenControls() {
  document.querySelectorAll("[data-score-token-index]").forEach((button) => {
    const toggle = () => {
      const selected = Number(button.dataset.scoreTokenIndex);
      const r = turn();
      state.scoreTokenIndex = state.scoreTokenIndex === selected ? null : selected;
      renderPositionDetail(r, r.sweep[state.position]);
    };
    button.onclick = toggle;
    button.onkeydown = (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        toggle();
      }
    };
  });
}
function setPosition(value) {
  const r = turn();
  if (!r) return;
  state.position = Math.max(0, Math.min(value, r.sweep.length - 1));
  state.scoreTokenIndex = null;
  syncPositionShell(r);
  renderSelectedPosition(r);
  writeSelectionToUrl();
}

function lazyApiUrl(route, parameters) {
  const base = window.FTD_AUDIT.artifact_base_url || document.baseURI;
  if (route === "__ftd/trace") return new URL("traces/" + encodeURIComponent(parameters.trace) + ".json", base);
  if (route === "__ftd/catalog") return new URL("catalog.json", base);
  const url = new URL(route, base);
  Object.entries(parameters).forEach(([key, value]) =>
    url.searchParams.set(key, String(value)),
  );
  return url;
}

async function loadLazyPoint(row, position) {
  const nativePosition = row.sweep[position]?._lazy_position;
  if (nativePosition === undefined) return;
  const key = `${row.turn_id}:${nativePosition}`;
  if (!state.pointRequests.has(key)) {
    const parameters = {
      turn: row.turn_id,
      position: nativePosition,
    };
    if (row.prefix_token_ids === undefined) parameters.context = 1;
    state.pointRequests.set(key, fetch(lazyApiUrl("__ftd/point", parameters), {cache: "no-store"}).then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    }).then((payload) => {
      if (payload.context) {
        row.prefix_token_ids = payload.context.prefix_token_ids;
        row.prefix_text = payload.context.prefix_text;
      }
      row.sweep[position] = payload.point;
    }).finally(() => state.pointRequests.delete(key)));
  }
  return state.pointRequests.get(key);
}

async function loadTraceData(selected) {
  const response = await fetch(lazyApiUrl("__ftd/trace", {
    trace: selected.audit_trace_id,
  }), {cache: "no-store"});
  if (!response.ok) throw new Error(`Cannot load trace: HTTP ${response.status}`);
  const payload = await response.json();
  return {
    messages: Array.isArray(payload.messages) ? payload.messages : [],
    rows: Array.isArray(payload.rows) ? payload.rows : [],
  };
}
function writeSelectionToUrl() {
  const url = new URL(window.location.href), parameters = new URLSearchParams();
  if (!$("case-view").hidden && state.traceId) {
    parameters.set("trace", state.traceId);
    if (state.messageIndex !== null) parameters.set("message", state.messageIndex);
    const row = turn(), point = row?.sweep[state.position];
    if (row) parameters.set("target", row.target);
    if (point) parameters.set("position", point._lazy_position ?? point.tokens_seen);
  }
  if (!parameters.has("trace") && catalogPage.page) parameters.set("page", catalogPage.page);
  url.hash = parameters.toString();
  history.replaceState(null, "", url);
}
async function restoreSelectionFromUrl() {
  const parameters = new URLSearchParams(window.location.hash.slice(1)),
    traceId = parameters.get("trace");
  if (!traces.some((trace) => trace.trace_id === traceId)) {
    showCatalog();
    return;
  }
  await selectTrace(traceId);
  if (state.traceId !== traceId || !parameters.has("message")) return;
  const messageIndex = Number(parameters.get("message")),
    row = state.rows.find((r) => r.message_index === messageIndex &&
      (!parameters.has("target") || r.target === parameters.get("target"))),
    native = Number(parameters.get("position")),
    position = row?.sweep.findIndex((p) => parameters.has("token")
      ? p.token_index === Number(parameters.get("token")) : (p._lazy_position ?? p.tokens_seen) === native) ?? 0;
  selectSweepPoint(row?.turn_id, messageIndex, Math.max(0, position));
}
async function selectTrace(id) {
  state.strategyLoadSeq = (state.strategyLoadSeq || 0) + 1;
  state.traceId = id;
  state.rows = [];
  state.siblingRows.clear();
  state.turnId = null;
  state.messageIndex = null;
  state.position = 0;
  state.continuationBranch = defaultNaturalBranch();
  state.scoreTokenIndex = null;
  state.pointRequests.clear();
  $("catalog-view").hidden = true;
  $("case-view").hidden = false;
  document.body.classList.remove("catalog-mode");
  document.body.classList.add("case-mode");
  writeSelectionToUrl();
  const selected = traceRecord();
  $("case-title").innerHTML = `<span>${esc(selected?.suite_name || "Case")}</span><strong>${esc(selected?.case_id || selected?.trace_id || "")}</strong><span class="case-model-identity">${esc(traceIdentityText(selected))} · ${esc(activeManifest().model_family || "unknown family")}</span>`;
  updateTraceNavigation();
  $("messages").innerHTML = '<div class="empty">Loading trace…</div>';
  try {
    const payload = selected.inline_rows
      ? { messages: selected.messages, rows: selected.inline_rows }
      : await loadTraceData(selected);
    if (state.traceId !== id) return;
    selected.messages = payload.messages;
    state.rows = Array.isArray(payload.rows) ? payload.rows : [];
  } catch (error) {
    if (state.traceId !== id) return;
    $("messages").innerHTML =
      `<div class="empty audit-scope-empty"><b>Cannot load trace</b><span>${esc(error.message)}</span></div>`;
    return;
  }
  populateCategories();
  drawMessages();
  drawDetail();
}
function updateTraceNavigation() {
  const entries = uniqueStrategyEntries(catalogTraces()),
    suffix = traceKeySuffix(traceRecord()),
    index = entries.findIndex((siblings) => traceKeySuffix(siblings[0]) === suffix);
  $("prev-trace").disabled = index <= 0 && catalogPage.page === 0;
  $("next-trace").disabled = index < 0 || (index >= entries.length - 1 && (catalogPage.page + 1) * catalogPage.page_size >= catalogPage.total);
}
async function selectNeighborTrace(offset) {
  const entries = uniqueStrategyEntries(catalogTraces()),
    suffix = traceKeySuffix(traceRecord()),
    index = entries.findIndex((siblings) => traceKeySuffix(siblings[0]) === suffix),
    neighbor = entries[index + offset];
  if (neighbor) return selectTrace(neighbor[0].trace_id);
  if (await loadCatalogPage(catalogPage.page + offset)) {
    const entries = uniqueStrategyEntries(catalogTraces());
    const target = offset > 0 ? entries[0] : entries.at(-1);
    if (target) selectTrace(target[0].trace_id);
  }
}
function showCatalog() {
  $("catalog-view").hidden = false;
  $("case-view").hidden = true;
  document.body.classList.add("catalog-mode");
  document.body.classList.remove("case-mode");
  drawTraceList();
  stats();
  writeSelectionToUrl();
}
function selectMessage(messageIndex, turnId) {
  const selected = state.rows.find((row) =>
    row.message_index === messageIndex &&
    (!turnId || turnKeySuffixOf(row.turn_id) === turnKeySuffixOf(turnId)),
  );

  selectSweepPoint(selected?.turn_id, messageIndex, 0);
}
async function prefetchRowPoints(row) {
  if (!row) return;
  // Fetch the context-bearing first point first; later requests then reuse the
  // row context and only retrieve their exact decoding evidence.
  await loadLazyPoint(row, 0);
  await Promise.all(row.sweep.map((_, position) => loadLazyPoint(row, position)));
}
function selectSweepPoint(turnId, messageIndex, position = 0) {
  state.messageIndex = messageIndex;
  state.turnId = turnId || null;
  const selectedTurn = state.rows.find((row) => row.turn_id === state.turnId);
  state.position = selectedTurn
    ? Math.max(0, Math.min(position, selectedTurn.sweep.length - 1))
    : 0;
  state.continuationBranch = defaultNaturalBranch();
  state.scoreTokenIndex = null;
  document.querySelectorAll("[data-message-index]").forEach((message) =>
    message.classList.toggle(
      "selected",
      Number(message.dataset.messageIndex) === messageIndex,
    ),
  );
  drawDetail();
  writeSelectionToUrl();
}
function clearInvisibleSelection() {
  const visible = visibleRows();
  if (!visible.some((r) => r.turn_id === state.turnId)) {
    state.turnId = null;
    state.messageIndex = null;
    state.position = 0;
    state.continuationBranch = defaultNaturalBranch();
    state.scoreTokenIndex = null;
  }
}
function populateCategories() {
  const select = $("category-filter"),
    current = state.category,
    categories = [...new Set(state.rows.map((r) => r.category))].sort();
  select.innerHTML =
    '<option value="all">All</option>' +
    categories
      .map((x) => `<option value="${esc(x)}">${esc(x)}</option>`)
      .join("");
  select.value = categories.includes(current) ? current : "all";
  state.category = select.value;
}
$("category-filter").onchange = (e) => {
  state.category = e.target.value;
  clearInvisibleSelection();
  drawMessages();
  drawDetail();
};
$("back-to-catalog").onclick = showCatalog;
$("prev-trace").onclick = () => selectNeighborTrace(-1);
$("next-trace").onclick = () => selectNeighborTrace(1);
function bindCatalogFilter(id, key) {
  $(id).onchange = (event) => {
    state[key] = event.target.value;
    drawTraceList();
  };
}
bindCatalogFilter("catalog-setting", "catalogSetting");
bindCatalogFilter("catalog-provenance", "catalogProvenance");
bindCatalogFilter("catalog-prompt", "catalogPrompt");
bindCatalogFilter("catalog-outcome", "catalogOutcome");
bindCatalogFilter("catalog-benchmark", "catalogBenchmark");
bindCatalogFilter("catalog-model", "catalogModel");
$("clear-catalog-filters").onclick = () => {
  state.catalogBenchmark = state.catalogModel = state.catalogSetting = state.catalogProvenance = state.catalogPrompt = state.catalogOutcome = "all";
  $("catalog-benchmark").value = $("catalog-model").value = $("catalog-setting").value = $("catalog-provenance").value = $("catalog-prompt").value = $("catalog-outcome").value = "all";
  drawTraceList();
};
$("catalog-prev-page").onclick = () => loadCatalogPage(catalogPage.page - 1);
$("catalog-next-page").onclick = () => loadCatalogPage(catalogPage.page + 1);
const benchmarkSelect = $("catalog-benchmark");
catalogPage.benchmarks
  .sort()
  .forEach((benchmark) => {
    const option = document.createElement("option");
    option.value = benchmark;
    option.textContent = benchmark;
    benchmarkSelect.appendChild(option);
  });
const modelSelect = $("catalog-model");
catalogPage.models
  .sort()
  .forEach((model) => {
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    modelSelect.appendChild(option);
  });
document.addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") setPosition(state.position - 1);
  if (e.key === "ArrowRight") setPosition(state.position + 1);
});
restoreSelectionFromUrl();

let polling = false;
async function refreshLive() {
  if (polling || document.hidden) return;
  polling = true;
  try {
    const response = await fetch("manifest.json", {cache: "no-store"});
    if (!response.ok) throw Error(`HTTP ${response.status}`);
    const latest = await response.json();
    Object.assign(manifest, latest);
    stats();
    const row = turn();
    if (!row) {
      const catalog = await fetch("catalog.json", {cache: "no-store"}).then(r => r.json());
      const counts = new Map(catalog.traces.map(r => [r.trace_id, r.decoded_position_count]));
      for (const trace of traces) trace.decoded_position_count = counts.get(trace.trace_id);
      for (const button of $("traces").querySelectorAll("[data-trace]")) {
        button.querySelector(".decoded-count").textContent = fmt(counts.get(button.dataset.trace));
      }
      return;
    }
    const url = new URL("curves", document.baseURI);
    url.search = new URLSearchParams({turn: row.turn_id, count: row.native_token_count});
    const next = await fetch(url, {cache: "no-store"}).then(r => r.json());
    if (turn() !== row) return;
    if (row.paired_count !== next.paired_count) {
      Object.assign(row, next);
      $("detail").querySelector(".risk-chart")?.closest(".card")?.remove();
      const map = $("detail").querySelector(".token-sequence-card");
      if (map) delete map.dataset.riskMap;
      syncPositionShell(row);
    }
    renderSelectedPosition(row);
  } catch (error) {
    $("stats").textContent = `Live update failed · ${error.message}`;
  } finally {
    polling = false;
  }
}
setInterval(refreshLive, 15000);
