function stats() {
  $("stats").textContent = `${fmt(manifest.trace_count)} collected traces · ${fmt(manifest.turn_count)} native decisions · GLM collection ongoing · refresh for new data`;
}

function drawMessages() {
  const trace = traceRecord();
  $("messages").innerHTML = `<div class="timeline-head"><div><span class="eyebrow">COMPLETE NATIVE TRAJECTORY</span><h2>${esc(trace.case_id)}</h2><div class="case-identity"><span>${esc(trace.benchmark)}</span><span>${esc(traceModel(trace))}</span><span>${esc(trace.collection_summary.status)}</span><span>Thinking: ${esc(trace.collection_summary.reasoning_effort)}</span></div></div></div>` + trace.messages.map((m, i) => {
    const row = state.rows.find(r => r.message_index === i);
    return `<article class="message ${esc(m.role)} inspectable ${state.messageIndex === i ? "selected" : ""}" data-message-index="${i}" tabindex="0" role="button"><div class="message-head"><span>#${i} · ${esc(m.role)}</span><span>${row ? `${fmt(row.native_token_count)} output tokens · ${esc(row.finish_reason)}` : ""}</span></div>${messagePayload(m, m.tool_calls || [])}</article>`;
  }).join("");
  document.querySelectorAll("[data-message-index]").forEach(node => {
    const select = () => selectMessage(Number(node.dataset.messageIndex));
    node.onclick = select;
    node.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(); } };
  });
  stats();
}

function drawDetail() {
  const message = traceRecord()?.messages?.[state.messageIndex];
  if (!message) {
    $("detail").innerHTML = '<div class="empty">Select a message to inspect native tokens and the original model request.</div>';
    return;
  }
  const row = state.rows.find(r => r.message_index === state.messageIndex);
  const summary = traceRecord().collection_summary;
  $("detail").innerHTML = `<div class="native-evidence"><div class="section-label">MESSAGE #${state.messageIndex} · ${esc(message.role)}</div>${summary.error ? `<details open><summary>Collection error / partial trajectory</summary><pre>${esc(summary.error)}</pre></details>` : ""}${row ? `<p>${fmt(row.prompt_token_count)} prompt tokens · ${fmt(row.native_token_count)} output tokens · finish: ${esc(row.finish_reason)}</p><div class="section-label">NATIVE OUTPUT TOKEN TEXT SEQUENCE</div><div class="token-sequence">${row.native_token_texts.map((text, i) => `<span class="native-token" title="Position ${i + 1} · ID ${row.native_token_ids[i]}">${esc(text)}</span>`).join("")}</div><details><summary>Exact output token IDs</summary><pre>${esc(JSON.stringify(row.native_token_ids))}</pre></details><details id="raw-native"><summary>Original request, response and exact prompt tokens</summary><pre>Loading on open…</pre></details>` : ""}<details><summary>Original message JSON</summary><pre>${esc(JSON.stringify(message, null, 2))}</pre></details></div>`;
  const raw = $("raw-native");
  if (raw) raw.addEventListener("toggle", async () => {
    if (!raw.open || raw.dataset.loaded) return;
    raw.dataset.loaded = "true";
    try {
      const response = await fetch(lazyApiUrl("__ftd/point", {turn: row.turn_id}));
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      raw.querySelector("pre").textContent = JSON.stringify(await response.json(), null, 2);
    } catch (e) { raw.querySelector("pre").textContent = e.message; }
  });
}
