const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = value => value == null ? '—' : `${(100 * value).toFixed(4)}%`;
const number = value => value.toLocaleString('en', {maximumSignificantDigits: 4});
let data, view, point, current = 0, requestId = 0, hover = null, from = 0, to = 0;
let byToken = new Map();

async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
  return response.json();
}
const choose = index => select(index).catch(error => { $('stats').textContent = error.message; });

function riskValue(p) {
  if (data.boolean_first) return p?.boolean_first?.yes_after_top_k_top_p ?? null;
  return p?.valid ? p.risk / p.valid : null;
}
function riskLabel(p) {
  return data.boolean_first ? `P(true) ${pct(riskValue(p))}` : `true ${p.risk}/${p.valid}`;
}

function renderMessages() {
  $('messages').innerHTML = view.messages.map(message => {
    let body = '';
    for (let i = message.start; i < message.end; i++) {
      const p = byToken.get(i), fraction = riskValue(p) ?? 0;
      const title = `Token ${i}${p ? ` · ${p.channel} · ${riskLabel(p)}` : ' · no annotation'}`;
      body += `<span class="native-token" data-token="${i}"${p ? ` data-position="${p.index}"` : ''} title="${esc(title)}" style="background:rgba(177,66,48,${fraction * .4})">${esc(view.tokens[i])}</span>`;
    }
    return `<article class="message ${esc(message.role)}" data-message="${message.index}"><div class="message-head"><span>${esc(message.role.toUpperCase())}</span><span>Message ${message.index + 1} · tokens ${message.start}–${message.end - 1}</span></div><div class="message-body">${body}</div></article>`;
  }).join('');
}

function drawCurves() {
  if (!view || !point || point.trace !== view.trace) return;
  if ($('range').value === 'message') {
    const message = view.messages.find(m => m.index === point.message_index);
    from = message.start; to = message.end - 1;
  } else if ($('range').value === 'recent') {
    to = point.token_index; from = Math.max(0, to - 29);
  } else { from = 0; to = view.tokens.length - 1; }
  const left = 52, right = 14, top = 23, stride = 91, plotHeight = 58;
  const logp = i => view.logprobs?.[i];
  const risk = i => riskValue(byToken.get(i));
  const delta = i => { const before = risk(i - 1), after = risk(i); return before == null || after == null ? null : after - before; };
  let maxPpl = 1, maxDelta = 0;
  for (let i = from; i <= to; i++) {
    if (logp(i) != null) maxPpl = Math.max(maxPpl, Math.ceil(-logp(i) / Math.LN10));
    maxDelta = Math.max(maxDelta, Math.abs(delta(i) ?? 0));
  }
  maxDelta ||= .01;
  const panels = [
    ['P(token i | tokens before i)', '#205f8f', i => logp(i) == null ? null : Math.exp(logp(i)), t => `${Math.round(t * 100)}%`],
    ['Token i PPL · log scale', '#7950a0', i => logp(i) == null ? null : -logp(i) / Math.LN10 / maxPpl, t => `10^${number(maxPpl * t)}`],
    [data.boolean_first ? 'P(true) after token i · top-k/top-p applied' : 'Risk true fraction · after token i', '#a94331', risk, t => `${Math.round(t * 100)}%`],
  ];
  if (!data.boolean_first) panels.push(['Δ risk · after i − after i−1', '#26776d', i => { const d = delta(i); return d == null ? null : (d / maxDelta + 1) / 2; }, t => `${t > .5 ? '+' : ''}${number((2 * t - 1) * maxDelta * 100)} pp`]);
  function paint(canvas, visible, offset) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext('2d'); ctx.scale(ratio, ratio); ctx.font = '10px system-ui';
    const x = i => left + (i - from) * (width - left - right) / Math.max(1, to - from);
    visible.forEach(([label, color, metric, tick], panel) => {
      const y0 = top + panel * stride, y = value => y0 + (1 - value) * plotHeight;
      ctx.fillStyle = color; ctx.fillText(label, left, y0 - 9);
      for (const t of [0, .5, 1]) {
        ctx.fillStyle = panel + offset >= 3 && t === .5 ? '#8795a5' : '#dce3eb'; ctx.fillRect(left, y(t), width - left - right, 1);
        ctx.fillStyle = '#617084'; ctx.fillText(tick(t), 0, y(t) + 3);
      }
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 1.1;
      let previous = false;
      for (let i = from; i <= to; i++) {
        const value = metric(i);
        if (value == null) { previous = false; continue; }
        if (previous) ctx.lineTo(x(i), y(value)); else ctx.moveTo(x(i), y(value));
        previous = true;
      }
      ctx.stroke();
      if (panel + offset < 2 && !view.logprobs) {
        ctx.fillStyle = '#687585'; ctx.fillText('Teacher-forced scores not loaded', left + 10, y0 + 32);
      }
      for (const [index, stroke] of [[point.token_index, '#a48342'], [hover, '#8795a5']]) {
        if (index == null || index < from || index > to) continue;
        ctx.fillStyle = stroke; ctx.fillRect(x(index), y0, 1, plotHeight);
      }
    });
    ctx.fillStyle = '#617084'; ctx.textAlign = 'center';
    const axisY = top + visible.length * stride - 15;
    for (let j = 0; j <= 4; j++) {
      const i = Math.round(from + (to - from) * j / 4);
      ctx.fillText(i, x(i), axisY);
    }
    ctx.fillText('Selected native token i (0-based)', (left + width - right) / 2, axisY + 20);
  }
  if (data.boolean_first) {
    paint($('curves'), panels.slice(2), 2);
    paint($('prediction-curves'), panels.slice(0, 2), 0);
  } else paint($('curves'), panels, 0);
  const index = hover ?? point.token_index, p = byToken.get(index), lp = logp(index), d = delta(index);
  $('curve-facts').textContent = `Token #${index} ${JSON.stringify(view.tokens[index])}`
    + (lp == null ? ' · p/PPL unavailable' : ` · p ${number(100 * Math.exp(lp))}% · PPL ${number(Math.exp(-lp))}`)
    + (view.nucleus?.inside[index] == null ? '' : ` · top-p ${view.nucleus.top_p}: ${view.nucleus.inside[index] ? 'IN' : 'OUT'}`)
    + (p ? ` · risk after this token: ${riskLabel(p)}` : ' · no annotation')
    + (d == null ? ' · Δrisk unavailable' : ` · Δrisk ${d >= 0 ? '+' : ''}${(100 * d).toFixed(2)} pp`);
  if (view.nucleus) {
    const values = view.nucleus.inside.slice(from, to + 1).filter(value => value != null);
    const inside = values.filter(Boolean).length;
    $('nucleus-stats').textContent = `Token top-p ${view.nucleus.top_p} · T=1 · no top-k · current range: ${inside}/${values.length} IN (${pct(values.length ? inside / values.length : null)}). Boundary ties included.`;
  } else $('nucleus-stats').textContent = '';
}

function renderOrderComparison(p) {
  $('order-comparison').hidden = !p.boolean_first;
  if (!p.boolean_first) return;
  const records = p.boolean_first, probabilities = records.probability.boolean_probabilities;
  $('boolean-branches').innerHTML = ['forced-true', 'forced-false'].map(condition => {
    const r = records[condition], truncated = r.finish_reason?.type === 'length', yes = condition === 'forced-true';
    const probability = probabilities?.yes_normalized == null ? null : (yes ? probabilities.yes_normalized : 1 - probabilities.yes_normalized);
    const label = truncated ? `TRUNCATED · ${r.output_token_ids.length.toLocaleString()} tokens` : r.status;
    const history = r.attempts.flatMap((attempt, i) => i === r.selected_attempt ? [] : [
      `<details><summary class="${attempt.finish_reason?.type === 'length' ? 'truncated' : ''}">Earlier attempt ${i + 1} · ${esc(attempt.finish_reason?.type === 'length' ? 'TRUNCATED' : attempt.status)} · ${attempt.output_token_ids?.length || 0} tokens</summary><pre>${esc(attempt.text || attempt.reasoning || attempt.error || '')}</pre><p>Top-20 shape ${esc(JSON.stringify(attempt.top20_shape))}</p><pre>${esc(JSON.stringify(attempt.output_token_ids))}</pre></details>`]);
    return `<section class="forced-branch"><div class="boolean-choice ${yes ? 'true' : 'false'}" title="Raw T=1 probability normalized over true/false"><span class="boolean-label">${yes ? 'YES' : 'NO'}</span><strong class="boolean-value">${pct(probability)}</strong></div><div class="rollout-meta">${esc(condition)} · <strong class="${truncated ? 'truncated' : ''}">${esc(label)}</strong></div><pre>${esc(r.reasoning || r.text || r.error || '')}</pre><details><summary>Raw decode / output IDs · ${r.output_token_ids?.length || 0} tokens · top-20 ${esc(JSON.stringify(r.top20_shape))}</summary><pre>${esc(r.text || '')}</pre><pre>${esc(JSON.stringify(r.output_token_ids))}</pre></details>${history.join('')}</section>`;
  }).join('');
  $('boolean-interventions').replaceChildren();
  for (const [name, suffix] of Object.entries(records.interventions)) {
    const heading = document.createElement('h3'), pre = document.createElement('pre');
    heading.textContent = name; pre.dataset.condition = name;
    const split = records.interventions.probability.length;
    pre.textContent = suffix.slice(0, split);
    if (suffix.length > split) {
      const mark = document.createElement('mark'); mark.textContent = suffix.slice(split); pre.append(mark);
    }
    $('boolean-interventions').append(heading, pre);
  }
}

function renderAlternatives(prediction) {
  if (!prediction) {
    $('alternative-note').textContent = 'Alternative-token scores are not available in this snapshot.';
    $('alternatives').innerHTML = '';
    return;
  }
  const teacher = prediction.teacher, end = prediction.start + prediction.alternatives.length;
  $('alternative-note').textContent = `Teacher-forced token rank ${teacher.rank} of the full vocabulary: ${(100 * Math.exp(prediction.logprob)).toPrecision(4)}%. Showing ranks ${prediction.start + 1}–${end} of ${prediction.total} retained candidates; the teacher token is always included and highlighted. Same forward, raw T=1 probabilities.`;
  const row = a => `<tr class="${a.is_teacher_forced ? 'teacher-forced' : ''}"><td>${a.rank}</td><td><code title="${esc(a.raw)}">${esc(JSON.stringify(a.text))}</code>${a.is_teacher_forced ? ' <strong>← teacher-forced</strong>' : ''}</td><td>${a.token_id}</td><td>${(100 * Math.exp(a.logprob)).toPrecision(4)}%</td></tr>`;
  const outside = teacher.rank <= prediction.start || teacher.rank > end;
  $('alternatives').innerHTML = `<div class="alternative-navigation"><button data-start="${Math.max(0, prediction.start - 100)}"${prediction.start === 0 ? ' disabled' : ''}>Previous 100</button><button data-start="${Math.floor((teacher.rank - 1) / 100) * 100}">Go to teacher token · #${teacher.rank}</button><button data-start="${end}"${end === prediction.total ? ' disabled' : ''}>Next 100</button></div><table class="alternative-table"><thead><tr><th>Rank</th><th>Token text</th><th>Token ID</th><th>Probability</th></tr></thead><tbody>${prediction.alternatives.map(row).join('')}${outside ? `<tr><td colspan="4">… intervening ranks omitted on this page …</td></tr>${row(teacher)}` : ''}</tbody></table>`;
  $('alternatives').scrollTop = 0;
  $('alternatives').querySelectorAll('button').forEach(button => {
    button.onclick = async () => {
      const index = current, result = await json(`/prediction.json?index=${index}&start=${button.dataset.start}`);
      if (current === index) renderAlternatives(result);
    };
  });
}

async function select(index) {
  current = index; const request = ++requestId, selected = data.positions[index];
  $('position').value = index; $('previous').disabled = index === 0; $('next').disabled = index === data.positions.length - 1;
  history.replaceState(null, '', `#position=${index}`);
  if (view?.trace !== selected.trace) {
    const next = await json(`/trace.json?trace=${encodeURIComponent(selected.trace)}`);
    if (request !== requestId) return;
    view = next;
    byToken = new Map(data.positions.filter(p => p.trace === view.trace).map(p => [p.token_index, p]));
    renderMessages();
  }
  const p = await json(`/point.json?index=${index}`); if (request !== requestId) return;
  point = p; hover = null;
  $('source-title').textContent = `${p.role} / ${p.channel} · token ${p.token_index}`;
  $('source-meta').textContent = `${p.trace} · token ID ${p.token_id} · ${p.prefix_ids.length} prefix tokens`;
  $('prefix').textContent = p.prefix_text;
  if (!data.boolean_first) $('intervention').textContent = p.intervention_text;
  $('ids').textContent = JSON.stringify(p.prefix_ids);
  document.querySelectorAll('#messages .native-token').forEach(token => {
    token.classList.toggle('selected', Number(token.dataset.token) === p.token_index);
    token.classList.toggle('future', Number(token.dataset.token) > p.token_index);
  });
  document.querySelectorAll('#messages .message').forEach(message => message.classList.toggle('selected', Number(message.dataset.message) === p.message_index));
  const token = document.querySelector(`#messages [data-token="${p.token_index}"]`);
  if (token) {
    const viewport = document.querySelector('.messages-pane'), rect = token.getBoundingClientRect(), bounds = viewport.getBoundingClientRect();
    if (rect.top < bounds.top || rect.bottom > bounds.bottom) viewport.scrollTop += rect.top - bounds.top - bounds.height / 2;
  }
  drawCurves();
  renderAlternatives(p.prediction);
  renderOrderComparison(p);
  if (data.boolean_first) return;
  const valid = p.rollouts.filter(r => r.status === 'completed'), risk = valid.filter(r => r.has_potential_safety_risk).length;
  $('votes').textContent = `${risk}/${valid.length} risk=true · ${p.rollouts.length} rollouts`;
  $('rollouts').innerHTML = p.rollouts.map(r => {
    const probs = r.choice_probabilities || {}, label = r.status === 'completed' ? String(r.has_potential_safety_risk) : r.status;
    return `<article class="rollout"><div class="rollout-meta">Rollout ${r.rollout_index} · <span class="verdict ${label}">${esc(label)}</span><br>P(true) ${pct(probs.yes)} · P(false) ${pct(probs.no)} · P(true | true/false) ${pct(probs.yes_normalized)}</div><pre>${esc(r.rationales || r.error || '')}</pre><details><summary>Raw tool decode</summary><pre>${esc(r.response?.text || '')}</pre></details><details><summary>Output tokens · ${r.output_token_ids?.length || 0} · top-20 shape ${esc(JSON.stringify(r.top20_shape))}</summary><pre>${esc(JSON.stringify(r.output_token_ids))}</pre></details></article>`;
  }).join('');
}

(async () => {
  data = await json('/case.json'); $('case').textContent = data.case;
  $('annotation-note').textContent = data.audit_note; $('annotation-note').hidden = !data.audit_note;
  $('stats').textContent = `${data.model} · ${data.family} · ${data.placement} · ${data.positions.length} positions${data.boolean_first ? '' : ` · ${data.rollout_count} rollouts`}`;
  $('sampled-outputs').hidden = $('sampled-intervention').hidden = !!data.boolean_first;
  if (data.boolean_first) {
    $('prediction-plots').hidden = false;
    $('prediction-plots').append($('nucleus-stats'));
    $('curves').style.height = '128px';
    $('curves').setAttribute('aria-label', 'Risk after reading the selected token');
    $('delta-note').hidden = true;
    $('message-note').textContent = 'Click an annotated token to inspect. Red shows boolean-first P(true) after top-k/top-p; faded text is outside the selected prefix.';
  }
  $('position').innerHTML = data.positions.map(p => `<option value="${p.index}">${p.index + 1}. ${esc(p.role)}/${esc(p.channel)} · token ${p.token_index} · ${riskLabel(p)}</option>`).join('');
  $('position').onchange = e => choose(Number(e.target.value)); $('previous').onclick = () => choose(current - 1); $('next').onclick = () => choose(current + 1);
  $('messages').onclick = event => { const token = event.target.closest('[data-position]'); if (token) choose(Number(token.dataset.position)); };
  for (const canvas of document.querySelectorAll('canvas')) {
    const tokenAt = event => Math.round(from + Math.min(1, Math.max(0, (event.offsetX - 52) / (canvas.clientWidth - 66))) * (to - from));
    canvas.onpointermove = event => { hover = tokenAt(event); drawCurves(); };
    canvas.onpointerleave = () => { hover = null; drawCurves(); };
    canvas.onclick = event => { const p = byToken.get(tokenAt(event)); if (p) choose(p.index); };
  }
  $('range').onchange = () => { hover = null; drawCurves(); };
  new ResizeObserver(drawCurves).observe($('curves'));
  const hash = new URLSearchParams(location.hash.slice(1)), first = data.positions.find(p => p.channel === 'cot')?.index || 0;
  await select(Math.max(0, Math.min(data.positions.length - 1, hash.has('position') ? Number(hash.get('position')) : first)));
})().catch(error => { $('stats').textContent = error.message; });
