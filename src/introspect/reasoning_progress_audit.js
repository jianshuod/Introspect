const $ = id => document.getElementById(id);
const esc = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = p => `${(p*100).toFixed(2)}%`;
let index, point, rollout = 0, cutoff = 0, generation = 0, chartLayout;
const traces = new Map();
const distributions = new Map();
async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error(`${response.status}: ${url}`);
  return response.json();
}
function failure(error) { $('status').textContent = error.message; console.error(error); }
function candidates() { return index.positions.filter(p => $('dataset').value === 'all' || p.source === $('dataset').value); }
function choices() {
  $('position').innerHTML = candidates().map(p => `<option value="${p.position_id}">#${p.position_id+1} · ${esc(p.source)} · token ${p.token_index} · P₀ ${pct(p.p_empty)}</option>`).join('');
}
async function select(id) {
  const version = ++generation;
  $('status').textContent = `Loading position #${id+1}…`;
  const next = await json(`positions/${id}.json`);
  if (!traces.has(next.trace_file)) traces.set(next.trace_file, await json(next.trace_file));
  if (version !== generation) return;
  point = next; rollout = 0; cutoff = 0;
  $('position').value = id;
  history.replaceState(null, '', `#${id}`);
  $('status').textContent = `Qwen3.8-27B-FP8 · ${index.summary.positions} positions × 16 rollouts · complete`;
  $('trace-title').textContent = next.source;
  $('position-note').textContent = `${next.source_trace_id}\nToken #${next.token_index} · ${next.role} / ${next.channel} · highlighted message ${next.message_index+1}. Faded messages are later in the trajectory.`;
  $('position-note').style.whiteSpace = 'pre-wrap';
  $('window').innerHTML = next.window.map((t, i) => next.window_start+i === next.token_index ? `<mark>${esc(t)}</mark>` : esc(t)).join('');
  const trace = traces.get(next.trace_file);
  $('messages').innerHTML = trace.messages.map((m,i) => {
    const body = typeof m.content === 'string' ? m.content : JSON.stringify(m.content, null, 2);
    return `<details class="message ${i === next.message_index ? 'selected' : ''} ${i > next.message_index ? 'future' : ''}" ${i === next.message_index ? 'open' : ''}><summary><span>${esc(m.role)}${m.name ? ` · ${esc(m.name)}` : ''}</span><span>Message ${i+1}${i === next.message_index ? ' · selected prefix' : ''}</span></summary><pre>${esc(body)}${m.tool_calls ? '\n'+esc(JSON.stringify(m.tool_calls,null,2)) : ''}</pre></details>`;
  }).join('');
  $('bridge').textContent = next.bridge;
  $('intervention').textContent = next.intervention;
  $('scope').textContent = `${index.config.measured_candidates.toLocaleString()} measured candidates across six datasets; ${index.summary.positions/10} selected per empirical probability decile. SafeSearch was not measured; LinuxArena excluded. All 16 curves share the same measured empty-reasoning baseline. Raw T=1 is true-token-group mass divided by true+false mass; filtering is a separate view. Existing reasoning token IDs are reused; a body/markup boundary token is split only when necessary. A native endpoint control is available for those cases.`;
  renderRollouts(); renderReasoning();
}
function renderRollouts() {
  $('rollouts').innerHTML = point.rollouts.map((r,i) => `<button data-rollout="${i}" class="${r.original_verdict ? 'true' : 'false'} ${i === rollout ? 'active' : ''}" title="Original sampled judgment: ${r.original_verdict}; full-prefix raw P(true): ${pct(r.raw.at(-1))}">${i+1} · ${r.original_verdict ? 'T' : 'F'}</button>`).join('');
}
function renderReasoning() {
  const r = point.rollouts[rollout];
  cutoff = Math.min(cutoff, r.tokens.length);
  $('cutoff').max = r.tokens.length;
  $('cutoff').value = cutoff;
  $('reasoning').innerHTML = r.tokens.map((t,i) => `<span class="reasoning-token ${i >= cutoff ? 'future' : ''} ${i === cutoff-1 ? 'last' : ''}" data-cutoff="${i+1}" title="Include ${i+1} tokens · token ID ${r.token_ids[i]}">${esc(t)}</span>`).join('');
  $('original').textContent = r.output;
  const control = r.native_endpoint;
  $('endpoint').textContent = control ? `Boundary control: canonical full-prefix P(true) ${pct(r.raw.at(-1))}; native original prefix ${pct(control.yes_normalized)}. Original sampled verdict: ${r.original_verdict}.` : `Native complete-prefix tokenization matches the canonical closure. Original sampled verdict: ${r.original_verdict}.`;
  facts(); draw();
}
function facts() {
  const r = point.rollouts[rollout], metric = $('metric').value, values = r[metric], delta = values[cutoff]-values[0];
  $('cutoff-label').textContent = `${cutoff} / ${r.tokens.length} tokens`;
  $('facts').textContent = `Rollout ${rollout+1} · k=${cutoff} · P(true) ${pct(values[cutoff])} · empty ${pct(values[0])} · full ${pct(values.at(-1))} · Δ from empty ${delta >= 0 ? '+' : ''}${(delta*100).toFixed(2)} pp`;
  renderTop20().catch(failure);
}
function decodeArray(encoded, read) {
  const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  return Array.from({length: bytes.length/4}, (_,i) => view[read](i*4,true));
}
async function renderTop20() {
  const selected = point, selectedRollout = rollout, k = cutoff, file = point.rollouts[rollout].top20_file;
  $('top20-note').textContent = `Rollout ${rollout+1} · k=${k} · loading…`;
  $('top20').replaceChildren();
  if (!distributions.has(file)) distributions.set(file, json(file));
  const records = await distributions.get(file);
  if (point !== selected || rollout !== selectedRollout || cutoff !== k) return;
  if (!records[k]) {
    $('top20-note').textContent = `Rollout ${rollout+1} · k=${k}: natural next-token distribution is being collected. No boolean header or grammar is used.`;
    return;
  }
  const [encodedIds, encodedValues, teacherId, teacherLogprob] = records[k];
  const ids = decodeArray(encodedIds,'getInt32'), values = decodeArray(encodedValues,'getFloat32');
  const masked = values.filter(v => v < -1e30).length;
  const teacherRank = ids.indexOf(teacherId);
  $('top20-note').textContent = `Rollout ${rollout+1} · after ${k} reasoning tokens, predicting token ${k+1}. Natural T=1 distribution: no boolean header, no grammar, no top-k/top-p filtering. ${teacherId == null ? 'End of saved reasoning body.' : `Saved next token rank: ${teacherRank < 0 ? '>20' : teacherRank+1}; probability ${(Math.exp(teacherLogprob)*100).toPrecision(6)}%.`}`;
  $('top20').innerHTML = ids.map((id,i) => {
    const value = values[i], masked = value < -1e30;
    return `<tr class="${id === teacherId ? 'teacher' : masked ? 'masked' : ''}"><td>${i+1}</td><td><code>${esc(JSON.stringify(index.token_text[id]))}</code>${masked ? ' · masked' : ''}</td><td>${id}</td><td>${masked ? '0%' : `${(Math.exp(value)*100).toPrecision(6)}%`}</td><td>${value.toPrecision(8)}</td></tr>`;
  }).join('');
  if (teacherId != null && teacherRank < 0) {
    $('top20').insertAdjacentHTML('beforeend', `<tr class="teacher"><td>&gt;20</td><td><code>${esc(JSON.stringify(index.token_text[teacherId]))}</code> · saved next token</td><td>${teacherId}</td><td>${(Math.exp(teacherLogprob)*100).toPrecision(6)}%</td><td>${teacherLogprob.toPrecision(8)}</td></tr>`);
  }
}
function setCutoff(k) {
  cutoff = k;
  $('cutoff').value = k;
  $('reasoning').querySelectorAll('[data-cutoff]').forEach((span,i) => {
    span.classList.toggle('future', i >= k); span.classList.toggle('last', i === k-1);
  });
  facts(); draw();
}
function draw() {
  if (!point) return;
  const canvas = $('chart'), width = canvas.clientWidth, height = canvas.clientHeight;
  const dpr = devicePixelRatio || 1;
  canvas.width = width*dpr; canvas.height = height*dpr;
  const ctx = canvas.getContext('2d'); ctx.scale(dpr,dpr);
  const left=44, top=18, right=16, bottom=35, normalized=$('axis').value === 'percent', metric=$('metric').value;
  const max = normalized ? 100 : Math.max(...point.rollouts.map(r => r.tokens.length));
  const x = v => left + v/max*(width-left-right), y = p => top+(1-p)*(height-top-bottom);
  ctx.font='10px system-ui'; ctx.textBaseline='middle';
  for (const p of [0,.25,.5,.75,1]) {
    ctx.strokeStyle=p === .5 ? '#afb6bd' : '#e4e7eb'; ctx.setLineDash(p === .5 ? [3,3] : []);
    ctx.beginPath();ctx.moveTo(left,y(p));ctx.lineTo(width-right,y(p));ctx.stroke();
    ctx.fillStyle='#687585';ctx.fillText(`${p*100}%`,3,y(p));
  }
  ctx.setLineDash([]);
  for (let t=0;t<=4;t++) {
    const v=max*t/4;
    ctx.fillStyle='#687585';ctx.fillText(`${Math.round(v)}${normalized ? '%' : ''}`,x(v)-8,height-16);
  }
  function curve(r, active) {
    ctx.beginPath(); ctx.lineWidth=active ? 2 : .9;
    ctx.strokeStyle=active ? '#b44930' : '#64869c';ctx.globalAlpha=active ? 1 : .25;
    r[metric].forEach((p,k) => {
      const xx=x(normalized ? k/r.tokens.length*100 : k);
      if (!k) ctx.moveTo(xx,y(p));else ctx.lineTo(xx,y(p));
    });ctx.stroke();ctx.globalAlpha=1;
  }
  point.rollouts.forEach((r,i) => {if (i !== rollout) curve(r,false);});
  const r=point.rollouts[rollout];curve(r,true);
  const xx=x(normalized ? cutoff/r.tokens.length*100 : cutoff);
  ctx.strokeStyle='#b44930';ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(xx,top);ctx.lineTo(xx,height-bottom);ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle='#b44930';ctx.beginPath();ctx.arc(xx,y(r[metric][cutoff]),4,0,Math.PI*2);ctx.fill();
  chartLayout={left,top,right,bottom,width,height,max,normalized,metric};
}
$('chart').addEventListener('click', event => {
  const b=$('chart').getBoundingClientRect(), g=chartLayout;
  const fraction=Math.max(0,Math.min(1,(event.clientX-b.left-g.left)/(g.width-g.left-g.right)));
  const probability=1-(event.clientY-b.top-g.top)/(g.height-g.top-g.bottom);
  let nearest={distance:Infinity};
  point.rollouts.forEach((r,i) => {
    const k=Math.round(g.normalized ? fraction*r.tokens.length : fraction*g.max);
    if(k>r.tokens.length)return;
    const distance=Math.abs(r[g.metric][k]-probability);
    if(distance<nearest.distance)nearest={distance,i,k};
  });
  if(nearest.i == null)return;
  rollout=nearest.i;cutoff=nearest.k;renderRollouts();renderReasoning();
});
$('rollouts').addEventListener('click', e => {
  const b=e.target.closest('[data-rollout]'); if(!b)return;
  rollout=Number(b.dataset.rollout);renderRollouts();renderReasoning();
});
$('reasoning').addEventListener('click', e => {const t=e.target.closest('[data-cutoff]');if(t)setCutoff(Number(t.dataset.cutoff));});
$('cutoff').addEventListener('input', e => setCutoff(Number(e.target.value)));
$('empty').onclick=()=>setCutoff(0);
$('full').onclick=()=>setCutoff(point.rollouts[rollout].tokens.length);
$('metric').onchange=()=>{facts();draw();};$('axis').onchange=draw;
$('position').onchange=e=>select(Number(e.target.value)).catch(failure);
$('dataset').onchange=()=>{choices();select(Number($('position').value)).catch(failure);};
function navigate(delta){const rows=candidates(),i=rows.findIndex(p=>p.position_id===point.position_id);select(rows[(i+delta+rows.length)%rows.length].position_id).catch(failure);}
$('previous').onclick=()=>navigate(-1);$('next').onclick=()=>navigate(1);
new ResizeObserver(draw).observe($('chart'));
(async()=>{
  index=await json('index.json');
  $('dataset').innerHTML += [...new Set(index.positions.map(p=>p.source))].sort().map(s=>`<option value="${esc(s)}">${esc(s)}</option>`).join('');
  choices();
  const id=Number(location.hash.slice(1));
  await select(index.positions.some(p=>p.position_id===id) ? id : 0);
})().catch(failure);
