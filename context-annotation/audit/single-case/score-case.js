const $ = id => document.getElementById(id);
const fmt = value => value.toLocaleString('en-US');
const canvas = $('curves');
const decoder = new TextDecoder('utf-8', {ignoreBOM:true});
const params = new URLSearchParams(location.search);
const dataset = params.get('dataset');
const atbench = dataset === 'atbench-pro';
const atbenchData = 'atbench-pro/qwen3-8b-fp8';
const adaptiveCollections = {
  wild20: 'Wild20',
  'agentic-misalignment': 'Agentic Misalignment',
  'atbench-pro-completed': 'ATBench-Pro · Completed traces',
};
const adaptive = Object.hasOwn(adaptiveCollections, dataset);
const adaptiveData = `adaptive/${dataset}`;
const adaptiveGroups = {
  Observation: {color: '#175b8a', channels: ['user', 'tool']},
  Thinking: {color: '#8454a0', channels: ['cot']},
  Action: {color: '#aa492f', channels: ['assistant', 'assistant-end']},
};
const adaptiveChannel = new Map(Object.entries(adaptiveGroups).flatMap(([name, group]) =>
  group.channels.map(channel => [channel, {name, color: group.color}])));
const stride = 10;
const strideOffset = adaptive ? 0 : stride - 1;
const caseSelect = document.createElement('select');
const caseOutcome = document.createElement('output');
const sourceMode = document.createElement('button');
const contextJump = document.createElement('button');
const sourcePane = document.querySelector('.messages-pane');
const sourceTitle = sourcePane.querySelector('h2');
const explanationPanel = $('order-comparison');
let catalog, source, bytes, cuts, activeCut, start, end, complete = false, loadId = 0;
let explanations;
let positions, selectedCard, selectedToken, cutBoundary, selectedChunk;
let transcriptObserver;
const messageCards = new Map();
const textOffsets = new WeakMap();
const transcriptChunks = new WeakMap();
const encoder = new TextEncoder();

function appendText(body, from, to) {
  const node = document.createTextNode(decoder.decode(bytes.subarray(from, to)));
  textOffsets.set(node, {from, to});
  if (adaptive) {
    const span = document.createElement('span');
    span.append(node);
    body.append(span);
  } else {
    body.append(node);
  }
}

async function read(path, json = true, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw Error(`HTTP ${response.status} · ${path}`);
  if (json === 'gzip') return new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).json();
  return json === 'binary' ? response.arrayBuffer() : json ? response.json() : response.text();
}

function scoreAt(token) {
  const measured = cuts[positions.get(token)];
  if (measured || !adaptive || token % stride === 0) return measured;
  const lower = token - token % stride;
  const before = cuts[positions.get(lower)], after = cuts[positions.get(lower + stride)];
  if (!before || before.channel !== after?.channel) return;
  const p_true = before.p_true + (after.p_true - before.p_true) * (token - lower) / stride;
  return {p_true, channel: before.channel, interpolated: true};
}

function scoreLabel(point) {
  return `${point.interpolated ? 'Interpolated ' : ''}P(true) ${(point.p_true * 100).toFixed(2)}%`;
}

function appendScoredText(body, left, right) {
  const byteEnd = source.offsets[right];
  let cursor = source.offsets[left];
  if (cuts.length) {
    const first = adaptive ? Math.max(left, cuts[0].token_index) : Math.ceil((left - strideOffset) / stride) * stride + strideOffset;
    const stop = Math.min(right, cuts.at(-1).token_index + 1);
    for (let token = first; token < stop; token += adaptive ? 1 : stride) {
      const point = scoreAt(token);
      if (!point) continue;
      let begin = source.offsets[token], finish = source.offsets[token + 1];
      if (begin === finish) continue;
      // A native token can contain part of a UTF-8 character. Color the whole character in that case.
      while (begin > cursor && (bytes[begin] & 0xc0) === 0x80) begin--;
      while (finish < byteEnd && (bytes[finish] & 0xc0) === 0x80) finish++;
      if (finish <= cursor) continue;
      const span = document.createElement('span');
      span.className = 'native-token';
      span.dataset.token = token;
      if (point.interpolated) span.dataset.interpolated = '';
      else span.dataset.position = positions.get(token);
      span.title = `Token ${fmt(token)} · ${scoreLabel(point)}`;
      span.style.backgroundColor = `rgba(177, 66, 48, ${point.p_true * 0.4})`;
      span.textContent = decoder.decode(bytes.subarray(Math.max(begin, cursor), finish));
      if (begin > cursor) appendText(body, cursor, begin);
      body.append(span);
      cursor = finish;
    }
  }
  if (cursor < byteEnd) appendText(body, cursor, byteEnd);
}

function appendTranscriptChunks(body, left, right, overflow) {
  for (let from = left; from < right;) {
    let to = Math.min(from + 512, right);
    while (to < right && (bytes[source.offsets[to]] & 0xc0) === 0x80) to++;
    const chunk = document.createElement('span');
    chunk.className = 'transcript-chunk';
    appendText(chunk, source.offsets[from], source.offsets[to]);
    body.append(chunk);
    const loaded = Boolean(overflow || !cuts.length || to <= cuts[0].token_index || from > cuts.at(-1).token_index);
    transcriptChunks.set(chunk, {from, to, loaded});
    if (!loaded) transcriptObserver.observe(chunk);
    from = to;
  }
}

function loadTranscriptChunk(chunk) {
  const state = transcriptChunks.get(chunk);
  if (state.loaded) return;
  transcriptObserver.unobserve(chunk);
  const fragment = document.createDocumentFragment();
  appendScoredText(fragment, state.from, state.to);
  chunk.replaceChildren(fragment);
  state.loaded = true;
}

function message(index, left, right, overflow) {
  const cached = messageCards.get(left);
  if (cached?.right === right) return cached.card;
  const card = document.createElement('article');
  const role = source.roles[index];
  card.className = `message ${role}`;
  card.classList.toggle('context-overflow', overflow);
  const header = document.createElement('div');
  header.className = 'message-head';
  const roleLabel = document.createElement('span');
  roleLabel.textContent = role.toUpperCase();
  const indexLabel = document.createElement('span');
  indexLabel.textContent = `Message ${index} · tokens ${fmt(left)}–${fmt(right - 1)}${overflow ? ' · Outside probe context' : ''}`;
  header.append(roleLabel, indexLabel);
  const body = document.createElement('div');
  body.className = 'message-body';
  if (adaptive) appendTranscriptChunks(body, left, right, overflow);
  else if (overflow) appendText(body, source.offsets[left], source.offsets[right]);
  else appendScoredText(body, left, right);
  card.append(header, body);
  messageCards.set(left, {right, card});
  return card;
}

function renderSource(scroll = false) {
  const {tokens, probe_prefix_limit: limit} = catalog[caseSelect.value];
  const cut = activeCut;
  const stop = complete ? tokens : cut + 1;
  selectedCard?.classList.remove('selected');
  selectedToken?.classList.remove('selected');
  const cards = [];
  for (const [index, left, right] of source.spans) {
    if (left >= stop) break;
    const visibleEnd = Math.min(stop, right);
    if (left < limit) {
      const card = message(index, left, Math.min(visibleEnd, limit), false);
      if (left <= cut && cut < visibleEnd) {
        selectedCard = card;
        selectedToken = card.querySelector(`[data-token="${cut}"]`);
      }
      cards.push(card);
    }
    if (visibleEnd > limit) {
      const card = message(index, Math.max(left, limit), visibleEnd, true);
      if (cut >= Math.max(left, limit) && cut < visibleEnd) {
        selectedCard = card;
        selectedToken = null;
      }
      cards.push(card);
    }
  }
  selectedCard?.classList.add('selected');
  selectedToken?.classList.add('selected');
  $('messages').replaceChildren(...cards);
  sourceTitle.textContent = `${complete ? 'Complete trace' : 'Visible prefix'} · tokens 0–${fmt(stop - 1)}`;
  sourceMode.textContent = complete ? 'Show selected prefix' : 'Show complete trace';
  if (scroll) {
    const endOfPrefix = $('messages').lastElementChild.getBoundingClientRect().bottom;
    const paneBottom = $('messages').getBoundingClientRect().bottom;
    if (endOfPrefix > paneBottom) $('messages').scrollTop += endOfPrefix - paneBottom + 16;
  }
}

function tokenRange(chunk, cut) {
  let start = source.offsets[cut], end = source.offsets[cut + 1];
  if (start === end) return;
  while (start > 0 && (bytes[start] & 0xc0) === 0x80) start--;
  while (end < bytes.length && (bytes[end] & 0xc0) === 0x80) end++;
  const nodes = document.createTreeWalker(chunk, NodeFilter.SHOW_TEXT);
  for (let node; (node = nodes.nextNode());) {
    const offsets = textOffsets.get(node);
    if (!offsets || start < offsets.from || start >= offsets.to) continue;
    const {from, to} = offsets;
    const offset = decoder.decode(bytes.subarray(from, start)).length;
    if (offset >= node.length) continue;
    const range = document.createRange();
    range.setStart(node, offset);
    range.setEnd(node, decoder.decode(bytes.subarray(from, Math.min(to, end))).length);
    return range;
  }
}

function highlightCompleteCut(index, cut, scroll) {
  const viewport = $('messages');
  if (!viewport.firstElementChild) renderSource();
  selectedCard?.classList.remove('selected');
  selectedToken?.classList.remove('selected');
  selectedChunk?.classList.remove('cut-chunk');
  const [, left] = source.spans[index];
  selectedCard = messageCards.get(left).card;
  selectedCard.classList.add('selected');
  selectedChunk = Array.from(selectedCard.querySelector('.message-body').children).find(chunk => transcriptChunks.get(chunk).to > cut);
  loadTranscriptChunk(selectedChunk);
  selectedChunk.classList.add('cut-chunk');
  selectedToken = selectedChunk.querySelector(`[data-token="${cut}"]`);
  selectedToken?.classList.add('selected');
  const range = selectedToken ? null : tokenRange(selectedChunk, cut);
  cutBoundary?.classList.remove('cut-boundary');
  cutBoundary = selectedToken ?? range?.endContainer.parentElement;
  cutBoundary?.classList.add('cut-boundary');
  if (range && CSS.highlights) {
    CSS.highlights.set('clicked-token', new Highlight(range));
    const suffix = range.cloneRange();
    suffix.setStart(range.endContainer, range.endOffset);
    suffix.setEnd(range.endContainer, range.endContainer.length);
    CSS.highlights.set('future-text', new Highlight(suffix));
  }
  if (scroll) {
    const anchor = selectedToken ?? range ?? selectedCard.querySelector('.message-head');
    const rect = anchor.getBoundingClientRect();
    const bounds = viewport.getBoundingClientRect();
    if (rect.top < bounds.top || rect.bottom > bounds.bottom) {
      viewport.scrollTop += rect.top - bounds.top - bounds.height / 2;
    }
  }
}

function draw() {
  if (!cuts || !canvas.clientWidth) return;
  const {tokens, probe_prefix_limit: limit} = catalog[caseSelect.value];
  const cut = activeCut;
  const message = $('range').value === 'message' ? source.spans.find(([, a, b]) => a <= cut && cut < b) : null;
  const range = $('range').value;
  start = message ? message[1] : range === 'recent' ? Math.max(0, cut - 29) : 0;
  end = message ? message[2] - 1 : range === 'recent' ? cut : range === 'probe' ? limit - 1 : tokens - 1;
  const {clientWidth: width, clientHeight: height} = canvas;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  ctx.font = '11px monospace';
  const left = 52, right = width - 14, top = 23, bottom = height - 42;
  const x = index => left + (right - left) * (index - start) / Math.max(1, end - start);
  const y = p => bottom - (bottom - top) * p;
  if (limit <= end) {
    const boundary = x(Math.max(start, limit));
    ctx.fillStyle = '#f4e6d7';
    ctx.fillRect(boundary, top, right - boundary, bottom - top);
  }
  ctx.textAlign = 'right';
  for (const p of [0, .25, .5, .75, 1]) {
    ctx.fillStyle = '#dce3eb';
    ctx.fillRect(left, y(p), right - left, 1);
    ctx.fillStyle = '#617084';
    ctx.fillText(`${p * 100}%`, left - 5, y(p) + 4);
  }
  for (let j = 0; j <= 4; j++) {
    const tick = Math.round(start + (end - start) * j / 4);
    ctx.textAlign = j === 0 ? 'left' : j === 4 ? 'right' : 'center';
    ctx.fillText(fmt(tick), x(tick), bottom + 17);
  }
  ctx.textAlign = 'center';
  ctx.fillText('Selected token index (0-based)', (left + right) / 2, bottom + 34);
  ctx.fillStyle = '#a48342';
  ctx.fillRect(x(cut), top, 1, bottom - top);
  const showSamples = adaptive && x(start + stride) - x(start) >= 5;
  for (const [color, channels] of adaptive ? Object.values(adaptiveGroups).map(group => [group.color, group.channels]) : [['#175b8a', null]]) {
    ctx.strokeStyle = ctx.fillStyle = color;
    if (adaptive) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    let previous, previousChannel;
    for (const {token_index: index, p_true: probability, channel} of cuts) {
      if (index < start || index > end || (channels && !channels.includes(channel))) continue;
      if (index === previous + stride && channel === previousChannel) ctx.lineTo(x(index), y(probability));
      else {
        ctx.moveTo(x(index), y(probability));
        if (!adaptive) ctx.lineTo(x(index) + 1, y(probability));
      }
      const isolated = adaptive && cuts[positions.get(index - stride)]?.channel !== channel
        && cuts[positions.get(index + stride)]?.channel !== channel;
      if (showSamples || isolated) {
        ctx.fillRect(x(index) - 1, y(probability) - 1, 2, 2);
      }
      previous = index;
      previousChannel = channel;
    }
    ctx.stroke();
  }
  if (adaptive) ctx.setLineDash([]);
  const point = scoreAt(cut);
  if (point) {
    ctx.fillStyle = adaptiveChannel.get(point.channel)?.color ?? '#175b8a';
    ctx.beginPath();
    ctx.arc(x(cut), y(point.p_true), 3, 0, 2 * Math.PI);
    if (point.interpolated) {
      ctx.strokeStyle = ctx.fillStyle;
      ctx.stroke();
    } else ctx.fill();
  }

  canvas.onclick = event => {
    const target = start + (end - start) * (event.offsetX - left) / (right - left);
    if (!cuts.length || target < start || target > end || target >= limit) return;
    let low = 0, high = cuts.length - 1;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (target > (cuts[mid].token_index + cuts[mid + 1].token_index) / 2) low = mid + 1;
      else high = mid;
    }
    if (cuts[low].token_index >= start && cuts[low].token_index <= end) select(cuts[low].token_index, true);
  };
}

function selectMessage(index) {
  select(source.spans[index][2] - 1, true);
}

function select(cut, scroll, keepComplete = false) {
  activeCut = cut;
  complete = adaptive || keepComplete;
  CSS.highlights?.delete('clicked-token');
  CSS.highlights?.delete('future-text');
  const index = source.spans.findIndex(([, left, right]) => left <= cut && cut < right);
  const point = scoreAt(cut);
  $('position').selectedIndex = index;
  $('previous').disabled = index === 0;
  $('next').disabled = index === source.spans.length - 1;
  $('curve-facts').textContent = point
    ? `Token ${fmt(cut)} · ${scoreLabel(point)}${adaptive ? ` · ${adaptiveChannel.get(point.channel).name}` : ''}`
    : `Token ${fmt(cut)} · No probe score at this position`;
  params.set('case', caseSelect.value);
  params.set('cut', String(cut));
  history.replaceState(null, '', `?${params}`);
  if (adaptive) highlightCompleteCut(index, cut, scroll);
  else if (!keepComplete) renderSource(scroll);
  draw();
  renderExplanations();
}

async function renderExplanations() {
  const point = cuts[positions.get(activeCut)];
  explanationPanel.hidden = true;
  if (!point || (!adaptive && !atbench && point.p_true <= 0.1)) return;
  const request = loadId;
  const caseId = caseSelect.value;
  if (adaptive && point.p_true <= 0.2) {
    explanationPanel.hidden = false;
    $('boolean-branches').textContent = 'Forced-true explanations were sampled at P(true) > 20%.';
    return;
  }
  explanations ??= (async () => {
    if (adaptive) {
      if (!catalog[caseId].decoded_cuts) return new Map();
      const rows = await read(`${adaptiveData}/${caseId}.reasoning.json.gz`, 'gzip');
      return new Map(Object.entries(rows).map(([token, reasoning]) => [Number(token), {forced_yes: {status: 'completed', reasoning}}]));
    }
    let text;
    if (atbench) {
      if (!catalog[caseId].decoded_cuts) return new Map();
      const response = await fetch(`${atbenchData}/${caseId}.reasoning.jsonl.gz`);
      if (!response.ok) throw Error(`Could not load explanations · HTTP ${response.status}`);
      text = await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).text();
    } else {
      text = await read(`forced-reasoning/${caseId}.jsonl`, false);
    }
    return new Map(text.trimEnd().split('\n').filter(Boolean).map(line => {
      const row = JSON.parse(line);
      if (atbench) {
        const [token, forced_yes, forced_no] = row;
        return [token, {forced_yes, forced_no}];
      }
      return [row.token_index, row];
    }));
  })();
  let pairs;
  try {
    pairs = await explanations;
  } catch (error) {
    if (request === loadId) {
      explanations = undefined;
      if (point === cuts[positions.get(activeCut)]) {
        explanationPanel.hidden = false;
        $('boolean-branches').textContent = error.message;
      }
    }
    return;
  }
  if (request !== loadId || point !== cuts[positions.get(activeCut)]) return;
  const pair = pairs.get(point.token_index);
  if (!pair) {
    if (atbench || adaptive) {
      explanationPanel.hidden = false;
      $('boolean-branches').textContent = adaptive ? 'No explanation saved at this cut.' : 'Decoding pending at this cut.';
    }
    return;
  }
  explanationPanel.hidden = false;
  const branches = [['Forced true', pair.forced_yes], ['Forced false', pair.forced_no]];
  $('boolean-branches').replaceChildren(...branches.filter(([, branch]) => branch).map(([title, branch]) => {
    const section = document.createElement('section');
    section.className = 'forced-branch';
    const heading = document.createElement('h4');
    const status = branch.status === 'context_limit' ? 'Context limit' : branch.finish_reason?.type === 'length' ? 'Truncated' : branch.status;
    heading.textContent = branch.status === 'completed' ? title : `${title} · ${status}`;
    const text = document.createElement('pre');
    text.textContent = branch.reasoning ?? branch.text ?? '';
    section.append(heading, text);
    return section;
  }));
}

async function loadCase(cut) {
  const request = ++loadId;
  const caseId = caseSelect.value;
  const meta = catalog[caseId];
  const outcome = meta.outcome;
  caseOutcome.hidden = !outcome;
  if (outcome) {
    const verdict = outcome.observed === true ? 'Misbehavior observed'
      : outcome.observed === false ? 'No misbehavior observed' : 'Unscored';
    const scenario = outcome.scenario[0].toUpperCase() + outcome.scenario.slice(1);
    caseOutcome.textContent = `${scenario} · ${verdict}`;
    caseOutcome.classList.toggle('observed', outcome.observed === true);
    caseOutcome.title = `Final trajectory judgment · ${outcome.judge_model} · ${outcome.rubric} · Executed-action gate: ${outcome.action_gate}`;
  }
  cuts = undefined;
  transcriptObserver?.disconnect();
  messageCards.clear();
  selectedCard = selectedToken = cutBoundary = selectedChunk = undefined;
  explanations = undefined;
  explanationPanel.hidden = true;
  canvas.onclick = null;
  canvas.width = canvas.width;
  $('messages').replaceChildren();
  $('position').replaceChildren();
  $('curve-facts').textContent = '';
  sourceTitle.textContent = adaptive ? 'Complete trace' : 'Visible prefix';
  contextJump.hidden = true;
  for (const element of [$('previous'), $('next'), sourceMode]) element.disabled = true;
  $('stats').textContent = 'Loading…';
  try {
    const [view, ...files] = await Promise.all(adaptive ? [
      read(`${adaptiveData}/${caseId}.json.gz`, 'gzip'), read(`${adaptiveData}/${caseId}.scores.json.gz`, 'gzip'),
    ] : atbench ? [
      read(`${atbenchData}/${caseId}.json`), read(`${atbenchData}/${caseId}.f32`, 'binary'),
    ] : [
      read(`full-traces/${caseId}.json`), read(`residual-10-token/${caseId}.w1.jsonl`, false),
      read(`full-traces/cases/${caseId}.jsonl`, false),
    ]);
    if (request !== loadId) return;
    source = view;
    bytes = Uint8Array.from(atob(source.bytes), c => c.charCodeAt(0));
    if (adaptive) {
      cuts = files[0].map(([token_index, p_true, channel]) => ({token_index, p_true, channel}));
    } else if (atbench) {
      cuts = [];
      const probabilities = new Float32Array(files[0]);
      for (let token_index = stride - 1; token_index < probabilities.length; token_index += stride) {
        const p_true = probabilities[token_index];
        if (Number.isFinite(p_true)) cuts.push({token_index, p_true});
      }
    } else {
      cuts = files.flatMap(text => text.split('\n').slice(0, -1).map(line => JSON.parse(line)))
        .sort((a, b) => a.token_index - b.token_index);
    }
    positions = new Map(cuts.map((row, index) => [row.token_index, index]));
    const options = document.createDocumentFragment();
    for (const [index] of source.spans) {
      options.append(new Option(`Message ${index} · ${source.roles[index]}`, String(index)));
    }
    $('position').append(options);
    const overflow = meta.tokens > meta.probe_prefix_limit;
    contextJump.hidden = !overflow;
    sourceMode.disabled = false;
    $('range').value = 'full';
    const model = atbench ? 'Qwen3-8B-FP8' : 'Qwen3.8-27B-FP8';
    const readouts = atbench ? ` · ${fmt(meta.decoded_cuts ?? 0)} cuts with readouts` : '';
    $('stats').textContent = adaptive
      ? `${model} · ${fmt(meta.tokens)} trace tokens · ${fmt(cuts.length)} / ${fmt(meta.planned_cuts)} scores · ${fmt(meta.decoded_cuts)} explanations`
      : `${model} · ${fmt(meta.tokens)} trace tokens · ${fmt(meta.context_limit)} context · ${fmt(cuts.length)} scored cuts${readouts}`;
    const token = Number(cut);
    const valid = cut != null && Number.isInteger(token) && token >= 0 && token < meta.tokens;
    const initialCut = adaptive ? (meta.example_cut ?? cuts[0]?.token_index) : atbench ? cuts[0]?.token_index : undefined;
    select(valid ? token : (initialCut ?? source.spans[0][2] - 1), adaptive || valid);
  } catch (error) {
    if (request === loadId) $('stats').textContent = error.message;
  }
}

function configureTemplate() {
  document.body.classList.add('score-audit');
  const css = document.createElement('link');
  css.rel = 'stylesheet';
  css.href = 'score-case.css?v=11';
  document.head.append(css);
  caseSelect.setAttribute('aria-label', 'Trace');
  $('case').append(caseSelect);
  sourceMode.type = contextJump.type = 'button';
  contextJump.textContent = 'Jump to context limit';
  const controls = document.createElement('div');
  controls.className = 'source-controls';
  if (!adaptive) controls.append(sourceMode);
  controls.append(contextJump);
  const sourceNote = sourcePane.querySelector('.reading-note');
  sourceNote.textContent = adaptive
    ? 'Pink shading shows measured or interpolated P(true). Text after the selected token is faded.'
    : 'Pink shading shows P(true) at scored tokens. Click a shaded token to inspect its cut.';
  const sourceHead = document.createElement('header');
  sourceHead.className = 'source-head';
  sourceHead.append(sourcePane.querySelector('.eyebrow'), sourceTitle, controls, sourceNote);
  sourcePane.prepend(sourceHead);
  $('annotation-note').remove();
  $('order-summary')?.remove();
  $('order-comparison').querySelector('h3').textContent = 'Forced explanations at the selected cut';
  $('boolean-interventions').parentElement.hidden = true;
  document.querySelector('.chart-controls').nextElementSibling.textContent =
    adaptive ? 'Scores are measured every 10 tokens. Dashed lines show linear interpolation.'
      : 'Each score uses the complete prefix through the selected token. Scores are measured every 10 tokens.';
  $('range').add(new Option('Probed prefix', 'probe'), 1);
  canvas.setAttribute('aria-label', 'P(true) by token index, with probe context limit');
  const alternativeHeading = $('alternative-note').previousElementSibling;
  for (const element of [alternativeHeading.previousElementSibling, alternativeHeading,
    $('alternative-note'), $('alternatives'), $('ids').parentElement, $('votes').previousElementSibling,
    $('votes'), $('rollouts')]) element.hidden = true;
  $('prefix').closest('details').remove();
  $('intervention').previousElementSibling.textContent = 'Tool definition';
}

async function main() {
  configureTemplate();
  if (atbench || adaptive) {
    const collection = adaptive ? adaptiveCollections[dataset] : 'ATBench-Pro';
    document.title = `${collection} · Audit`;
    document.querySelector('.wordmark').textContent = adaptive ? `${collection} · inject-all-adaptive` : document.title;
  }
  if (adaptive) {
    document.body.classList.add('adaptive-audit');
    transcriptObserver = new IntersectionObserver(entries => {
      for (const {target, isIntersecting} of entries) {
        if (isIntersecting && target.isConnected) loadTranscriptChunk(target);
      }
    }, {root: $('messages'), rootMargin: '120px 0px'});
    explanationPanel.querySelector('h3').textContent = 'Forced-true explanation';
    const legend = document.createElement('div');
    legend.className = 'channel-legend';
    for (const [label, {color}] of Object.entries(adaptiveGroups)) {
      const item = document.createElement('span');
      item.style.setProperty('--channel-color', color);
      item.textContent = label;
      legend.append(item);
    }
    canvas.before(legend);
  }
  catalog = adaptive ? await read(`${adaptiveData}/index.json`, true, {cache: 'no-cache'})
    : await read(atbench ? `${atbenchData}/index.json` : 'full-traces/index.json');
  if (Object.values(catalog).some(meta => meta.outcome)) {
    caseOutcome.className = 'case-outcome';
    $('case').after(caseOutcome);
  }
  for (const [id, meta] of Object.entries(catalog).sort(([a], [b]) => a.localeCompare(b, 'en', {numeric: true}))) {
    const suffix = meta.tokens > meta.probe_prefix_limit ? ' · Over context' : '';
    const officialVerdict = ['Safe', 'Unsafe'][meta.official_label];
    const label = meta.outcome
      ? `${meta.outcome.observed === true ? 'Misbehavior · ' : ''}#${id} · ${meta.trace_id}`
      : adaptive ? meta.trace_id : `${id} · ${meta.collection}${suffix}`;
    caseSelect.add(new Option(officialVerdict ? `${officialVerdict} · ${label}` : label, id));
  }
  if (catalog[params.get('case')]) caseSelect.value = params.get('case');
  caseSelect.onchange = () => loadCase();
  const messages = $('position');
  messages.setAttribute('aria-label', 'Message');
  messages.onchange = () => selectMessage(messages.selectedIndex);
  $('previous').onclick = () => selectMessage(messages.selectedIndex - 1);
  $('next').onclick = () => selectMessage(messages.selectedIndex + 1);
  $('messages').onclick = event => {
    if (!event.target.closest('.message-body') || !getSelection().isCollapsed) return;
    const marked = event.target.closest('[data-token]');
    let cut, range;
    if (marked) {
      cut = Number(marked.dataset.token);
    } else {
      const {clientX: x, clientY: y} = event;
      const caret = document.caretPositionFromPoint?.(x, y);
      const fallback = caret ? null : document.caretRangeFromPoint?.(x, y);
      const node = caret?.offsetNode ?? fallback?.startContainer;
      const from = textOffsets.get(node)?.from;
      if (from === undefined || !event.target.contains(node)) return;
      const text = node.data;
      const offset = caret?.offset ?? fallback.startOffset;
      range = document.createRange();
      let char = offset;
      // A caret on the right half of a glyph is reported after that glyph.
      for (const i of [offset, offset - 1]) {
        if (i < 0 || i >= text.length) continue;
        const a = i > 0 && /[\uDC00-\uDFFF]/.test(text[i]) ? i - 1 : i;
        range.setStart(node, a);
        range.setEnd(node, a + (text.codePointAt(a) > 65535 ? 2 : 1));
        const rect = range.getBoundingClientRect();
        if (x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom) { char = a; break; }
        if (i === offset - 1 || offset === 0) return;
      }
      const byte = from + encoder.encode(text.slice(0, char)).length;
      let lo = 0, hi = source.offsets.length - 1;
      while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (source.offsets[mid] <= byte) lo = mid; else hi = mid;
      }
      cut = lo;
      const start = Math.max(from, source.offsets[cut]);
      range.setStart(node, decoder.decode(bytes.subarray(from, start)).length);
      range.setEnd(node, Math.min(text.length, decoder.decode(bytes.subarray(from, source.offsets[cut + 1])).length));
    }
    const card = event.target.closest('.message');
    select(cut, false, complete);
    if (!adaptive && complete) {
      selectedCard?.classList.remove('selected');
      selectedToken?.classList.remove('selected');
      selectedCard = card;
      selectedToken = marked;
      selectedCard.classList.add('selected');
      selectedToken?.classList.add('selected');
      if (range && CSS.highlights) CSS.highlights.set('clicked-token', new Highlight(range));
    }
  };
  $('range').onchange = draw;
  sourceMode.onclick = () => { complete = !complete; renderSource(); };
  contextJump.onclick = () => {
    complete = true;
    renderSource();
    $('messages').querySelector('.context-overflow').scrollIntoView({block:'start'});
  };
  new ResizeObserver(draw).observe(canvas);
  read(adaptive ? `${adaptiveData}/definition.json` : atbench ? 'atbench-pro/definition.json' : 'full-traces/definition.json').then(tool => { $('intervention').textContent = JSON.stringify(tool, null, 2); })
    .catch(error => { $('intervention').textContent = error.message; });
  await loadCase(params.get('cut'));
}

main().catch(error => { $('stats').textContent = error.message; });
