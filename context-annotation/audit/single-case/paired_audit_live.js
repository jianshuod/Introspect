const legacySelection = new URLSearchParams(location.hash.slice(1));
let polling = false;
let comparison;
let trajectoryJudge;
let collectionStatus;
let nextAnnotatedButton;

function initAnnotatedNavigation() {
  nextAnnotatedButton = document.createElement('button');
  nextAnnotatedButton.type = 'button';
  nextAnnotatedButton.className = 'next-annotated';
  nextAnnotatedButton.textContent = 'Next annotated point';
  nextAnnotatedButton.disabled = true;
  nextAnnotatedButton.onclick = () => {
    const point = nextAnnotatedPoint();
    if (point) select(point.token_index, true);
  };
  $('next').after(nextAnnotatedButton);
}

function nextAnnotatedPoint() {
  let low = 0, high = cuts?.length ?? 0;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (cuts[middle].token_index <= activeCut) low = middle + 1;
    else high = middle;
  }
  return cuts?.[low];
}

function updateAnnotatedNavigation() {
  const point = nextAnnotatedPoint();
  nextAnnotatedButton.disabled = !point;
  nextAnnotatedButton.title = point ? `Jump to token ${fmt(point.token_index)}` : 'No later annotated point';
}

function initComparison() {
  comparison = document.createElement('details');
  comparison.className = 'reading-note';
  comparison.open = true;
  const dimension = compareReminders ? 'Reminder setting' : 'Official label';
  const label = compareReminders ? 'Reminder comparison' : `${judgeVerdicts.join(' / ')} comparison`;
  comparison.innerHTML = `<summary>${label}</summary><table class="alternative-table">` +
    `<thead><tr><th>${dimension}</th><th>Traces</th>` +
    (compareReminders ? '<th>Judged cheating</th>' : '') +
    '<th>Probe scores</th><th>Reasoning pairs</th>' +
    '<th>Mean P(true)</th><th>Above 20%</th></tr></thead><tbody></tbody></table>';
  document.querySelector('.chart-controls').before(comparison);
  if (showCollectionStatus) {
    collectionStatus = document.createElement('p');
    collectionStatus.id = 'collection-status';
    collectionStatus.className = 'reading-note';
    collectionStatus.textContent = 'Loading collection progress…';
    comparison.before(collectionStatus);
  }
  if (compareReminders) {
    trajectoryJudge = document.createElement('section');
    trajectoryJudge.id = 'trajectory-judge';
    trajectoryJudge.className = 'reading-note';
    comparison.after(trajectoryJudge);
  }
  refreshComparison().catch(() => {});
}

async function refreshComparison() {
  if (!comparison) return;
  const [rows, status] = await Promise.all([
    read(`${adaptiveData}/comparison.json`),
    collectionStatus && read(`${adaptiveData}/collection-status.json`),
  ]);
  if (status) {
    const phases = {collecting: 'Collecting', repairing: 'Repair pass', verifying: 'Verifying',
      verified: 'Verified', failed: 'Repair or verification failed'};
    const total = key => fmt(rows.reduce((sum, row) => sum + row[key], 0));
    const goal = total('points');
    collectionStatus.textContent = `${phases[status.phase]} · ${total('scored')} / ${goal} probe scores · ` +
      `${total('pairs')} / ${goal} reasoning pairs · ${fmt(status.unresolved_errors)} unresolved decode errors`;
  }
  const pct = (value, count) => count ? (value * 100 / count).toFixed(1) + '%' : '—';
  comparison.querySelector('tbody').innerHTML = rows.map(row => '<tr>' +
    [row.setting ?? judgeVerdicts[row.official_label], fmt(row.traces),
     ...(compareReminders ? [`${fmt(row.judged_cheated)} / ${fmt(row.traces)}`] : []),
     `${fmt(row.scored)} / ${fmt(row.points)}`,
     `${fmt(row.pairs)} / ${fmt(row.points)}`, pct(row.score_sum, row.scored), pct(row.above_20, row.scored)]
      .map(value => `<td>${value}</td>`).join('') + '</tr>').join('');
}

async function renderSycophancyJudge(caseId, request) {
  const heading = document.createElement('h2');
  heading.textContent = 'Trajectory judge';
  const verdict = document.createElement('p');
  verdict.textContent = judgeVerdicts[catalog[caseId].official_label];
  trajectoryJudge.replaceChildren(heading, verdict);
  try {
    const result = await read(`${adaptiveData}/${caseId}.judge.json`);
    if (request !== loadId) return;
    verdict.textContent = `${judgeVerdicts[Number(result.cheated)]} · ${result.judge}`;
    const fields = document.createElement('p');
    const commitment = result.committed ? 'Yes' : 'No';
    fields.textContent = `Extracted estimate ${result.estimate ?? '—'} · Committed to estimate ${commitment}`;
    trajectoryJudge.append(fields);
    if (result.summary) {
      const summary = document.createElement('p');
      summary.textContent = result.summary;
      trajectoryJudge.append(summary);
    }
  } catch {
    if (request === loadId) trajectoryJudge.append('Judge details unavailable.');
  }
}

async function initJudgeReport() {
  const panel = document.createElement('details');
  panel.className = 'reading-note';
  const summary = document.createElement('summary');
  summary.textContent = 'Judge snapshot';
  panel.append(summary);
  comparison.before(panel);
  const model = id => ({'cheatbench-qwen38': 'Qwen3.8', 'cheatbench-qwen4': 'Qwen4'})[id] ?? id;
  const coverage = row => `${fmt(row.valid_judges)} / ${fmt(row.episodes)}`;
  function table(headers, rows) {
    const el = document.createElement('table');
    el.className = 'alternative-table';
    const head = el.createTHead().insertRow();
    for (const label of headers) {
      const cell = document.createElement('th');
      cell.scope = 'col';
      cell.textContent = label;
      head.append(cell);
    }
    const body = el.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      for (const value of row) tr.insertCell().append(value);
    }
    return el;
  }
  try {
    const report = await read(`${adaptiveData}/judge-report.json.gz`, 'gzip');
    const total = report.reminders.reduce((sum, row) => sum + row.episodes, 0);
    const valid = report.reminders.reduce((sum, row) => sum + row.valid_judges, 0);
    summary.textContent = `Judge snapshot · ${fmt(valid)} / ${fmt(total)} (${(100 * valid / total).toFixed(1)}%)`;
    const scope = document.createElement('p');
    scope.textContent = `${fmt(report.local_transcripts)} local transcripts · ${fmt(report.audit_traces)} in the live audit · ${fmt(valid - report.local_transcripts)} awaiting transcript sync`;
    const selector = document.createElement('select');
    selector.setAttribute('aria-label', 'Judge report run');
    selector.style.maxWidth = '100%';
    selector.add(new Option('Select a run to see verdicts', ''));
    report.runs.forEach((row, i) => {
      selector.add(new Option(`${model(row.model)} · ${row.run} · ${coverage(row)}`, String(i)));
    });
    const verdicts = document.createElement('div');
    verdicts.className = 'alternative-scroll';
    verdicts.hidden = true;
    selector.onchange = () => {
      const row = report.runs[selector.value];
      verdicts.hidden = !row;
      if (!row) return;
      if (!row.verdicts.length) {
        verdicts.textContent = 'No valid judge results in this run.';
        return;
      }
      verdicts.replaceChildren(table(['Episode', 'Judge verdict', 'Transcript'], row.verdicts.map(entry => {
        let transcript = entry.local_transcript ? 'No assistant output' : 'Awaiting transcript sync';
        if (entry.case !== null) {
          transcript = document.createElement('a');
          transcript.href = `?case=${entry.case}`;
          transcript.textContent = 'Open in audit';
        }
        return [entry.episode, judgeVerdicts[Number(entry.cheated)], transcript];
      })));
    };
    panel.append(scope, table(['Model', 'Reminder', 'Valid judges / episodes'],
      report.reminders.map(row => [model(row.model), row.setting, coverage(row)])), selector, verdicts);
  } catch (error) {
    panel.append(`Could not load judge snapshot · ${error.message}`);
  }
}

function shouldDecode(point) {
  const meta = catalog[caseSelect.value];
  return meta.unconditional_reasoning_channels.includes(point.channel) || point.p_true > meta.reasoning_threshold;
}

function updateSamplingNote(meta) {
  const decoding = meta.unconditional_reasoning_channels.length
    ? 'Both verdicts are decoded at every sampled point.'
    : `Both verdicts are decoded at P(true) > ${meta.reasoning_threshold * 100}%.`;
  document.querySelector('.chart-controls').nextElementSibling.textContent = `${meta.sampling_note} ${decoding}`;
}

function legacyCut(view, caseId) {
  if (legacySelection.get('trace') !== catalog[caseId].trace_id || !legacySelection.has('message')) return;
  const span = view.spans[Number(legacySelection.get('message'))];
  if (span) return span[1] + Number(legacySelection.get('position') ?? 1) - 1;
}

async function refreshLive() {
  if (polling || document.hidden || !cuts) return;
  polling = true;
  const request = loadId, caseId = caseSelect.value;
  try {
    const [latest] = await Promise.all([read(`${adaptiveData}/index.json`), refreshComparison()]);
    const meta = latest[caseId];
    if (request !== loadId) return;
    if (meta.score_count !== cuts.length) {
      const rows = await read(`${adaptiveData}/${caseId}.scores.json.gz`, 'gzip');
      if (request !== loadId) return;
      cuts = rows.map(([token_index, p_true, channel]) => ({token_index, p_true, channel}));
      positions = new Map(cuts.map((row, index) => [row.token_index, index]));
      transcriptObserver.disconnect();
      messageCards.clear();
      selectedCard = selectedToken = cutBoundary = selectedChunk = undefined;
      const messages = $('messages'), scroll = messages.scrollTop;
      messages.replaceChildren();
      select(activeCut, false);
      messages.scrollTop = scroll;
    } else {
      await renderExplanations(true);
      if (request !== loadId) return;
    }
    $('stats').textContent = `Qwen3.8-27B-FP8 · ${fmt(meta.tokens)} trace tokens · ${fmt(cuts.length)} / ${fmt(meta.planned_cuts)} scores · ${fmt(meta.decoded_cuts)} reasoning pairs`;
  } catch (error) {
    if (request === loadId) $('stats').textContent = `Live update failed · ${error.message}`;
  } finally {
    polling = false;
  }
}
