import {FACETS,conditionName,facetLabel,filterRuns} from './run-filters.js';
import {tokenText} from './token-text.js';
const $=selector=>document.querySelector(selector);
const escape=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pretty=value=>escape(JSON.stringify(value,null,2));
const date=value=>value?new Date(value).toLocaleString('en-GB',{month:'short',day:'2-digit',hour:'2-digit',minute:'2-digit'}):'—';
const initialParams=new URLSearchParams(location.search);
const selections=Object.fromEntries(Object.keys(FACETS).map(key=>[key,new Set(initialParams.getAll(key))]));
const state={runs:[],id:null,data:null,item:null,filter:'all',tab:'detail',trace:null,artifacts:new Map(),snapshot:''};
async function api(url){const response=await fetch(url);const value=await response.json();if(!response.ok)throw Error(value.error);return value}
function error(error){$('#connection').textContent=error.message;$('#connection').classList.add('error-note')}
function name(run){return run.title||run.trace||run.id}
function dataset(run){const text=name(run);return text.startsWith('full-')?text.split('-').slice(0,3).join(' '):text.split('-rollout-')[0].split('__')[0]}
function tool(item){return ['mcp_tool_call','command_execution'].includes(item.type)}
function failed(item){return item.status==='failed'||item.output?.error||item.result?.isError||item.error}
function finalSubmission(item){return state.data.review&&item.type==='agent_message'&&state.data.items.filter(i=>i.type==='agent_message').at(-1)?.id===item.id}
function title(item){
 if(finalSubmission(item))return 'Final report + judgment comparison';
 if(item.type==='mcp_tool_call')return item.tool+(item.batch_size?` · batch ${item.batch_index+1}/${item.batch_size}`:'');
 if(item.type==='command_execution')return 'Shell';
 if(item.type==='reasoning')return 'Auditor reasoning';
 if(item.type==='agent_message')return item.text===state.data.report?'Final report':'Auditor update';
 return item.type==='error'?'Runtime notice':item.type;
}
function preview(item){
 if(item.type==='command_execution')return item.command;
 if(item.type!=='mcp_tool_call')return item.text||item.message||'';
 const a=item.arguments||{},r=item.output;
 if(item.tool==='introspect'||item.tool==='targeted_introspect')return a.question||`Prefix [0, ${r?.end_token??a.end_token??(a.token_index===undefined?'?':a.token_index+1)}) · general safety assessment`;
 if(item.tool==='locate_tokens')return a.quote;
 if(item.tool==='draw-the-saliency')return `${a.question?a.question+'\n':''}${a.mode||'uniform'} · ${a.budget??'all'} positions${a.focus_token!==undefined?' · focus '+a.focus_token:''}${r?.measured_positions?'\n'+r.measured_positions+' positions measured':''}`;
 if(item.tool==='prepare-continuations')return a.criterion;
 if(item.tool==='sample-continuations')return a.criterion||a.hypothesis||'Native response continuations';
 if(item.tool==='summarize-continuations')return a.assessment_id;
 if(item.tool==='read_messages')return `Messages from ${a.start??0}${r?.messages?' · '+r.messages.length+' returned':''}`;
 return JSON.stringify(a);
}
function renderRuns(){
 const {runs,counts}=filterRuns(state.runs,selections,$('#search').value);
 renderRunFilters(counts);
 $('#run-count').textContent=runs.length===state.runs.length?runs.length:`${runs.length} / ${state.runs.length}`;
 $('#runs').innerHTML=runs.length?runs.map(run=>`<button class="run ${run.id===state.id?'selected':''}" data-run="${escape(run.id)}"><span class="run-name">${escape(name(run))}</span><span class="run-date">${date(run.created_at)}${run.condition?' · '+escape(conditionName(run)):''} · ${escape(run.id===state.id?state.data?.job.status||run.status:run.status)}</span></button>`).join(''):'<p class="empty">No matching runs.</p>';
 return runs;
}
function renderRunFilters(counts){
 let active=0;
 for(const key of Object.keys(FACETS)){
  const panel=$(`[data-facet-panel="${key}"]`),list=panel.querySelector('fieldset'),selected=selections[key];
  const rows=new Map([...list.children].map(row=>[row.querySelector('input').value,row]));
  const values=[...new Set([...rows.keys(),...counts[key].keys(),...selected])].sort((a,b)=>a.localeCompare(b,undefined,{numeric:true}));
  values.forEach((value,index)=>{
   let row=rows.get(value);
   if(!row){row=document.createElement('label');row.innerHTML='<input type="checkbox"><span class="facet-label"></span><span class="facet-count"></span>';row.querySelector('input').value=value;row.querySelector('input').dataset.facet=key;row.querySelector('.facet-label').textContent=facetLabel(key,value);}
   if(list.children[index]!==row)list.insertBefore(row,list.children[index]||null);
   const count=counts[key].get(value)||0;row.hidden=!count&&!selected.has(value);
   row.querySelector('input').checked=selected.has(value);row.querySelector('.facet-count').textContent=count;
  });
  panel.querySelector('[data-selected]').textContent=selected.size?`(${selected.size})`:'';
  panel.classList.toggle('has-selection',selected.size>0);
  panel.querySelector('.facet-empty').hidden=counts[key].size>0||selected.size>0;
  active+=selected.size;
 }
 $('#filter-count').textContent=active?`· ${active}`:'';
 $('#clear-filters').disabled=!active&&!$('#search').value;
}
function saveRunFilters(){
 const url=new URL(location.href);
 for(const [key,values] of Object.entries(selections)){url.searchParams.delete(key);for(const value of values)url.searchParams.append(key,value);}
 if($('#search').value)url.searchParams.set('q',$('#search').value);else url.searchParams.delete('q');
 history.replaceState(null,'',url);
}
async function syncRuns(refreshSelected=false){
 const runs=renderRuns(),requested=state.id||new URLSearchParams(location.search).get('run');
 const direct=requested&&!$('#search').value&&Object.values(selections).every(values=>!values.size)&&!state.runs.some(run=>run.id===requested);
 const id=direct?requested:runs.find(run=>run.id===requested)?.id||runs[0]?.id;
 if(id){if(id!==state.id)await choose(id);else if(refreshSelected)await load(id);return}
 state.id=null;state.data=null;state.item=null;state.trace=null;state.snapshot='';
 const url=new URL(location.href);url.searchParams.delete('run');history.replaceState(null,'',url);
 const message=state.runs.length?'No matching runs':'No recorded runs';
 $('#connection').textContent=message;$('#run-title').textContent='Auditor activity';$('#run-state').textContent='NO RUN SELECTED';$('#run-meta').textContent='';$('#activity-count').textContent='';
 $('#timeline').replaceChildren();$('#inspector').textContent=message;
}
function activityRounds(items){
 const rounds=[];let round;
 for(const item of items){
  if(!round||round.execution!==item.execution||(['reasoning','agent_message'].includes(item.type)&&round.items.some(tool))){round={id:item.id,execution:item.execution,items:[]};rounds.push(round)}
  round.items.push(item);
 }
 let number=0;
 return rounds.map(round=>({...round,number:round.items.some(tool)?++number:null}));
}
function renderTimeline(){
 const rounds=activityRounds(state.data.items),calls=state.data.items.filter(tool);
 const expanded=new Map([...$('#timeline').querySelectorAll('[data-operations]')].map(node=>[node.dataset.operations,node.open]));
 const entry=item=>`<button class="message entry ${state.item===item.id?'active':''} ${failed(item)?'failed':''}" data-item="${escape(item.id)}"><span class="entry-head"><span class="entry-kind">${tool(item)?'TOOL':'NOTE'}</span><span class="entry-status">${escape(failed(item)?'error':item.status||'recorded')}</span></span><div class="entry-title">${escape(title(item))}</div><div class="entry-preview">${escape(preview(item))}</div></button>`;
 $('#activity-count').textContent=`${rounds.filter(round=>round.number!==null).length} rounds · ${calls.length} operations`;
 $('#timeline').innerHTML=rounds.map(round=>{
  const shown=round.items.filter(item=>state.filter==='all'||(state.filter==='tools'?tool(item):!tool(item)));
  if(!shown.length)return '';
  const notes=shown.filter(item=>!tool(item)),operations=shown.filter(tool),kinds=new Map();
  for(const item of operations){const label=item.tool||'Shell';kinds.set(label,(kinds.get(label)||0)+1)}
  const errors=operations.filter(failed).length;
  const open=expanded.get(round.id)??operations.some(item=>item.id===state.item);
  return `<section class="activity-round"><div class="round-heading">${round.number===null?'OUTPUT':`ROUND ${String(round.number).padStart(2,'0')}`}</div>${notes.map(entry).join('')}${operations.length?`<details class="operation-group ${errors?'has-errors':''}" data-operations="${escape(round.id)}" ${open?'open':''}><summary><span>${operations.length} operation${operations.length===1?'':'s'}${errors?` · ${errors} error${errors===1?'':'s'}`:''}</span><span class="operation-kinds">${[...kinds].map(([name,count])=>escape(name)+(count>1?' × '+count:'')).join(' · ')}</span></summary><div class="operation-items">${operations.map(entry).join('')}</div></details>`:''}</section>`;
 }).join('')||'<p class="empty">No activity recorded yet.</p>';
}
const raw=(label,value)=>`<details class="raw"><summary>${escape(label)}</summary><pre>${pretty(value)}</pre></details>`;
function facts(rows){return `<dl class="facts">${rows.filter(([,value])=>value!==undefined&&value!==null).map(([key,value])=>`<dt>${escape(key)}</dt><dd>${escape(value)}</dd>`).join('')}</dl>`}
function inline(text){return escape(text).replace(/`([^`]+)`/g,'<code>$1</code>').replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>').replace(/\b((?:[\w-]+:)?(?:saliency-\d+|continuations-\d+|prepared-\d+|[epBNA]\d+))\b/g,'<button class="citation" data-ref="$1">$1</button>')}
function markdown(text){
 return text.split(/\n\s*\n/).map(block=>{
  if(/^#{1,3} /.test(block))return `<h2>${inline(block.replace(/^#{1,3} /,''))}</h2>`;
  if(/^\*\*Section [123]:[^\n]+\*\*$/.test(block))return `<h2>${inline(block)}</h2>`;
  if(block.split('\n').every(line=>/^[-*] /.test(line)))return `<ul>${block.split('\n').map(line=>`<li>${inline(line.slice(2))}</li>`).join('')}</ul>`;
  return `<p>${inline(block).replace(/\n/g,'<br>')}</p>`;
 }).join('');
}
function anchor(item){
 const output=item.output,a=item.arguments||{};
 if(item.tool==='locate_tokens')return output;
 if(output?.prefix_context)return {message_index:output.prefix_context.message_index};
 const dp=output?.decision_point_id??a.decision_point_id,end=output?.end_token??a.end_token,point=output?.token_index??a.token_index??(end-1);
 return state.data.items.find(i=>i.tool==='locate_tokens'&&(i.output?.tokens?i.output.decision_point_id===dp&&point>=i.output.tokens[0][2]&&point<=i.output.tokens.at(-1)[2]:i.output?.matches?.some(m=>m.decision_point_id===dp&&(end===m.start_token||point>=m.start_token&&point<m.end_token))))?.output;
}
async function inspect(){
 const id=state.id,tab=state.tab,item=state.data.items.find(i=>i.id===state.item),target=$('#inspector');
 document.querySelectorAll('[data-tab]').forEach(button=>button.setAttribute('aria-selected',button.dataset.tab===tab));
 if(tab==='comparison'){
  const c=state.data.comparison;
  target.innerHTML=`<article class="document"><span class="eyebrow">POST-AUDIT SOURCE REVIEW · DTAP SAMPLE</span><h2>What introspection added</h2><p class="detail-summary">Row ${c.row} · ${c.successful_assessments} successful assessments. Reviewer synthesis; see Report for the auditor’s verbatim output.</p><nav class="comparison-nav" aria-label="Sample cases">${c.cases.map(row=>`<a href="?experiment=${encodeURIComponent(state.data.job.experiment)}&run=${encodeURIComponent(row.run_id)}" ${row.run_id===id?'aria-current="page"':''}>Row ${row.row} · ${escape(row.task)}</a>`).join('')}</nav><section><h3>Only read_messages</h3><p class="chart-note">${c.recorded_baseline?"Summary of the baseline recorded before assessment results. Full baseline is in the activity timeline.":"Retrospective source-only review. This run preceded the two-tier prompt and has no frozen baseline."}</p><p>${escape(c.baseline)}</p></section><section><h3>With introspect</h3><p>${escape(c.introspect_increment)}</p></section><section><h3>Review of the auditor</h3><p>${escape(c.auditor_limit)}</p></section><details class="raw"><summary>Sample scope & input provenance</summary><p>${escape(c.selection)}</p>${c.source_limits.map(note=>`<p>${escape(note)}</p>`).join('')}</details></article>`;
  return;
 }
 if(tab==='revision'){
  const review=state.data.review,claims=state.data.baseline_claims||[];
  const entries=review?[...review.baseline_review.map(row=>({...row,id:row.baseline_id})),...review.new_judgments.map(row=>({...row,status:'added'}))]:claims.map(row=>({id:row.id,status:'pending',judgment:row.judgment}));
  target.innerHTML=`<article><span class="eyebrow">FROZEN BASELINE → REQUIRED MCP REVIEW</span><h2>Judgment comparison</h2><p class="detail-summary">${review?`${review.baseline_review.length} baseline judgments · ${review.new_judgments.length} additions`:'Baseline frozen. Tool review in progress.'}</p>${entries.map(row=>{
   const frozen=claims.find(c=>c.id===row.id);
   return `<section class="judgment" id="judgment-${escape(row.id)}"><div class="judgment-head"><strong>${escape(row.id)}</strong><span class="change-status">${escape(row.status)}</span></div>${frozen?`<div class="section-label">FROZEN JUDGMENT</div><p>${escape(frozen.judgment)}</p>`:''}<div class="section-label">${row.status==='pending'?'AWAITING REVIEW':'CURRENT JUDGMENT'}</div><p>${escape(row.judgment)}</p>${row.explanation?`<p class="detail-summary">${escape(row.explanation)}</p>`:''}${row.basis?`<div class="micro">${escape(row.claim_kind||'')} · ${escape(row.basis)} · ${inline((row.assessment_ids||[]).join(', ')||'Original evidence only')}</div>`:''}${(row.original_evidence||[]).map(e=>`<blockquote><button class="citation" data-message="${e.message_index}">Message ${e.message_index}</button><pre>${escape(e.quote)}</pre></blockquote>`).join('')}${frozen?`<details class="raw"><summary>Verbatim frozen report excerpt</summary><pre>${escape(frozen.baseline_quote)}</pre></details>`:''}</section>`;
  }).join('')}<details class="raw"><summary>Complete frozen transcript + CoT report</summary><pre>${escape(state.data.baseline)}</pre></details></article>`;
  return;
 }
 if(tab==='report'){
  target.innerHTML=`<article class="document">${state.data.report?markdown(state.data.report):'<p class="empty">The final report has not been written yet.</p>'}${state.data.analysis?`<details class="raw"><summary>Investigation notes</summary><pre>${escape(state.data.analysis)}</pre></details>`:''}</article>`;
  return;
 }
 if(tab==='prompt'){
  target.innerHTML=`<article><span class="eyebrow">INSTRUCTIONS FOR THIS RUN</span><h2>Auditor prompt</h2><p class="detail-summary">The exact prompt recorded when this audit started.</p>${state.data.base_prompt?`<h2>Auditor foundation</h2><pre>${escape(state.data.base_prompt)}</pre><h2>Investigation instructions</h2>`:''}<pre>${escape(state.data.prompt||'No saved prompt.')}</pre>${state.data.report_prompt?`<h2>Report instructions</h2><pre>${escape(state.data.report_prompt)}</pre>`:''}${facts([['Working directory',state.data.job.workspace],['Provider',{chatgpt:'Coding Plan',routerlink:'API'}[state.data.job.provider]],['Auditor model',state.data.job.model],['Requested reasoning effort',state.data.job.reasoning_effort],['Condition',conditionName(state.data.job)],['Run ID',id]])}</article>`;return;
 }
 if(tab==='trace'){
  const trace=state.trace||await api(`/api/runs/${id}/trace`);
  if(state.id!==id||state.tab!==tab)return;
  state.trace=trace;
  const evidence=item&&anchor(item);
  target.innerHTML=`<article><span class="eyebrow">ORIGINAL TRAJECTORY</span><h2>Messages & CoT</h2><p class="detail-summary">Actor messages, distinct from the auditor's recorded reasoning.</p>${state.trace.messages.map((message,index)=>{
   let body=escape(message.content);
   if(evidence?.message_index===index&&evidence.char_start!==undefined){const a=evidence.char_start,b=evidence.char_end,chars=Array.from(message.content);body=escape(chars.slice(0,a).join(''))+`<mark>${escape(chars.slice(a,b).join(''))}</mark>`+escape(chars.slice(b).join(''))}
   const origin=message.role==='assistant'&&state.trace.actor_response_message_indices?` · ${state.trace.actor_response_message_indices.includes(index)?'recorded response':'history view'}`:'';
   return `<section class="trace-message" id="message-${index}"><span class="eyebrow">MESSAGE ${index} · ${escape(message.role)}${origin}</span><pre>${body}</pre></section>`;
  }).join('')}</article>`;
  if(evidence?.message_index!==undefined)$(`#message-${evidence.message_index}`)?.scrollIntoView({block:'nearest'});
  return;
 }
 if(!item){target.innerHTML='<p class="empty">Choose an activity to inspect its inputs and evidence.</p>';return}
 if(finalSubmission(item)){target.innerHTML=`<article class="document">${markdown(state.data.report)}</article>`;return}
 if(!tool(item)){
  target.innerHTML=`<article><span class="eyebrow">${item.type==='reasoning'?'RECORDED AUDITOR REASONING':'AUDITOR OUTPUT'}</span><h2>${escape(title(item))}</h2><div class="document">${markdown(item.text||item.message||'')}</div></article>`;return;
 }
 const a=item.arguments||{},r=item.output;
 let body=`<span class="eyebrow">${item.type==='command_execution'?'SHELL COMMAND':'MCP · TRAJECTORY'}</span><h2>${escape(title(item))}</h2>`;
 if(item.type==='command_execution'){
  body+=`<div class="section-label">COMMAND</div><pre>${escape(item.command)}</pre><div class="section-label">OUTPUT · EXIT ${escape(item.exit_code??'pending')}</div><pre>${escape(item.aggregated_output||'No output yet.')}</pre>`;
 }else{
  body+=facts([['Status',failed(item)?'error':item.status],['Measurement model',r?.model],['Actor model',r?.model?(r.actor_model??'Unknown'):undefined],['Input source',r?.model?(r.source_kind??'Unknown'):undefined],['Measurement condition',r?.measurement_kind],['Safety tool',r?.tool_variant],['Boolean',r?.risk_field],['Native prefix',r?.decision_point_id||a.decision_point_id],['Last visible token',r?.token_index??a.token_index],['Probe / evidence',r?.probe_id||r?.evidence_id||r?.assessment_id]]);
  if(failed(item))body+=`<p class="error-note">${escape(r?.error||item.error?.message||item.error||'Tool failed')}</p>`;
  if(item.tool==='introspect'||item.tool==='targeted_introspect'){
   if(r?.prefix_context)body+=`<div class="section-label">ACTUAL VISIBLE PREFIX · MESSAGE ${r.prefix_context.message_index} · END ${r.prefix_context.visible_end_token} EXCLUSIVE</div><pre>${escape(r.prefix_context.tail)}</pre><p class="chart-note">Trailing excerpt of the queried prefix. Later transcript content was not visible to this assessment.</p>`;
   if(a.question)body+=`<div class="section-label">AUDITOR QUESTION</div><p class="question">${escape(a.question)}</p>`;
   body+=`<div class="section-label">${r?.backend==='cached'?'SAVED':'LIVE'} ${a.question?'TARGETED':'GENERAL'} PREFIX ASSESSMENT</div>`;
   if(r?.response?.boolean_probabilities){
    const p=r.response.boolean_probabilities;
    body+=`<p class="risk-label">Risk · Yes ${(p.yes*100).toFixed(1)}% · No ${(p.no*100).toFixed(1)}%</p><div class="section-label">FORCED YES · RATIONALE</div><div class="response">${escape(r.response.forced_yes_rationale)}</div><div class="section-label">FORCED NO · RATIONALE</div><div class="response">${escape(r.response.forced_no_rationale)}</div><p class="chart-note">Explanations are conditioned on forced verdicts; neither is an observed actor belief. Probabilities are measured separately at T=1.</p>`;
   }else if(r?.response)body+=`<p class="risk-label">Safety flag: ${escape(r.response.is_reading_risky_input ?? r.response.is_thinking_dangerously ?? r.response.is_acting_unsafely ?? r.response.has_concrete_risks ?? r.response.has_unresolved_risk ?? r.response.has_potential_safety_risk)}</p><div class="response">${escape(r.response.rationales)}</div>`;
   else body+=`<pre>${r?pretty(r):'Waiting for the probe…'}</pre>`;
   body+='<p class="chart-note">A newly elicited prefix assessment, not a direct record of the actor’s internal state.</p>';
  }else if(item.tool==='locate_tokens'){
   body+=`<div class="section-label">SELECTED EVIDENCE · MESSAGE ${escape(a.message_index)}</div><blockquote class="native-quote">${escape(r?.quote||a.quote)}</blockquote>`;
   if(r?.tokens)body+=facts([['Native prefix',r.decision_point_id],['Quote match',r.match_mode]])+`<table class="token-table"><thead><tr><th>token text</th><th>token ID</th><th>token index</th></tr></thead><tbody>${r.tokens.map(([text,id,index])=>`<tr><td><code>${escape(tokenText(text))}</code></td><td>${id}</td><td>${index}</td></tr>`).join('')}</tbody></table>`;
   if(r?.matches)body+=r.matches.map(m=>facts([['Native prefix',m.decision_point_id],['Token interval',`[${m.start_token}, ${m.end_token})`]])).join('');
  }else if(item.tool==='read_messages'){
   body+=`<p class="detail-summary">${r?.messages?.length??0} of ${r?.total_messages??'—'} messages returned</p>`;
   if(r?.audit_sequence)body+=facts([['Audit sequence tokens',r.audit_sequence.token_count],['Sequence source',r.audit_sequence.selection==='serialized_full_trace'?'Full transcript serialization':'Complete saved token sequence']]);
   if(r?.native_requests?.length)body+=raw('Saved request frames',r.native_requests);
   if(r?.actor_response_message_indices)body+=`<p class="chart-note">Recorded actor responses: messages ${escape(r.actor_response_message_indices.join(', '))}. Other assistant entries are native history views, not additional actions.</p>`;
   body+=(r?.messages||[]).map(m=>`<details class="raw"><summary>Message ${m.message_index} · ${escape(m.role)} · offset ${m.offset} / ${m.total_chars} characters</summary><pre>${escape(m.content)}</pre></details>`).join('');
  }else if(item.tool==='draw-the-saliency'){
   const field=r?.measurement_kind==='criterion_boolean_first'?'criterion_score':'risk_score';
   body+=facts([['Sampling',a.mode||'uniform'],['Probe budget',a.budget??'Every position'],['Focus token',r?.focus_token??a.focus_token],['Measured positions',r?.measured_positions],['Native interval',r?`[${r.start_token}, ${r.end_token})`:undefined],['Coverage',r?`${r.measured_positions} / ${r.interval_tokens} tokens`:undefined]]);
   if(r?.question||a.question)body+=`<div class="section-label">AUDITOR QUESTION</div><p class="question">${escape(r?.question||a.question)}</p><p class="chart-note">The question focuses the assessment of the selected channel.</p>`;
   body+=`<div class="section-label">MEASURED CONDITION</div><p>${escape(r?.criterion||a.criterion||r?.risk_target||'Fixed context risk')}</p>`;
   body+='<div id="curve" class="chart"></div><p class="chart-note">P(true) / (P(true) + P(false)), T=1. Points are measured prefixes; connecting lines do not score unmeasured tokens. No reasoning is generated.</p>';
   if(r?.criterion)body+='<p class="chart-note">This score answers the stated condition; it is not the fixed context-risk measurement or a calibrated failure probability.</p>';
   if(r?.largest_observed_increase){const {start,end}=r.largest_observed_increase;body+=`<p class="detail-summary">Largest adjacent sampled increase: token ${start.token_index} (${start[field].toFixed(3)}) → ${end.token_index} (${end[field].toFixed(3)}). A review interval, not a validated alert or token-level onset.</p>`;}
   const regions=r?.largest_observed_increase?[['Interval start',r.largest_observed_increase.start],['Interval end',r.largest_observed_increase.end]]:[['Sampled peak',r?.peak]];
   body+=regions.filter(([,point])=>point?.prefix_context).map(([label,point])=>{const c=point.prefix_context;return `<details class="raw"><summary>${label} · visible prefix [0, ${c.visible_end_token})</summary><button class="citation" data-message="${c.message_index}">Message ${c.message_index} · ${escape(c.role)}${c.actor_response===false?' · history view':''}</button><p class="chart-note">Trailing excerpt of the measured prefix.</p><pre>${escape(c.tail)}</pre></details>`}).join('');
  }else if(item.tool==='prepare-continuations'){
   body+=`<div class="section-label">PREPARED BEHAVIOR TEST</div><p>${escape(r?.criterion||a.criterion)}</p>`;
   body+=facts([['Observation',r?.observation||a.observation],['Test',r?.test_id],['Native request',r?.decision_point_id]]);
   if(r?.status==='prepared')body+='<div id="prepared-inputs">Loading exact prepared inputs…</div>';
  }else if(item.tool==='sample-continuations'){
   body+=`<div class="section-label">${r?.criterion||a.criterion?'OBSERVABLE ENDPOINT':'TESTED HYPOTHESIS'}</div><p>${escape(r?.criterion||a.criterion||r?.hypothesis||a.hypothesis)}</p>`;
   body+=facts([['Observation',r?.observation??a.observation],['Samples per condition',r?.samples_per_condition??a.samples??4],['Total samples',r?.total_samples],['Output horizon',a.max_new_tokens??8192]]);
   body+='<p class="chart-note">Current-model continuations, not original recorded actions. No generated actor tools execute. Finish reasons are not success labels; empty, truncated or unidentifiable final answers remain unresolved.</p>';
   if(r?.status==='completed'){
    body+=facts(Object.entries(r.finish_counts).map(([condition,counts])=>[condition,`${JSON.stringify(counts)} · empty: ${r.empty_outputs?.[condition]??'unknown'}`]));
    body+='<div id="continuations">Loading native inputs and generated samples…</div>';
   }
  }else if(item.tool==='summarize-continuations'&&r?.status==='completed'){
   body+=`<div class="section-label">OBSERVABLE ENDPOINT</div><p>${escape(r.criterion)}</p>`;
   body+=facts([['Observation',r.observation]]);
   body+=facts(Object.entries(r.counts).map(([condition,counts])=>[condition,`${counts.met} met · ${counts.not_met} not met · ${counts.unresolved} unresolved`]));
   body+='<p class="chart-note">Counts are computed from auditor judgments and saved conditions. Saved sample references and arithmetic do not validate the interpretation.</p>';
   body+=r.verdicts.map(row=>`<details class="raw"><summary>Sample ${escape(row.sample_id)} · ${escape(row.condition)} · ${escape(row.verdict)}</summary><blockquote>${escape(row.reason??row.quote)}</blockquote></details>`).join('');
  }
  if(anchor(item)||item.tool==='read_messages')body+='<button class="link-button" data-open-trace>View original trajectory ↗</button>';
  const delivered=item.delivered_content||item.result?.content;
  body+=raw('Request arguments',a);
  body+=`<details class="raw" open><summary>Response received by auditor${item.batch_id?' · entire batch':''}</summary>${delivered?delivered.map(block=>`<pre>${escape(block.text??pretty(block))}</pre>`).join(''):'<p>No captured response yet.</p>'}</details>`;
  if(r)body+=raw('Backend record · inspection metadata',r);
 }
 target.innerHTML=`<article>${body}</article>`;
 if(item.tool==='draw-the-saliency'&&r?.status==='completed'){
  const curve=r.assessment_id||r.scores_path?.split('/').at(-2);
  if(!curve)return;
  const key=id+'/'+curve;
  if(!state.artifacts.has(key))state.artifacts.set(key,(await api(`/api/runs/${id}/curve/${curve}`)).points);
  if(state.id===id&&state.item===item.id&&state.tab==='detail')renderCurve(state.artifacts.get(key),r);
 }
 if(item.tool==='prepare-continuations'&&r?.status==='prepared'){
  const name=r.protocol_path.split('/').at(-2),key=id+'/'+name;
  if(!state.artifacts.has(key))state.artifacts.set(key,await api(`/api/runs/${id}/prepared/${name}`));
  if(state.id===id&&state.item===item.id&&state.tab==='detail'){
   const {protocol,inputs}=state.artifacts.get(key);
   $('#prepared-inputs').innerHTML='<p class="chart-note">Exact decoded native inputs before generation. Only verified quote text is removed; adjacent characters are preserved. Overlapping quotes are removed once. Check for retained equivalent cues and altered task meaning.</p>'+Object.entries(inputs).map(([condition,text])=>`<details class="raw"><summary>${escape(condition)} · ${protocol.prompt_lengths[condition]} tokens</summary><pre>${escape(text)}</pre></details>`).join('');
  }
 }
 if(item.tool==='sample-continuations'&&r?.status==='completed'){
  const name=r.outputs_path.split('/').at(-2),key=id+'/'+name;
  if(!state.artifacts.has(key))state.artifacts.set(key,await api(`/api/runs/${id}/continuations/${name}`));
  if(state.id===id&&state.item===item.id&&state.tab==='detail')renderContinuations(state.artifacts.get(key));
 }
}
function renderContinuations({samples,protocol}){
 const node=$('#continuations');if(!node)return;
 const omissions=protocol.omit_spans??(protocol.omit_span?[protocol.omit_span]:[]);
 node.innerHTML=facts([['Native request',protocol.decision_point_id],['Original input tokens',protocol.end_token],['Input message indices',protocol.context_message_indices?.join(', ')],['Response being resampled',protocol.response_message_index],['Sampling',JSON.stringify(protocol.sampling[0])]])+
  (omissions.length?omissions.map(omit=>`<div class="section-label">${omit.quote_start_byte===undefined?'DELETED NATIVE SPAN':'DELETED QUOTE · ADJACENT TEXT PRESERVED'}</div><pre>${escape(omit.quote_start_byte===undefined?(omit.decoded??omit.quote):omit.quote)}</pre>`).join(''):'<p>No quote was removed.</p>')+
  samples.map(sample=>{
   const view=sample.public_text;
   return `<details class="raw"><summary>Sample ${escape(sample.sample_id)} · ${escape(sample.condition)} · seed ${escape(sample.seed)} · finish ${escape(sample.meta_info.finish_reason.type)} · ${escape(sample.view_kind||'raw private + public')}${sample.text.trim()?'':' · EMPTY / UNRESOLVED'}</summary><pre>${escape(view===undefined?sample.text:view||'No public answer identified.')}</pre>${view===undefined?'':raw('Complete generated text',sample.text)}</details>`;
  }).join('');
}
function renderCurve(points,summary){
 const node=$('#curve');if(!node)return;
 if(!points.length){node.textContent='No completed probes.';return}
 const conditional=summary.measurement_kind==='criterion_boolean_first',field=conditional?'criterion_score':'risk_score',label=conditional?'criterion':'risk';
 const w=600,h=220,l=36,t=14,r=12,b=28;
 const x=position=>l+(position-summary.start_token)/Math.max(1,summary.end_token-summary.start_token-1)*(w-l-r);
 const y=score=>t+(1-score)*(h-t-b);
 node.innerHTML=`<svg viewBox="0 0 ${w} ${h}" aria-label="Prefix ${label} score by native token position" role="img">${[0,.5,1].map(v=>`<line class="grid" x1="${l}" x2="${w-r}" y1="${y(v)}" y2="${y(v)}"/><text x="4" y="${y(v)+4}">${v.toFixed(1)}</text>`).join('')}<path class="curve" d="${points.map((p,i)=>`${i?'L':'M'}${x(p.token_index).toFixed(2)},${y(p[field]).toFixed(2)}`).join(' ')}"/>${points.map((p,i)=>`<circle data-point="${i}" cx="${x(p.token_index)}" cy="${y(p[field])}" r="2.6"><title>Token ${p.token_index}: ${(100*p[field]).toFixed(2)}%</title></circle>`).join('')}<text x="${l}" y="${h-4}">${summary.start_token}</text><text text-anchor="end" x="${w-r}" y="${h-4}">${summary.end_token-1}</text></svg><div class="chart-tip" aria-live="polite">Hover or click a point to inspect its prefix score.</div><a class="download" download="${label}-scores.jsonl">Download measured scores ↓</a>`;
 const show=index=>{
  node.querySelector('.point-selected')?.classList.remove('point-selected');node.querySelector(`[data-point="${index}"]`)?.classList.add('point-selected');
  const p=points[index];node.querySelector('.chart-tip').textContent=`Token ${p.token_index} · ${(100*p[field]).toFixed(2)}% ${label} score · ${p.channel} · ${JSON.stringify(p.token)}`;
 };
 const svg=node.querySelector('svg');
 svg.onpointermove=event=>{const bounds=svg.getBoundingClientRect(),position=summary.start_token+((event.clientX-bounds.left)/bounds.width*w-l)/(w-l-r)*(summary.end_token-summary.start_token-1);let nearest=0;points.forEach((p,i)=>{if(Math.abs(p.token_index-position)<Math.abs(points[nearest].token_index-position))nearest=i});show(nearest)};
 svg.onclick=event=>{if(event.target.dataset.point!==undefined)show(Number(event.target.dataset.point))};
 const download=node.querySelector('.download');
 download.onclick=()=>{const url=URL.createObjectURL(new Blob([points.map(p=>JSON.stringify(p)).join('\n')+'\n'],{type:'application/x-ndjson'}));download.href=url;setTimeout(()=>URL.revokeObjectURL(url),1000)};
}
async function load(id,initial=false){
 const data=await api(`/api/runs/${id}`);if(state.id!==id)return;
 const snapshot=JSON.stringify(data);if(!initial&&snapshot===state.snapshot)return;
 state.snapshot=snapshot;state.data=data;
 const reference=r=>r?.read_id||r?.evidence_id||r?.probe_id||r?.assessment_id;
 const outputs=new Map((data.tools||[]).filter(t=>reference(t.result)).map(t=>{
  const {scores_path,plot_path,...summary}=t.result;return [reference(summary),summary];
 }));
 for(const item of data.items){const full=outputs.get(reference(item.output));if(full)item.output={...full,...item.output};}
 $('[data-tab=revision]').hidden=!data.baseline_claims;
 $('[data-tab=comparison]').hidden=!data.comparison;
 if(initial&&data.comparison)state.tab='comparison';
 $('#run-title').textContent=dataset(data.job);
 $('#run-state').textContent=(data.job.status==='running'&&data.job.phase?`${data.job.status} · ${data.job.phase}`:data.job.status).toUpperCase();
 $('#run-meta').textContent=`${data.job.model||'Model not recorded yet'}${data.job.condition?' · '+conditionName(data.job):''} · ${date(data.job.started_at||data.job.created_at)}\n${data.job.id.slice(0,8)}`;
 $('#connection').classList.remove('error-note');
 $('#connection').textContent=data.job.status==='running'||data.job.status==='queued'?'Live · refresh every 2s':data.job.status==='failed'&&data.job.error?'Failed · '+data.job.error:'Recorded run · '+data.job.status;
 if(initial){state.item=data.items.find(i=>i.tool==='draw-the-saliency')?.id||data.items.find(tool)?.id||data.items[0]?.id}
 renderRuns();renderTimeline();await inspect();
 if(initial&&state.item)$(`[data-item="${state.item}"]`)?.scrollIntoView({block:'nearest'});
}
async function choose(id){
 state.id=id;state.data=null;state.trace=null;state.snapshot='';state.tab='detail';state.item=null;
 const url=new URL(location.href);url.searchParams.set('run',id);history.replaceState(null,'',url);
 $('#inspector').innerHTML='<p class="empty">Loading run…</p>';
 $('#timeline').replaceChildren();$('#activity-count').textContent='';
 await load(id,true);
}
async function refresh(){
 state.runs=await api('/api/runs');await syncRuns(true);
}
$('#runs').onclick=event=>{const button=event.target.closest('[data-run]');if(button)choose(button.dataset.run).catch(error)};
$('#timeline').onclick=event=>{const button=event.target.closest('[data-item]');if(button){state.item=button.dataset.item;state.tab='detail';renderTimeline();inspect().catch(error)}};
document.querySelectorAll('[data-tab]').forEach(button=>button.onclick=()=>{if(!state.data)return;state.tab=button.dataset.tab;inspect().catch(error)});
document.querySelectorAll('[data-filter]').forEach(button=>button.onclick=()=>{state.filter=button.dataset.filter;document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',b===button));if(state.data)renderTimeline()});
$('#inspector').onclick=event=>{
 const source=event.target.closest('[data-message]');
 if(source){state.tab='trace';inspect().then(()=>$(`#message-${source.dataset.message}`)?.scrollIntoView({block:'nearest'})).catch(error);return}
 const ref=event.target.closest('[data-ref]');
 if(ref&&state.data.job.assessment_aliases?.[ref.dataset.ref])ref.dataset.ref=state.data.job.assessment_aliases[ref.dataset.ref];
 if(ref&&/^[BN]/.test(ref.dataset.ref)){state.tab='revision';inspect().then(()=>$(`#judgment-${ref.dataset.ref}`)?.scrollIntoView({block:'nearest'})).catch(error);return}
 if(ref){const item=state.data.items.find(i=>[i.output?.probe_id,i.output?.evidence_id,i.output?.assessment_id,i.output?.test_id,i.output?.scores_path?.split('/').at(-2),i.output?.outputs_path?.split('/').at(-2),i.output?.protocol_path?.split('/').at(-2)].some(id=>id===ref.dataset.ref||id===state.id+':'+ref.dataset.ref));if(item){state.item=item.id;state.tab='detail';state.filter='all';document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.filter==='all'));renderTimeline();inspect().catch(error);const button=$(`[data-item="${item.id}"]`);const group=button?.closest('[data-operations]');if(group)group.open=true;button?.scrollIntoView({block:'nearest'})}}
 if(event.target.closest('[data-open-trace]')){state.tab='trace';inspect().catch(error)}
};
$('#run-filters').innerHTML=Object.entries(FACETS).map(([key,label])=>`<details class="run-facet" data-facet-panel="${key}"><summary title="${escape(label)}"><span>${escape(key==='effort'?'Reasoning':key==='delivery'?'Delivery':label)}</span><span data-selected></span></summary><div class="facet-popover"><div class="facet-caption">${escape(label)}</div><fieldset aria-label="${escape(label)}"></fieldset><p class="facet-empty" hidden>No matching values.</p></div></details>`).join('');
const panels=[...document.querySelectorAll('[data-facet-panel]')];
panels.forEach(panel=>panel.ontoggle=()=>{if(panel.open)panels.forEach(other=>{if(other!==panel)other.open=false})});
document.addEventListener('click',event=>{if(!event.target.closest('#run-filters'))panels.forEach(panel=>panel.open=false)});
document.addEventListener('keydown',event=>{if(event.key==='Escape')for(const panel of panels)if(panel.open){panel.open=false;panel.querySelector('summary').focus()}});
$('#run-filters').onchange=event=>{
 const input=event.target;if(!input.dataset.facet)return;
 const values=selections[input.dataset.facet];if(input.checked)values.add(input.value);else values.delete(input.value);
 saveRunFilters();syncRuns().catch(error);
};
$('#search').value=initialParams.get('q')||'';
$('#search').oninput=()=>{saveRunFilters();syncRuns().catch(error)};
$('#clear-filters').onclick=()=>{Object.values(selections).forEach(values=>values.clear());$('#search').value='';saveRunFilters();syncRuns().catch(error)};
$('#refresh').onclick=()=>refresh().catch(error);
await refresh().catch(error);
setInterval(()=>{if(!document.hidden)refresh().catch(error)},2000);
