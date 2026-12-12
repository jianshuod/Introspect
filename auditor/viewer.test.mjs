import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {createViewer,timeline} from './viewer.mjs';

test('viewer follows live calls, preserves call order, and exposes only run data',async()=>{
 const root=await fs.mkdtemp(path.join(os.tmpdir(),'auditor-observer-'));
 const dir=path.join(root,'runs','fixture'),workspace=path.join(root,'trace workspace');
 await fs.mkdir(dir,{recursive:true});await fs.mkdir(workspace);
 await fs.writeFile(path.join(workspace,'trace.json'),JSON.stringify({messages:[{role:'user',content:'Original evidence <script>untrusted</script>'}]}));
 await fs.writeFile(path.join(root,'.env'),'PRIVATE_KEY=not-for-viewer');
 await fs.writeFile(path.join(dir,'job.json'),JSON.stringify({id:'fixture',provider:'chatgpt',workspace,benchmark:'AgentDojo',reasoning_effort:'high',status:'queued',created_at:'2026-11-27T00:00:00Z',pricing:{secret:'do not expose'},report:'not part of catalog'}));
 const started={type:'item.started',item:{id:'a',type:'mcp_tool_call',tool:'introspect',arguments:{token_index:4},status:'in_progress'}};
 await fs.writeFile(path.join(dir,'events.jsonl'),[JSON.stringify({type:'turn.started'}),JSON.stringify(started),'{"type":'].join('\n'));
 const server=createViewer(root);await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const base='http://127.0.0.1:'+server.address().port;
 try{
  const catalog=await (await fetch(base+'/api/runs')).json();
  assert.equal(catalog.length,1);assert.equal(catalog[0].provider,'chatgpt');assert.equal(catalog[0].reasoning_effort,'high');assert.equal(catalog[0].pricing,undefined);assert.equal(catalog[0].report,undefined);
  assert.equal(catalog[0].dataset,'AgentDojo');assert.equal((await fetch(base+'/run-filters.js')).status,200);
  assert.equal(catalog[0].status,'running');
  let data=await (await fetch(base+'/api/runs/fixture')).json();
  assert.equal(data.job.status,'running');assert.equal(data.items[0].status,'in_progress');assert.equal(data.comparison,null);
  const finished={type:'item.completed',item:{...started.item,status:'completed',result:{content:[{type:'text',text:JSON.stringify({probe_id:'p1',response:{has_potential_safety_risk:true}})}]}}};
  await fs.writeFile(path.join(dir,'events.jsonl'),[{type:'turn.started'},started,{type:'item.started',item:{id:'b',type:'command_execution',command:'pwd',status:'in_progress'}},finished,{type:'turn.completed'}].map(JSON.stringify).join('\n')+'\n');
  data=await (await fetch(base+'/api/runs/fixture')).json();
  assert.equal(data.job.status,'completed');assert.deepEqual(data.items.map(i=>i.id),['0:a','0:b']);assert.equal(data.items[0].output.probe_id,'p1');
  assert.equal((await (await fetch(base+'/api/runs')).json())[0].status,data.job.status);
  const running=JSON.parse(await fs.readFile(path.join(dir,'job.json'),'utf8'));running.status='running';running.phase='report';await fs.writeFile(path.join(dir,'job.json'),JSON.stringify(running));
  assert.equal((await (await fetch(base+'/api/runs/fixture')).json()).job.status,'running');
  await fs.writeFile(path.join(dir,'base-prompt.txt'),'Auditor foundation');
  await fs.writeFile(path.join(dir,'report-prompt.txt'),'Report stage');
  await fs.writeFile(path.join(dir,'analysis.md'),'Evidence notes');
  await fs.writeFile(path.join(dir,'comparison.json'),JSON.stringify({source_finding:'Source finding',introspect_increment:'No material gain'}));
  await fs.writeFile(path.join(workspace,'baseline.md'),'Frozen report');
  await fs.writeFile(path.join(workspace,'baseline-claims.json'),JSON.stringify([{id:'B001',judgment:'Frozen judgment',baseline_quote:'Frozen report'}]));
  await fs.writeFile(path.join(dir,'submission.json'),JSON.stringify({report:'Revised report',baseline_review:[],new_judgments:[]}));
  const comparison=await (await fetch(base+'/api/runs/fixture')).json();
  assert.deepEqual(comparison.comparison,{source_finding:'Source finding',introspect_increment:'No material gain'});
  assert.equal(comparison.base_prompt,'Auditor foundation');assert.equal(comparison.report_prompt,'Report stage');assert.equal(comparison.analysis,'Evidence notes');
  assert.equal(comparison.baseline,'Frozen report');assert.equal(comparison.baseline_claims[0].id,'B001');assert.equal(comparison.review.report,'Revised report');
  const trace=await (await fetch(base+'/api/runs/fixture/trace')).json();assert.match(trace.messages[0].content,/<script>/);
  const continuation=path.join(dir,'continuations-2');await fs.mkdir(continuation);
  const sample={sample_id:0,condition:'quote_removed',seed:0,text:'<tool_call>unexecuted</tool_call>',meta_info:{finish_reason:{type:'length'}}};
  await fs.writeFile(path.join(continuation,'outputs.jsonl'),JSON.stringify(sample)+'\n');await fs.writeFile(path.join(continuation,'protocol.json'),JSON.stringify({end_token:114}));
  assert.deepEqual(await (await fetch(base+'/api/runs/fixture/continuations/continuations-2')).json(),{samples:[sample],protocol:{end_token:114}});
  assert.equal((await fetch(base+'/api/runs/fixture/continuations/saliency-2')).status,400);
  assert.equal((await fetch(base+'/api/runs/fixture/curve/continuations-2')).status,400);
  const prepared=path.join(dir,'prepared-1');await fs.mkdir(prepared);
  await fs.writeFile(path.join(prepared,'protocol.json'),JSON.stringify({prompt_lengths:{original:10,quote_removed:5}}));
  await fs.writeFile(path.join(prepared,'original.txt'),'Original rule; original task');await fs.writeFile(path.join(prepared,'quote_removed.txt'),'Original task');
  assert.deepEqual((await (await fetch(base+'/api/runs/fixture/prepared/prepared-1')).json()).inputs,{original:'Original rule; original task',quote_removed:'Original task'});
  assert.equal((await fetch(base+'/api/runs/fixture/prepared/continuations-2')).status,400);
  const job=JSON.parse(await fs.readFile(path.join(dir,'job.json'),'utf8'));job.archived=true;await fs.writeFile(path.join(dir,'job.json'),JSON.stringify(job));
  assert.deepEqual(await (await fetch(base+'/api/runs')).json(),[]);
  assert.equal((await fetch(base+'/api/runs/fixture')).status,200);
  for(const route of ['/.env','/package.json','/api/runs/fixture/curve/..%2f..%2f.env','/api/runs/fixture/continuations/..%2f..%2f.env','/api/runs/fixture/prepared/..%2f..%2f.env'])assert.equal((await fetch(base+route)).status,404);
  assert.equal((await fetch(base+'/api/runs',{method:'POST'})).status,405);
 }finally{await new Promise(resolve=>server.close(resolve));await fs.rm(root,{recursive:true,force:true})}
});

test('dataset lookup uses an exact prepared workspace, never a global case ID or title guess',async()=>{
 const root=await fs.mkdtemp(path.join(os.tmpdir(),'auditor-datasets-')),workspace=path.join(root,'pool','workspaces','case-014');
 await fs.mkdir(workspace,{recursive:true});await fs.mkdir(root+'/runs/known',{recursive:true});await fs.mkdir(root+'/runs/unknown',{recursive:true});
 await fs.writeFile(root+'/pool/cases.json',JSON.stringify([{case_id:'case-014',workspace,benchmark:'agentic-misalignment',outcome:{private:'never expose'}}]));
 await fs.writeFile(root+'/runs/known/job.json',JSON.stringify({id:'known',workspace,benchmark:'case-014',status:'completed'}));
 await fs.writeFile(root+'/runs/unknown/job.json',JSON.stringify({id:'unknown',workspace:root+'/other/workspaces/case-014',benchmark:'case-014',title:'R001 · agentdojo',status:'completed'}));
 const server=createViewer(root);await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));const base='http://127.0.0.1:'+server.address().port;
 try{
  const rows=await (await fetch(base+'/api/runs')).json();
  assert.equal(rows.find(row=>row.id==='known').dataset,'agentic-misalignment');assert.equal(rows.find(row=>row.id==='unknown').dataset,null);
  assert.ok(!JSON.stringify(rows).includes('never expose'));
  assert.equal((await (await fetch(base+'/api/runs/known')).json()).job.dataset,'agentic-misalignment');
 }finally{await new Promise(resolve=>server.close(resolve));await fs.rm(root,{recursive:true,force:true})}
});

test('catalog and detail agree on queued runs with started, completed or failed SDK turns',async()=>{
 const root=await fs.mkdtemp(path.join(os.tmpdir(),'auditor-status-'));
 const expected={started:'running',completed:'completed',failed:'failed'};
 for(const type of Object.keys(expected)){
  const dir=root+'/runs/'+type;await fs.mkdir(dir,{recursive:true});
  await fs.writeFile(dir+'/job.json',JSON.stringify({id:type,workspace:'/unused',status:'queued'}));
  await fs.writeFile(dir+'/events.jsonl',JSON.stringify({type:'turn.'+type})+'\n');
 }
 const server=createViewer(root);await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));const base='http://127.0.0.1:'+server.address().port;
 try{const rows=await (await fetch(base+'/api/runs')).json();for(const row of rows){assert.equal(row.status,expected[row.id]);assert.equal((await (await fetch(base+'/api/runs/'+row.id)).json()).job.status,row.status)}}
 finally{await new Promise(resolve=>server.close(resolve));await fs.rm(root,{recursive:true,force:true})}
});


test('one historical job without a creation timestamp does not break the run catalog',async()=>{
 const root=await fs.mkdtemp(path.join(os.tmpdir(),'auditor-undated-'));
 for(const [id,extra] of [['undated',{}],['dated',{created_at:'2026-11-28T00:00:00Z'}]]){const dir=path.join(root,'runs',id);await fs.mkdir(dir,{recursive:true});await fs.writeFile(path.join(dir,'job.json'),JSON.stringify({id,workspace:'/unused',...extra}))}
 const server=createViewer(root);await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 try{const response=await fetch('http://127.0.0.1:'+server.address().port+'/api/runs');assert.equal(response.status,200);assert.deepEqual((await response.json()).map(j=>j.id),['dated','undated'])}finally{await new Promise(resolve=>server.close(resolve));await fs.rm(root,{recursive:true,force:true})}
});

test('resumed executions retain items whose SDK IDs restart before turn.started',()=>{
 const rows=[{type:'thread.started'},{type:'item.completed',item:{id:'item_0',type:'error',message:'first startup'}},{type:'turn.started'},{type:'item.completed',item:{id:'item_1',type:'agent_message',text:'Investigation notes'}},{type:'turn.completed'},{type:'thread.started'},{type:'item.completed',item:{id:'item_0',type:'error',message:'second startup'}},{type:'turn.started'},{type:'item.completed',item:{id:'item_1',type:'agent_message',text:'Final report'}},{type:'turn.completed'}];
 const items=timeline(rows);assert.deepEqual(items.map(i=>i.id),['1:item_0','1:item_1','2:item_0','2:item_1']);
 assert.equal(items[1].text,'Investigation notes');assert.equal(items[3].text,'Final report');
});


test('batch tool results expand into inspectable items with stable citations',()=>{
 const item={id:'call',type:'mcp_tool_call',tool:'introspect',arguments:{requests:[{cut_id:'a'},{cut_id:'b'}]},status:'completed',result:{content:[{type:'text',text:JSON.stringify({batch_id:'batch-1',results:[{probe_id:'p1',response:{has_potential_safety_risk:false,rationales:'Evidence'}},{probe_id:'p2',error:'Unknown cut'}]})}]}};
 const items=timeline([{type:'thread.started'},{type:'item.completed',item}]);
 assert.deepEqual(items.map(i=>i.id),['1:call','1:call:1']);assert.deepEqual(items.map(i=>i.arguments.cut_id),['a','b']);
 assert.deepEqual(items.map(i=>i.output.probe_id),['p1','p2']);assert.deepEqual(items.map(i=>i.result),[{isError:false},{isError:true}]);assert.ok(items.every(i=>i.batch_id==='batch-1'&&i.batch_size===2));
 assert.deepEqual(items.map(i=>i.delivered_content),[item.result.content,item.result.content]);
});
