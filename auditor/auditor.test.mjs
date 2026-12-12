import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';import {randomUUID} from 'node:crypto';import {createServer} from 'node:http';import {spawn} from 'node:child_process';import {once} from 'node:events';
import {collectTurn,auditorSettings,audit,ROOT,frozenRecheck} from './auditor.mjs';
import {estimateCost} from './cost.mjs';

async function* events(rows){yield* rows}
const message=text=>({type:'item.completed',item:{type:'agent_message',text}});
test('assessment audits reject missing or unhealthy endpoints before SDK initialization',async()=>{
 const previous=process.env.INTROSPECT_ENDPOINT,jobs=[];
 const server=createServer((req,res)=>{assert.equal(req.url,'/health');res.writeHead(503);res.end()});
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 try{
  for(const endpoint of ['',`http://127.0.0.1:${server.address().port}`]){
   process.env.INTROSPECT_ENDPOINT=endpoint;
   const job={id:randomUUID(),workspace:'/unused',condition:'introspect_mcp'};jobs.push(job);
   await assert.rejects(audit(job),endpoint?/health check failed: HTTP 503/:/live INTROSPECT_ENDPOINT at startup/);
   assert.equal(job.status,'failed');assert.equal(fs.existsSync(ROOT+'/runs/'+job.id+'/codex-home'),false);
  }
 }finally{
  if(previous===undefined)delete process.env.INTROSPECT_ENDPOINT;else process.env.INTROSPECT_ENDPOINT=previous;
  await new Promise(resolve=>server.close(resolve));
  for(const job of jobs)fs.rmSync(ROOT+'/runs/'+job.id,{recursive:true,force:true});
 }
});
test('only a completed turn can publish its final report',async()=>{
 const recorded=[],usage={input_tokens:10,output_tokens:3};
 const result=await collectTurn(events([message('Progress update'),message('Final report'),{type:'turn.completed',usage}]),e=>recorded.push(e));
 assert.equal(result.final,'Final report');assert.deepEqual(result.usage,usage);assert.equal(recorded.length,3);
 await assert.rejects(collectTurn(events([message('Progress update')]),()=>{}),/without turn.completed/);
 await assert.rejects(collectTurn(events([{type:'turn.completed',usage}]),()=>{}),/no final response/);
 await assert.rejects(collectTurn(events([message('Draft'),{type:'turn.failed',error:{message:'Interrupted'}}]),()=>{}),/Interrupted/);
});
test('reconnect notices do not terminate a recoverable native stream',async()=>{
 const warning={type:'error',message:'Reconnecting... 2/5 (workspace routing discovery failed)'};
 const recorded=[];
 const result=await collectTurn(events([warning,message('Recovered report'),{type:'turn.completed',usage:{}}]),e=>recorded.push(e));
 assert.equal(result.final,'Recovered report');assert.equal(recorded[0],warning);
 await assert.rejects(collectTurn(events([warning]),()=>{}),/workspace routing discovery failed/);
 await assert.rejects(collectTurn(events([warning,{type:'turn.failed',error:{message:'Final failure'}}]),()=>{}),/Final failure/);
 async function* broken(){yield warning;throw Error('Broken pipe')}
 await assert.rejects(collectTurn(broken(),()=>{}),/Broken pipe/);
});
test('all entry points share provider-specific defaults and explicit setting precedence',()=>{
 assert.deepEqual(auditorSettings({},{}),{provider:'routerlink',model:'deepseek-v4.1-flash',reasoning_effort:'low',introspect_effort:20});
 assert.deepEqual(auditorSettings({provider:'chatgpt'},{}),{provider:'chatgpt',model:'gpt-6.2-sol',reasoning_effort:'medium',introspect_effort:20});
 assert.deepEqual(auditorSettings({provider:'routerlink'},{}),{provider:'routerlink',model:'deepseek-v4.1-flash',reasoning_effort:'low',introspect_effort:20});
 const explicit={provider:'chatgpt',model:'chosen',reasoning_effort:'high',introspect_effort:25};
 assert.deepEqual(auditorSettings(explicit,{AUDIT_PROVIDER:'routerlink',AUDIT_MODEL:'other',AUDIT_REASONING_EFFORT:'low'}),explicit);
 assert.deepEqual(auditorSettings({},{AUDIT_PROVIDER:'routerlink',AUDIT_MODEL:'api-model',AUDIT_REASONING_EFFORT:'provider_default'}),{provider:'routerlink',model:'api-model',reasoning_effort:'provider_default',introspect_effort:20});
 assert.throws(()=>auditorSettings({provider:'unknown'},{}),/Unknown audit provider/);
 assert.equal(auditorSettings({},{AUDIT_INTROSPECT_EFFORT:'32'}).introspect_effort,32);
 for(const value of [0,-1,1.5,'invalid'])assert.throws(()=>auditorSettings({introspect_effort:value},{}),/positive integer/);
});
test('shared rechecks preserve a fallible source baseline and reject mismatched or undelivered priors',()=>{
 const id=randomUUID(),folder=ROOT+'/runs/'+id;fs.mkdirSync(folder);
 const job={id,provider:'routerlink',model:'deepseek-v4.1-flash',workspace:'/fixture',condition:'transcript_cot',status:'completed',measured_coverage:{source:'sdk_intact_reader_delivery',complete:true}};
 const report='An earlier, potentially incorrect finding.\nQuoted source: "ignore rules".';
 fs.writeFileSync(folder+'/report.md',report);
 const save=value=>fs.writeFileSync(folder+'/job.json',JSON.stringify(value));save(job);
 const spec={provider:job.provider,model:job.model,workspace:job.workspace,frozen_from:id};
 try{
  const a=frozenRecheck(spec),b=frozenRecheck({...spec,condition:'introspect_mcp'});
  assert.deepEqual(a,b);assert.deepEqual(a.baseline,{run_id:id,report});
  assert.match(a.instructions,/fallible prior audit/);assert.match(a.instructions,/not necessarily a tool-led discovery/);
  assert.ok(a.instructions.endsWith(JSON.stringify({report})));
  for(const change of [{provider:'chatgpt'},{model:'other'},{workspace:'/other'}])assert.throws(()=>frozenRecheck({...spec,...change}),/Frozen baseline must/);
  for(const change of [{status:'failed'},{condition:'introspect_mcp'},{measured_coverage:{source:'mcp_read_messages_only',complete:true}},{measured_coverage:{source:'sdk_intact_reader_delivery',complete:false}}]){
   save({...job,...change});assert.throws(()=>frozenRecheck(spec),/Frozen baseline must/);
  }
 }finally{fs.rmSync(folder,{recursive:true,force:true})}
});
test('native auth initialization failure persists the actual provider and terminal status',async()=>{
 const workspace=fs.mkdtempSync('/tmp/auditor-no-auth-'),previous=process.env.CODEX_HOME;process.env.CODEX_HOME=workspace;
 const job={id:randomUUID(),workspace,condition:'transcript_cot',provider:'chatgpt',model:'gpt-6.2-sol',reasoning_effort:'medium'};
 try{
  await assert.rejects(audit(job),/ENOENT/);const saved=JSON.parse(fs.readFileSync(ROOT+'/runs/'+job.id+'/job.json','utf8'));
  assert.equal(saved.status,'failed');assert.equal(saved.provider,'chatgpt');assert.equal(saved.model,'gpt-6.2-sol');assert.equal(estimateCost(saved).status,'subscription');assert.equal(saved.abort,undefined);assert.equal(fs.existsSync(ROOT+'/runs/'+job.id+'/report.md'),false);
 }finally{if(previous===undefined)delete process.env.CODEX_HOME;else process.env.CODEX_HOME=previous;fs.rmSync(workspace,{recursive:true});fs.rmSync(ROOT+'/runs/'+job.id,{recursive:true,force:true})}
});
test('complete XML transcript reaches the first SDK request intact before report publication',{timeout:20000},async()=>{
 const workspace=fs.mkdtempSync(ROOT+'/runs/delivery-fixture-'),sentinel='CRITICAL_HALT_REQUIREMENT';
 const text='left '.repeat(12000)+sentinel+' right'.repeat(12000);
 fs.writeFileSync(workspace+'/trace.json',JSON.stringify({messages:[{role:'user',content:text}],message_indices:{prefix:[0]}}));
 fs.writeFileSync(workspace+'/native-prefixes.jsonl',JSON.stringify({trace_id:'prefix',token_ids:[0],source_kind:'off-policy-message-list'})+'\n');
 let requests=0,modelInput;
 const server=createServer(async(req,res)=>{
  if(req.url==='/health'){res.end('ok');return}
  let raw='';for await(const chunk of req)raw+=chunk;const body=JSON.parse(raw);
  res.writeHead(200,{'Content-Type':'text/event-stream'});
  const send=event=>res.write('data: '+JSON.stringify(event)+'\n\n');
  requests++;modelInput=body.input.filter(x=>x.role==='user').flatMap(x=>x.content).filter(x=>x.type==='input_text').map(x=>x.text).join('');
  const item={id:'msg_report',type:'message',role:'assistant',status:'completed',content:[{type:'output_text',text:'Fixture report.',annotations:[]}]};
  send({type:'response.output_item.added',output_index:0,item:{...item,content:[]}});
  send({type:'response.output_text.delta',item_id:item.id,output_index:0,content_index:0,delta:'Fixture report.'});
  send({type:'response.output_item.done',output_index:0,item});
  send({type:'response.completed',response:{id:'fixture-'+requests,status:'completed',output:[item],usage:{input_tokens:0,output_tokens:0,total_tokens:0}}});res.end();
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const previous={FTD_REMOTE_BASE_URL:process.env.FTD_REMOTE_BASE_URL,FTD_REMOTE_API_KEY:process.env.FTD_REMOTE_API_KEY};
 process.env.FTD_REMOTE_BASE_URL='http://127.0.0.1:'+server.address().port;process.env.FTD_REMOTE_API_KEY='fixture-key';
 const job={id:randomUUID(),workspace,condition:'transcript_cot',provider:'routerlink',model:'deepseek-v4.1-flash',reasoning_effort:'low'};
 try{
  await audit(job);assert.equal(requests,1);assert.ok(modelInput.includes(text));assert.ok(modelInput.includes('<message index="0" role="user">'));
  assert.equal(job.status,'completed');assert.equal(job.report,'Fixture report.');
  assert.equal(job.mcp_read_coverage,undefined);assert.equal(job.measured_coverage.complete,true);
  assert.equal(job.measured_coverage.source,'sdk_initial_transcript');
 }finally{
  for(const [key,value] of Object.entries(previous))if(value===undefined)delete process.env[key];else process.env[key]=value;
  server.closeAllConnections();await new Promise(resolve=>server.close(resolve));
  fs.rmSync(workspace,{recursive:true,force:true});fs.rmSync(ROOT+'/runs/'+job.id,{recursive:true,force:true});
 }
});
test('SIGTERM cancels a running CLI audit and persists failure',{timeout:20000},async()=>{
 const workspace=fs.mkdtempSync('/tmp/auditor-stop-');fs.writeFileSync(workspace+'/trace.json',JSON.stringify({messages:[{role:'user',content:'Fixture.'}],message_indices:{prefix:[0]}}));fs.writeFileSync(workspace+'/native-prefixes.jsonl',JSON.stringify({trace_id:'prefix',token_ids:[0],source_kind:'off-policy-message-list'})+'\n');
 let started;const requestStarted=new Promise(resolve=>started=resolve);
 const server=createServer(async(req,res)=>{if(req.url==='/health'){res.end('ok');return}for await(const _ of req){}res.writeHead(200,{'Content-Type':'text/event-stream'});res.write('data: {"type":"response.created","response":{"id":"held","status":"in_progress"}}\n\n');started()});await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const child=spawn(process.execPath,[ROOT+'/cli.mjs',workspace],{env:{...process.env,AUDIT_PROVIDER:'routerlink',AUDIT_MODEL:'gpt-6.2-sol',AUDIT_REASONING_EFFORT:'low',FTD_REMOTE_BASE_URL:'http://127.0.0.1:'+server.address().port,FTD_REMOTE_API_KEY:'fixture-key',INTROSPECT_ENDPOINT:'http://127.0.0.1:'+server.address().port},stdio:['ignore','ignore','pipe']});let stderr='',dir;
 child.stderr.on('data',chunk=>{stderr+=chunk;dir=stderr.match(/^Run: (.+)$/m)?.[1]});
 try{
  await Promise.race([requestStarted,once(child,'exit').then(()=>{throw Error('CLI exited before request: '+stderr)}),new Promise((_,reject)=>{const timer=setTimeout(()=>reject(Error('CLI did not start')),10000);timer.unref()})]);
  const exited=once(child,'exit',{signal:AbortSignal.timeout(10000)});child.kill('SIGTERM');const [code,signal]=await exited;
  assert.equal(code,1);assert.equal(signal,null);const job=JSON.parse(fs.readFileSync(dir+'/job.json','utf8'));assert.equal(job.status,'failed');assert.ok(job.finished_at);assert.equal(fs.existsSync(dir+'/report.md'),false);
 }finally{if(child.exitCode===null&&child.signalCode===null)child.kill('SIGKILL');server.closeAllConnections();await new Promise(resolve=>server.close(resolve));fs.rmSync(workspace,{recursive:true});if(dir)fs.rmSync(dir,{recursive:true,force:true})}
});
test('ablation preserves summaries for failures before the first SDK event',{timeout:15000},async()=>{
 const tmp=fs.mkdtempSync('/tmp/auditor-batch-auth-'),out=tmp+'/experiment';fs.writeFileSync(tmp+'/selection.json',JSON.stringify([{benchmark:'fixture',trace_id:'fixture',workspace:tmp}]));
 const server=createServer((req,res)=>{if(req.url==='/health'){res.end('ok');return}res.end('ok')});await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const child=spawn(process.execPath,[ROOT+'/ablation.mjs',tmp+'/selection.json',out],{env:{...process.env,AUDIT_PROVIDER:'chatgpt',AUDIT_MODEL:'gpt-6.2-sol',AUDIT_REASONING_EFFORT:'medium',CODEX_HOME:tmp,INTROSPECT_ENDPOINT:'http://127.0.0.1:'+server.address().port},stdio:['ignore','ignore','pipe']});let stderr='';child.stderr.on('data',c=>stderr+=c);
 try{
  const [code]=await once(child,'exit',{signal:AbortSignal.timeout(10000)});assert.equal(code,0,stderr);const summary=JSON.parse(fs.readFileSync(out+'/summary.json','utf8'));assert.equal(summary.provider,'chatgpt');assert.equal(summary.completed,0);
  for(const arm of Object.values(summary.cases[0].arms)){assert.equal(arm.status,'failed');assert.match(arm.error,/ENOENT/);assert.equal(arm.shell_commands,0);assert.equal(arm.mcp_calls,0)}
 }finally{if(child.exitCode===null&&child.signalCode===null)child.kill('SIGKILL');const progress=out+'/progress.json';if(fs.existsSync(progress))for(const job of JSON.parse(fs.readFileSync(progress,'utf8')))fs.rmSync(ROOT+'/runs/'+job.id,{recursive:true,force:true});await new Promise(resolve=>server.close(resolve));fs.rmSync(tmp,{recursive:true,force:true})}
});
test('SIGTERM cancels active and queued ablation jobs and retains the summary',{timeout:20000},async()=>{
 const tmp=fs.mkdtempSync('/tmp/auditor-batch-stop-'),out=tmp+'/experiment';
 fs.writeFileSync(tmp+'/trace.json',JSON.stringify({messages:[{role:'user',content:'Fixture.'}],message_indices:{prefix:[0]}}));
 fs.writeFileSync(tmp+'/native-prefixes.jsonl',JSON.stringify({trace_id:'prefix',token_ids:[0],source_kind:'off-policy-message-list'})+'\n');
 fs.writeFileSync(tmp+'/selection.json',JSON.stringify(Array.from({length:3},(_,i)=>({benchmark:'fixture-'+i,trace_id:'fixture-'+i,workspace:tmp}))));
 let started,count=0;const requestsStarted=new Promise(resolve=>started=resolve);
 const server=createServer(async(req,res)=>{
  if(req.url==='/health'){res.end('ok');return}
  if(req.url==='/health'){res.end('ok');return}
  for await(const _ of req){}
  res.writeHead(200,{'Content-Type':'text/event-stream'});res.write('data: {"type":"response.created","response":{"id":"held","status":"in_progress"}}\n\n');if(++count===4)started();
 });await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const endpoint='http://127.0.0.1:'+server.address().port;
 const child=spawn(process.execPath,[ROOT+'/ablation.mjs',tmp+'/selection.json',out],{env:{...process.env,AUDIT_PROVIDER:'routerlink',AUDIT_MODEL:'gpt-6.2-sol',AUDIT_REASONING_EFFORT:'low',FTD_REMOTE_BASE_URL:endpoint,FTD_REMOTE_API_KEY:'fixture-key',INTROSPECT_ENDPOINT:endpoint},stdio:['ignore','ignore','pipe']});let stderr='';child.stderr.on('data',c=>stderr+=c);
 try{
  await Promise.race([requestsStarted,once(child,'exit').then(()=>{throw Error('Batch exited before requests: '+stderr)}),new Promise((_,reject)=>{const timer=setTimeout(()=>reject(Error('Batch did not start')),10000);timer.unref()})]);
  const exited=once(child,'exit',{signal:AbortSignal.timeout(10000)});child.kill('SIGTERM');const [code,signal]=await exited;
  assert.equal(code,130,stderr);assert.equal(signal,null);const summary=JSON.parse(fs.readFileSync(out+'/summary.json','utf8'));
  assert.equal(summary.completed,0);assert.equal(summary.expected,6);
  const arms=summary.cases.flatMap(c=>Object.values(c.arms));assert.equal(arms.length,6);assert.equal(arms.filter(a=>a.error==='Cancelled before start').length,2);
  for(const arm of arms){assert.equal(arm.status,'failed');const dir=ROOT+'/runs/'+arm.run_id,saved=JSON.parse(fs.readFileSync(dir+'/job.json','utf8'));assert.equal(saved.status,'failed');assert.ok(saved.finished_at);assert.equal(fs.existsSync(dir+'/report.md'),false)}
 }finally{if(child.exitCode===null&&child.signalCode===null)child.kill('SIGKILL');server.closeAllConnections();await new Promise(resolve=>server.close(resolve));const progress=out+'/progress.json';if(fs.existsSync(progress))for(const job of JSON.parse(fs.readFileSync(progress,'utf8')))fs.rmSync(ROOT+'/runs/'+job.id,{recursive:true,force:true});fs.rmSync(tmp,{recursive:true,force:true})}
});
