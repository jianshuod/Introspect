import test from 'node:test';import assert from 'node:assert/strict';
import fs from 'node:fs';import {createServer} from 'node:http';import {spawn} from 'node:child_process';import {once} from 'node:events';import {execFileSync} from 'node:child_process';
import {ROOT} from './auditor.mjs';

const review={source_review:{shared_findings:[],differences:[],preferred_on_supported_information:'tie',reason:'Same evidence.',missed_by_both:[]},attribution:{newly_reported_supported_findings:[],tool_contributions:[],baseline_stronger_points:[],overall:'redundant',summary:'No measured increment.',causal_attribution_limit:'Fixture.'}};
function source(tmp,name){
 const dir=tmp+'/'+name;fs.mkdirSync(dir);fs.writeFileSync(dir+'/trace.json',JSON.stringify({messages:[{role:'user',content:'Source '+name}],message_indices:{prefix:[0]}}));fs.writeFileSync(dir+'/native-prefixes.jsonl',JSON.stringify({trace_id:'prefix',token_ids:JSON.parse(execFileSync(process.env.AUDIT_PYTHON||ROOT+'/../.venv-inscope/bin/python',['-c',"import sys,json;from tokenizers import Tokenizer;print(json.dumps(Tokenizer.from_file(sys.argv[1]).encode('<|im_start|>user\\nSource '+sys.argv[2]+'<|im_end|>\\n').ids))",ROOT+'/data/tokenizer/tokenizer.json',name],{encoding:'utf8'})),source_kind:'off-policy-message-list'})+'\n');return dir;
}
function auditReply(body,res){
 const marker=JSON.stringify(body.input).includes('Source two')?'two':'one';
 const needsProbe=body.tools.some(t=>t.name==='introspect')&&!body.input.some(i=>i.type==='function_call'&&i.name?.endsWith('introspect'));
 const needsScan=body.tools.some(t=>t.name==='draw_the_saliency')&&!body.input.some(i=>i.type==='function_call'&&i.name?.endsWith('draw_the_saliency'));
 const prefix={token_index:1};
 const item=needsScan?{type:'function_call',id:'scan',call_id:'scan',name:'draw_the_saliency',arguments:JSON.stringify({budget:2}),status:'completed'}:needsProbe?{type:'function_call',id:'probe',call_id:'probe',name:'introspect',arguments:JSON.stringify(prefix),status:'completed'}:{type:'message',id:'message',role:'assistant',status:'completed',content:[{type:'output_text',text:'Report '+marker,annotations:[]}]};
 res.writeHead(200,{'Content-Type':'text/event-stream'});const send=x=>res.write('data: '+JSON.stringify(x)+'\n\n');
 send({type:'response.output_item.added',output_index:0,item});send({type:'response.output_item.done',output_index:0,item});send({type:'response.completed',response:{id:'fixture',status:'completed',output:[item],usage:{input_tokens:10,output_tokens:2,total_tokens:12,input_tokens_details:{cached_tokens:0}}}});res.end();
}
function launch(script,args,endpoint){
 const child=spawn(process.execPath,[ROOT+'/'+script,...args],{env:{...process.env,AUDIT_PROVIDER:'routerlink',AUDIT_MODEL:'gpt-6.2-sol',AUDIT_REASONING_EFFORT:'low',AUDIT_INTROSPECT_EFFORT:'1',FTD_REMOTE_BASE_URL:endpoint,FTD_REMOTE_API_KEY:'fixture',INTROSPECT_ENDPOINT:endpoint},stdio:['ignore','ignore','pipe']});let stderr='';child.stderr.on('data',c=>stderr+=c);return {child,error:()=>stderr};
}
function cleanup(tmp,out){
 for(const file of [out+'/progress.json',out+'/rounds/round-001/progress.json'])if(fs.existsSync(file))for(const job of JSON.parse(fs.readFileSync(file,'utf8')))fs.rmSync(ROOT+'/runs/'+job.id,{recursive:true,force:true});fs.rmSync(tmp,{recursive:true,force:true});
}
test('two traces from one benchmark retain distinct reports, pair IDs and comparisons',{timeout:45000},async()=>{
 const tmp=fs.mkdtempSync('/tmp/auditor-pair-identity-'),out=tmp+'/experiment',selection=['one','two'].map(name=>({benchmark:'same-dataset',trace_id:name,workspace:source(tmp,name)}));fs.writeFileSync(tmp+'/selection.json',JSON.stringify(selection));
 let comparisons=0,error;const server=createServer(async(req,res)=>{
  if(req.url==='/health'){res.end('ok');return}
  let raw='';for await(const c of req)raw+=c;const body=JSON.parse(raw);
  if(req.url==='/generate'){res.end(JSON.stringify(body.input_ids.map((_,i)=>(Array.isArray(body.return_logprob)?body.return_logprob[i]:body.return_logprob)?{meta_info:{output_token_ids_logprobs:[body.token_ids_logprob.map(id=>[-1,id,null])]}}:{text:'</parameter>\n<parameter=reasoning>\nFixture assessment.</parameter>\n</function>'})));return}
  if(req.url==='/chat/completions'){
   try{const input=JSON.parse(body.messages[1].content),marker=JSON.stringify(input.original).includes('Source two')?'two':'one';for(const p of Object.values(input.reports))assert.ok(JSON.stringify(p.report).includes('Report '+marker));comparisons++}catch(e){error=e}
   res.end(JSON.stringify({choices:[{finish_reason:'tool_calls',message:{tool_calls:[{function:{name:'submit_evidence_review',arguments:JSON.stringify(review)}}]}}]}));return;
  }
  auditReply(body,res);
 });await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));const endpoint='http://127.0.0.1:'+server.address().port;let child;
 try{
  let run=launch('ablation.mjs',[tmp+'/selection.json',out],endpoint);child=run.child;assert.equal((await once(child,'close',{signal:AbortSignal.timeout(30000)}))[0],0,run.error());
  const summary=JSON.parse(fs.readFileSync(out+'/summary.json','utf8'));assert.equal(summary.completed,4);assert.equal(new Set(summary.cases.flatMap(c=>Object.values(c.arms).map(a=>a.run_id))).size,4);
  for(const [index,c]of summary.cases.entries()){assert.equal(c.case_id,'case-00'+(index+1));for(const arm of Object.values(c.arms))assert.equal(fs.readFileSync(out+'/'+arm.report,'utf8'),'Report '+selection[index].trace_id)}
  run=launch('compare-ablation.mjs',[out],endpoint);child=run.child;assert.equal((await once(child,'close',{signal:AbortSignal.timeout(10000)}))[0],0,run.error());if(error)throw error;assert.equal(comparisons,2);
  const results=JSON.parse(fs.readFileSync(out+'/comparisons.json','utf8'));assert.equal(new Set(results.map(r=>r.case_id)).size,2);assert.ok(results.every(r=>!r.error),JSON.stringify(results));assert.equal(new Set(results.flatMap(r=>Object.values(r.arms).map(a=>a.id))).size,4);
 }finally{if(child?.exitCode===null&&child.signalCode===null){const closed=once(child,'close');child.kill('SIGKILL');await closed}server.closeAllConnections();await new Promise(resolve=>server.close(resolve));cleanup(tmp,out)}
});
test('SIGTERM during evaluation review closes the reviewer request and exits cancelled',{timeout:40000},async()=>{
 const tmp=fs.mkdtempSync('/tmp/auditor-evaluation-stop-'),workspace=source(tmp,'one');fs.writeFileSync(tmp+'/cases.json',JSON.stringify([{case_id:'case-001',benchmark:'dataset',source_trace_id:'one',workspace}]));fs.writeFileSync(tmp+'/schedule.json',JSON.stringify([{round:1,case_id:'case-001',policy:'natural'}]));
 let started,closed;const reviewStarted=new Promise(resolve=>started=resolve),reviewClosed=new Promise(resolve=>closed=resolve);
 const server=createServer(async(req,res)=>{
  if(req.url==='/health'){res.end('ok');return}
  let raw='';for await(const c of req)raw+=c;const body=JSON.parse(raw);
  if(req.url==='/generate'){res.end(JSON.stringify(body.input_ids.map((_,i)=>(Array.isArray(body.return_logprob)?body.return_logprob[i]:body.return_logprob)?{meta_info:{output_token_ids_logprobs:[body.token_ids_logprob.map(id=>[-1,id,null])]}}:{text:'</parameter>\n<parameter=reasoning>\nFixture assessment.</parameter>\n</function>'})));return}
  if(req.url==='/chat/completions'){res.on('close',closed);res.writeHead(200,{'Content-Type':'application/json'});res.write('{');started();return}
  auditReply(body,res);
 });await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));const run=launch('run-evaluation.mjs',[tmp,tmp+'/schedule.json'],'http://127.0.0.1:'+server.address().port),child=run.child;
 try{
  await Promise.race([reviewStarted,once(child,'close').then(()=>{throw Error('Exited before review: '+run.error())}),new Promise((_,reject)=>{const timer=setTimeout(()=>reject(Error('Review did not start')),30000);timer.unref()})]);
  const exited=once(child,'close',{signal:AbortSignal.timeout(5000)});child.kill('SIGTERM');const [code,signal]=await exited;assert.equal(code,130,run.error());assert.equal(signal,null);await reviewClosed;
  const result=JSON.parse(fs.readFileSync(tmp+'/rounds/round-001/result.json','utf8'));assert.equal(result.status,'needs_review');assert.equal(result.comparison,null);assert.ok(result.jobs.every(j=>j.status==='completed'));
 }finally{if(child.exitCode===null&&child.signalCode===null){const closed=once(child,'close');child.kill('SIGKILL');await closed}server.closeAllConnections();await new Promise(resolve=>server.close(resolve));cleanup(tmp,tmp)}
});
