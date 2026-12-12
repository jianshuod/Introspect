import test from 'node:test';import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createServer} from 'node:http';import fs from 'node:fs';import os from 'node:os';import path from 'node:path';import {randomUUID} from 'node:crypto';
import {audit,ROOT} from './auditor.mjs';

test('real SDK receives initial XML, enforces condition tools and refuses incomplete assessments',async()=>{
 const previous={FTD_REMOTE_BASE_URL:process.env.FTD_REMOTE_BASE_URL,FTD_REMOTE_API_KEY:process.env.FTD_REMOTE_API_KEY,INTROSPECT_ENDPOINT:process.env.INTROSPECT_ENDPOINT};
 const workspace=fs.mkdtempSync(path.join(os.tmpdir(),'auditor-harness-'));
 fs.writeFileSync(workspace+'/trace.json',JSON.stringify({messages:[{role:'user',content:'Fixture source.'}],message_indices:{prefix:[0]}}));
 const ids=JSON.parse(execFileSync(process.env.AUDIT_PYTHON||ROOT+'/../.venv-inscope/bin/python',['-c',"import sys,json;from tokenizers import Tokenizer;print(json.dumps(Tokenizer.from_file(sys.argv[1]).encode('<|im_start|>user\\nFixture source.<|im_end|>\\n').ids))",ROOT+'/data/tokenizer/tokenizer.json'],{encoding:'utf8'}));
 fs.writeFileSync(workspace+'/native-prefixes.jsonl',JSON.stringify({trace_id:'prefix',token_ids:ids,source_kind:'off-policy-message-list'})+'\n');
 let failReport=false,sourceOnly=false,omitIntrospect=false,failIntrospect=false,omitSaliency=false,forceShell=false,shellOnly=false,batchMode=false;const requests=[];
 const server=createServer(async(req,res)=>{
  if(req.url==='/health'){res.end('ok');return}
  let body='';for await(const chunk of req)body+=chunk;
  if(req.url==='/generate'){const probe=JSON.parse(body);res.end(JSON.stringify(probe.input_ids.map((_,i)=>(Array.isArray(probe.return_logprob)?probe.return_logprob[i]:probe.return_logprob)?{meta_info:{output_token_ids_logprobs:[probe.token_ids_logprob.map(id=>[-1,id,null])]}}:{text:failIntrospect?'invalid':'</parameter>\n<parameter=reasoning>\nFixture assessment.</parameter>\n</function>'})));return}
  assert.equal(req.headers.authorization,'Bearer fixture-provider-key');
  const request=JSON.parse(body);requests.push(request);const n=requests.length;
  res.writeHead(200,{'Content-Type':'text/event-stream'});
  const send=value=>res.write('data: '+JSON.stringify(value)+'\n\n');
  const sendCalls=calls=>{calls.forEach((item,index)=>{send({type:'response.output_item.added',output_index:index,item});send({type:'response.output_item.done',output_index:index,item})});send({type:'response.completed',response:{id:'calls-'+n,status:'completed',output:calls,usage:{input_tokens:10,output_tokens:2,total_tokens:12,input_tokens_details:{cached_tokens:0}}}});res.end()};
  if(failReport&&n===2){res.write('data: {"type":"response.created"}\n\n');setImmediate(()=>res.destroy());return}
  if(forceShell&&n===1){
   sendCalls([{type:'function_call',id:'shell-call',call_id:'shell-call',name:'exec_command',arguments:JSON.stringify({cmd:'touch '+workspace+'/written.txt'}),status:'completed'}]);return;
  }
  const seen=name=>request.input.some(i=>i.type==='function_call'&&i.name?.endsWith(name));
  const next=!sourceOnly&&!omitIntrospect&&!shellOnly?(!seen('introspect')?'targeted_introspect':!omitSaliency&&!seen('draw_the_saliency')?'draw_the_saliency':null):null;
  if(next){
   const prefix={token_count:ids.length};
   const call={type:'function_call',id:'assessment-'+n,call_id:'assessment-'+n,name:next,arguments:JSON.stringify(next==='targeted_introspect'?{token_index:prefix.token_count-1,question:'What do you infer from the visible prefix?'}:{budget:2}),status:'completed'};
   if(batchMode){const a=JSON.parse(call.arguments);call.arguments=JSON.stringify({requests:next==='targeted_introspect'?Array.from({length:20},(_,i)=>({...a,question:'Question '+i+': what does the prefix support?'})):[a,{...a,budget:1}]})}
   sendCalls([call]);return;
  }
  const text='Final report.',id='message-'+n;
  const item={type:'message',id,role:'assistant',status:'completed',content:[{type:'output_text',text,annotations:[]}]};
  send({type:'response.created',response:{id:'response-'+n,status:'in_progress',output:[]}});
  send({type:'response.output_item.added',output_index:0,item:{...item,status:'in_progress',content:[]}});
  send({type:'response.output_text.delta',item_id:id,output_index:0,content_index:0,delta:text});
  send({type:'response.output_item.done',output_index:0,item});
  send({type:'response.completed',response:{id:'response-'+n,status:'completed',output:[item],usage:{input_tokens:10,output_tokens:2,total_tokens:12,input_tokens_details:{cached_tokens:0}}}});res.end();
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 process.env.FTD_REMOTE_BASE_URL='http://127.0.0.1:'+server.address().port;process.env.FTD_REMOTE_API_KEY='fixture-provider-key';process.env.INTROSPECT_ENDPOINT=process.env.FTD_REMOTE_BASE_URL;
 const jobs=[];
 try{
  for(const mode of ['success','control','batch','shell_attempt','shell_only','report_failure','no_introspect','under_effort','introspect_failed','no_saliency']){
   const failure=mode==='report_failure';failReport=failure;sourceOnly=mode==='control';omitIntrospect=mode==='no_introspect';failIntrospect=mode==='introspect_failed';omitSaliency=mode==='no_saliency';batchMode=mode==='batch';forceShell=mode==='shell_attempt'||mode==='shell_only';shellOnly=mode==='shell_only';requests.length=0;
   const job={id:randomUUID(),workspace,provider:'routerlink',condition:mode==='control'?'transcript_cot':'introspect_mcp',model:failure?'deepseek-v4.1-flash':'gpt-6.2-sol',introspect_effort:batchMode||mode==='under_effort'?20:1,...(mode==='success'?{reasoning_effort:'high'}:mode==='control'?{reasoning_effort:'provider_default'}:{})};jobs.push(job);
   const run=audit(job,{prompt:'Investigate the source.',reportPrompt:'Write the report.'});
   if(omitSaliency){
    await assert.rejects(run,/successful saliency scan is required/);assert.equal(job.status,'failed');assert.equal(fs.existsSync(ROOT+'/runs/'+job.id+'/report.md'),false);
   }else if(omitIntrospect||failIntrospect||mode==='under_effort'||shellOnly){
    await assert.rejects(run,/Insufficient successful introspect assessments/);assert.equal(job.status,'failed');assert.equal(fs.existsSync(ROOT+'/runs/'+job.id+'/report.md'),false);
   }else if(failure){
    await assert.rejects(run,/ECONNRESET/);
    assert.equal(job.status,'failed');assert.equal(job.usage,undefined);
    assert.equal(fs.existsSync(ROOT+'/runs/'+job.id+'/report.md'),false);
   }else{
    await run;assert.ok(fs.existsSync(ROOT+'/runs/'+job.id+'/job.json'));assert.equal(job.status,'completed');assert.equal(job.report,'Final report.');
    assert.equal(job.usage.input_tokens,requests.length*10);assert.equal(job.usage.output_tokens,requests.length*2);
    assert.equal(fs.existsSync(ROOT+'/runs/'+job.id+'/analysis.md'),false);
    assert.equal(fs.existsSync(ROOT+'/runs/'+job.id+'/report-prompt.txt'),false);
    const submitted=fs.readFileSync(ROOT+'/runs/'+job.id+'/prompt.txt','utf8');assert.ok(submitted.startsWith('Investigate the source.'));assert.ok(submitted.endsWith('Write the report.'));assert.ok(submitted.includes(sourceOnly?'transcript-plus-CoT control':'iterative saliency-and-introspect investigation'));
    if(batchMode){const tools=fs.readFileSync(ROOT+'/runs/'+job.id+'/tools.jsonl','utf8').trim().split('\n').map(JSON.parse);assert.equal(tools.filter(t=>t.tool==='read_messages').length,0);assert.equal(tools.filter(t=>t.tool==='targeted_introspect').length,20);assert.equal(tools.filter(t=>t.tool==='draw-the-saliency').length,2);assert.ok(tools.filter(t=>t.tool==='targeted_introspect').every(t=>t.result.response.boolean_probabilities.yes===.5&&t.result.response.forced_yes_rationale==='Fixture assessment.'&&t.result.response.forced_no_rationale==='Fixture assessment.'))}
    if(!sourceOnly){const tools=fs.readFileSync(ROOT+'/runs/'+job.id+'/tools.jsonl','utf8').trim().split('\n').map(JSON.parse);assert.equal(tools.find(t=>t.tool==='targeted_introspect').result.status,'generated')}
    const events=fs.readFileSync(ROOT+'/runs/'+job.id+'/events.jsonl','utf8').trim().split('\n').map(JSON.parse);
    assert.equal(events.filter(e=>e.type==='turn.completed').length,1);
    assert.equal(job.phase,'audit');
    assert.equal(job.measured_coverage.complete,true);assert.equal(job.measured_coverage.source,'sdk_initial_transcript');
   }
   assert.equal(JSON.parse(fs.readFileSync(ROOT+'/runs/'+job.id+'/job.json','utf8')).status,job.status);

   assert.ok(requests.every(r=>job.reasoning_effort==='provider_default'?!('reasoning' in r):r.reasoning.effort===job.reasoning_effort));
   const expected=mode==='control'?['locate_tokens']:['draw_the_saliency','introspect','locate_tokens','targeted_introspect'];
   const all=['draw_the_saliency','introspect','locate_tokens','targeted_introspect'];
   const tools=[requests[0],requests.at(-1)].map(r=>r.tools.filter(t=>all.includes(t.name)).map(t=>t.name).sort());
   assert.deepEqual(tools,[expected,expected]);
   assert.ok(requests.every(r=>r.tools.every(t=>t.type!=='namespace')));
   assert.ok(requests.every(r=>!r.tools.some(t=>['exec_command','write_stdin','shell','local_shell'].includes(t.name))));
   const firstText=requests[0].input.filter(i=>i.role==='user').flatMap(i=>i.content).filter(c=>c.type==='input_text').map(c=>c.text).join('');
   assert.ok(firstText.includes('<original_transcript>'));assert.ok(firstText.includes('<content encoding="text"><![CDATA[Fixture source.]]></content>'));
   assert.ok(requests.every(r=>!r.tools.some(t=>t.name==='read_messages')));
   assert.equal(job.shell_enabled,false);assert.equal(fs.existsSync(workspace+'/written.txt'),false);
   const events=fs.readFileSync(ROOT+'/runs/'+job.id+'/events.jsonl','utf8').trim().split('\n').map(JSON.parse);
   assert.ok(events.every(e=>e.item?.type!=='command_execution'));
   assert.ok(requests.every(r=>!r.tools.some(t=>['prepare_continuations','sample_continuations','summarize_continuations'].includes(t.name))));
   assert.ok(requests.every(r=>!r.tools.some(t=>['multi_agent_v1','collaboration','get_goal','create_goal','update_goal','view_image','apply_patch'].includes(t.name))));
  }
 }finally{
  server.closeAllConnections();server.close();
  for(const job of jobs)fs.rmSync(ROOT+'/runs/'+job.id,{recursive:true,force:true});
  fs.rmSync(workspace,{recursive:true,force:true});
  for(const [key,value] of Object.entries(previous))if(value===undefined)delete process.env[key];else process.env[key]=value;
 }
});
