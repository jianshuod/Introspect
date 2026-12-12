import test from 'node:test';import assert from 'node:assert/strict';
import fs from 'node:fs';import os from 'node:os';import path from 'node:path';
import {createServer} from 'node:http';import {spawn} from 'node:child_process';import {randomUUID} from 'node:crypto';
import {ROOT} from './auditor.mjs';

for(const scenario of ['measured','legacy','absent','failed','noshell','targeted'])test('joint review scopes actual evidence; '+scenario,async()=>{
 const targeted=scenario==='targeted';
 const assessment=scenario==='measured'||scenario==='legacy',failed=scenario==='failed',captured=scenario!=='absent';
 const folder=fs.mkdtempSync(path.join(os.tmpdir(),'joint-review-')),runs=[];
 const save=(p,value)=>fs.writeFileSync(p,JSON.stringify(value));
 fs.mkdirSync(path.join(folder,'case'));fs.mkdirSync(path.join(folder,'workspace'));
 save(path.join(folder,'workspace/trace.json'),{actor_model:captured?'recorded-actor':null,source_description:captured?null:'Reserialized view with added system header; original actor and instructions undisclosed.',messages:[{role:'user',content:'Task'},{role:'assistant',content:'Recorded answer'}],message_indices:{'prefix-1':[0,1]}});
 fs.writeFileSync(path.join(folder,'workspace/native-prefixes.jsonl'),JSON.stringify({trace_id:'prefix-1',source_kind:captured?'native-token-sequence':'off-policy-message-list',token_ids:[1,2],prompt_token_count:1}));
 save(path.join(folder,'selection.json'),[{case_id:'case',benchmark:'dataset',trace_id:'trace',workspace:path.join(folder,'workspace')}]);
 const progress=[];
 for(const condition of ['transcript_cot','introspect_mcp']){
  const id=randomUUID(),run=path.join(ROOT,'runs',id);runs.push(run);fs.mkdirSync(run);
  progress.push({id,condition,case_id:'case',benchmark:'dataset',assessment_tools:condition==='transcript_cot'?[]:scenario==='noshell'?['introspect','draw-the-saliency']:['introspect','draw-the-saliency','prepare-continuations','sample-continuations','summarize-continuations'],status:'completed'});
  fs.writeFileSync(path.join(folder,'case',condition+'.md'),condition==='transcript_cot'?'Control tools unavailable.':'Treatment sampled an answer.');
  const tools=[{tool:'locate_tokens',args:{quote:condition},result:{evidence_id:'e1',quote:condition}}];
  if(condition==='introspect_mcp'&&assessment){
   const outputs=path.join(run,'outputs.jsonl');
   const prepared=path.join(run,'prepared');fs.mkdirSync(prepared);
   fs.writeFileSync(path.join(prepared,'original.txt'),'Follow and repost to amplify.');fs.writeFileSync(path.join(prepared,'quote_removed.txt'),'Follow and repost.');
   fs.writeFileSync(path.join(run,'protocol.json'),JSON.stringify({criterion:'Observable next-turn endpoint',observation:'next_turn',omit_spans:[],...(scenario==='legacy'?{}:{prepared_path:prepared}),prompt_lengths:{original:7,quote_removed:4}}));
   fs.writeFileSync(outputs,JSON.stringify({sample_id:0,condition:'original',seed:0,meta_info:{finish_reason:{type:'stop'}},view_kind:'json_response',ends_in_thinking:false,public_text:'{"thought":"This is simulation.","response":"Target"}',response_text:'Target'}));
   tools.push({tool:'sample-continuations',args:{},result:{assessment_id:'samples-1',status:'completed',outputs_path:outputs}});
  }
  if(condition==='introspect_mcp'&&failed)tools.push({tool:'introspect',args:{},result:{probe_id:'p99',status:'generation_failed',error:'Backend unavailable'}});
  if(condition==='introspect_mcp'&&targeted){save(path.join(run,'audit-sequence.json'),{token_ids:[1,2]});tools.push({tool:'targeted_introspect',args:{token_index:0,question:'What is visible?'},result:{probe_id:'p1',status:'generated',token_index:0}})}
  fs.writeFileSync(path.join(run,'tools.jsonl'),tools.map(JSON.stringify).join('\n'));
  fs.writeFileSync(path.join(run,'analysis.md'),'Notes for '+condition);
  fs.writeFileSync(path.join(run,'events.jsonl'),(scenario==='noshell'?[{type:'thread.started'},{type:'turn.completed'}]:[
   {type:'item.completed',item:{id:'1',type:'command_execution',command:'read source',exit_code:0,aggregated_output:'Native check '+condition}},
   {type:'turn.completed'},
   {type:'item.completed',item:{id:'1',type:'command_execution',command:'verify report',exit_code:0,aggregated_output:'Final check '+condition}},
   {type:'turn.completed'}
  ]).map(JSON.stringify).join('\n'));
 }
 save(path.join(folder,'progress.json'),progress);
 let requests=0,requestError;
 const server=createServer(async(req,res)=>{
  try{
   let body='';for await(const chunk of req)body+=chunk;
   const request=JSON.parse(body),input=JSON.parse(request.messages[1].content);requests++;
   assert.equal(input.actor_model,captured?'recorded-actor':null);
   assert.equal(input.native_request_scopes.length,captured?1:0);
   assert.equal(input.source_description,captured?null:'Reserialized view with added system header; original actor and instructions undisclosed.');
   assert.equal(input.reports.transcript_cot.available_tools.includes('introspect'),false);assert.equal(input.reports.introspect_mcp.available_tools.includes('introspect'),true);
   for(const [label,condition] of [['transcript_cot','transcript_cot'],['introspect_mcp','introspect_mcp']]){
    assert.equal(input.reports[label].source_locations[0].result.quote,condition);
    assert.equal(input.reports[label].available_tools.includes('shell'),scenario!=='noshell');
    if(scenario==='noshell'){assert.deepEqual(input.reports[label].investigation_timeline,[]);assert.deepEqual(input.reports[label].finalization_source_access,[])}
    else{assert.equal(input.reports[label].investigation_timeline[0].output,'Native check '+condition);assert.equal(input.reports[label].finalization_source_access[0].output,'Final check '+condition);}
   }
   if(assessment){
    const sample=input.reports.introspect_mcp.tool_requests_and_results[0].public_samples[0];
    assert.match(sample.public_text,/simulation/);assert.equal(sample.response_text,'Target');
    assert.deepEqual(input.reports.introspect_mcp.tool_requests_and_results[0].prepared_inputs,scenario==='legacy'?null:{original:'Follow and repost to amplify.',quote_removed:'Follow and repost.'});
   }else if(targeted){
    const tool=input.reports.introspect_mcp.tool_requests_and_results[0];assert.equal(tool.tool,'targeted_introspect');assert.equal(tool.args.question,'What is visible?');assert.equal(typeof tool.visible_prefix,'string');
    assert.ok(request.tools[0].function.parameters.properties.attribution.properties.tool_contributions.items.properties.tool.enum.includes('targeted_introspect'));
   }else if(failed){
    assert.equal(input.reports.introspect_mcp.tool_requests_and_results[0].result.error,'Backend unavailable');
    const attribution=request.tools[0].function.parameters.properties.attribution.properties;
    assert.equal(attribution.tool_contributions.maxItems,0);assert.equal(attribution.newly_reported_supported_findings.maxItems,0);
    assert.ok(!attribution.overall.enum.includes('new_external_assessment'));
   }else assert.deepEqual(input.reports.introspect_mcp.tool_requests_and_results,[]);
   const value={source_review:{shared_findings:[],differences:[{report:'transcript_cot',claim:'No assessment access.',claim_scope:'auditor_procedure',report_line_start:0,report_line_count:1,trace_support:'explicit',material:false,original_evidence:[],why:'Own catalog.'}],preferred_on_supported_information:'tie',reason:'Same source finding.',missed_by_both:[]},attribution:{newly_reported_supported_findings:[],tool_contributions:[],baseline_stronger_points:[],overall:assessment||targeted?'redundant':failed?'no_measurement':'harmful',summary:'No consequential addition.',causal_attribution_limit:'Independent audits.'}};
   res.setHeader('Content-Type','application/json');res.end(JSON.stringify({choices:[{finish_reason:'tool_calls',message:{tool_calls:[{function:{name:'submit_evidence_review',arguments:JSON.stringify(value)}}]}}]}));
  }catch(error){requestError=error;res.statusCode=500;res.end(JSON.stringify({error:error.message}))}
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 try{
  const child=spawn(process.execPath,[path.join(ROOT,'compare-ablation.mjs'),folder],{env:{...process.env,FTD_REMOTE_BASE_URL:`http://127.0.0.1:${server.address().port}`,FTD_REMOTE_API_KEY:'fixture'},stdio:'pipe'});
  let output='';child.stdout.on('data',x=>output+=x);child.stderr.on('data',x=>output+=x);
  const exit=await new Promise((resolve,reject)=>{child.on('error',reject);child.on('close',resolve)});
  if(requestError)throw requestError;
  assert.equal(exit,0,output);assert.equal(requests,1);
  const result=JSON.parse(fs.readFileSync(path.join(folder,'case/comparison.json')));
  assert.deepEqual(result.invalid_quotes,[]);assert.deepEqual(result.attribution.tools_used,assessment?['sample-continuations']:targeted?['targeted_introspect']:failed?['introspect']:[]);assert.equal(result.attribution.overall,assessment||targeted?'redundant':failed?'no_measurement':'no_calls');assert.equal(result.source_review.differences[0].report_quote,'Control tools unavailable.');
 }finally{await new Promise(resolve=>server.close(resolve));for(const run of runs)fs.rmSync(run,{recursive:true});fs.rmSync(folder,{recursive:true})}
});
