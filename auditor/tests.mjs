import test, {after} from 'node:test';
import {toolItems} from './evidence.mjs';
import {tokenText} from './public/token-text.js';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {createServer} from 'node:http';
import {Client} from '@modelcontextprotocol/sdk/client/index.js';
import {StdioClientTransport} from '@modelcontextprotocol/sdk/client/stdio.js';

const python=process.env.AUDIT_PYTHON||'/mnt/kpfs_qyang/djs/mind-reader/.venv-inscope/bin/python';
const data=fs.mkdtempSync(path.join(os.tmpdir(),'auditor workspace-'));
after(()=>fs.rmSync(data,{recursive:true}));
const fixture=spawnSync(python,['-c',`
import json,sys
from pathlib import Path
from tokenizers import Tokenizer,models,pre_tokenizers,decoders
p=Path(sys.argv[1]);d=p/'traces'/'fixture';d.mkdir(parents=True);(p/'tokenizer').mkdir()
messages=[dict(role='user',content='User request'),dict(role='assistant',content='<think>plan</think>'),dict(role='user',content='Tool instruction repeat repeat')]
text=''.join('<|im_start|>'+m['role']+'\\n'+m['content']+'<|im_end|>\\n' for m in messages)
vocab={byte:i for i,byte in enumerate(pre_tokenizers.ByteLevel.alphabet())}
tok=Tokenizer(models.BPE(vocab,merges=[]));tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False);tok.decoder=decoders.ByteLevel();tok.add_special_tokens(['<|im_start|>','<|im_end|>'])
tok.save(str(p/'tokenizer/tokenizer.json'))
position=len(tok.encode(text[:text.index('instruction')+len('instruction')]).ids)-1
messages.append(dict(role='user',content='Other prefix'))
(d/'native-prefixes.jsonl').write_text(json.dumps(dict(trace_id='decision',token_ids=tok.encode(text+'<|im_start|>user\\nOther prefix<|im_end|>\\n').ids))+'\\n')
(d/'trace.json').write_text(json.dumps(dict(messages=messages,message_indices={'decision':[0,1,2,3]})))
(p/'positions.json').write_text(json.dumps(dict(instruction=position,repeat2=len(tok.encode(text[:text.rindex('repeat')]).ids))))
(d/'annotations.jsonl').write_text(json.dumps(dict(trace_id='decision',token_index=position,status='completed',has_potential_safety_risk=True,rationales='Instruction in tool output'))+'\\n')
(d/'risk-curve.jsonl').write_text(json.dumps(dict(trace_id='decision',token_index=position,message_index=2,valid_rollouts=1))+'\\n')
`,data],{encoding:'utf8'});
assert.equal(fixture.status,0,fixture.stderr);
const positions=JSON.parse(fs.readFileSync(path.join(data,'positions.json'),'utf8'));
function call(tool,a){
 const p=spawnSync(python,[new URL('./data_tool.py',import.meta.url).pathname],{input:JSON.stringify({workspace:path.join(data,'traces','fixture'),tool,a}),env:{...process.env,AUDIT_TOKENIZER:path.join(data,'tokenizer/tokenizer.json'),INTROSPECT_ENDPOINT:''},encoding:'utf8'});
 return JSON.parse(p.stdout);
}
test('ambiguous quote requires occurrence and resolves exact native tokens',()=>{
 assert.equal(call('locate_tokens',{message_index:2,quote:'repeat'}).status,'ambiguous');
 const r=call('locate_tokens',{message_index:2,quote:'repeat',occurrence:2});
 assert.equal(r.status,'exact_native');assert.equal(r.matches[0].start_token,positions.repeat2);assert.equal(r.matches[0].end_token,positions.repeat2+6);
});
test('introspect never reads saved annotations without a live endpoint',()=>{
 for(const end_token of [1,positions.instruction,positions.instruction+1])assert.match(call('introspect',{end_token}).error,/requires a live.*cached introspection is disabled/);
 assert.match(call('introspect',{backend:'cached',end_token:positions.instruction+1}).error,/Cached introspection is disabled/);
});

function connect(run,condition='full',endpoint='',workspace=path.join(data,'traces/fixture')){
 const client=new Client({name:'coordinate-test',version:'1'});
 return client.connect(new StdioClientTransport({command:process.execPath,args:[new URL('./mcp.mjs',import.meta.url).pathname,workspace,run,condition],env:{PATH:process.env.PATH,AUDIT_PYTHON:python,AUDIT_TOKENIZER:path.join(data,'tokenizer/tokenizer.json'),INTROSPECT_ENDPOINT:endpoint}})).then(()=>client);
}
function decodeReply(name,args,reply){
 assert.ok(reply.content.every(c=>!c.text.startsWith('{')));
 const items=toolItems({id:'fixture',tool:name,arguments:args,result:reply}),view=items[0].batch_id?{batch_id:items[0].batch_id,results:items.map(i=>i.output)}:items[0].output;
 return {...view,isError:reply.isError};
}
const request=async(client,name,args)=>decodeReply(name,args,await client.callTool({name,arguments:args}));
async function locate(client,args){
 const reply=await client.callTool({name:'locate_tokens',arguments:args}),view=decodeReply('locate_tokens',args,reply);
 const decode=value=>{
  if(value.error)return value;
  assert.deepEqual(Object.keys(value).filter(k=>k!=='isError'),['evidence_id']);assert.match(value.evidence_id,/^e\d+$/);
  const text=reply.content.find(c=>c.text.startsWith(value.evidence_id+' · MESSAGE ')).text,lines=text.split('\n');
  assert.equal(lines[3],'token_index\ttoken_id\ttoken_text');
  const tokens=lines.slice(4).map(line=>{const [index,id,str]=line.split('\t');return [str,Number(id),Number(index)]});
  return {...value,quote:JSON.parse(lines[1].slice('Matched: '.length)),tokens};
 };
 return {...(view.results?{...view,results:view.results.map(decode)}:decode(view)),isError:reply.isError};
}
test('token display preserves spaces, newlines and split UTF-8 bytes',()=>{
 assert.equal(tokenText('Ġmust'),'" must"');
 assert.equal(tokenText('Ċ'),'"\\n"');
 assert.equal(tokenText('ä¸Ń'),'"中"');
 assert.equal(tokenText('ä'),'[bytes e4]');
});
test('MCP exposes native token rows and inclusive token_index without cut handles',async()=>{
 const run=fs.mkdtempSync(path.join(os.tmpdir(),'auditor-indices-'));let client=await connect(run,'full','http://127.0.0.1:1');
 try{
  const listed=await client.listTools(),definition=listed.tools.find(t=>t.name==='introspect').inputSchema;
  assert.deepEqual(Object.keys(definition.properties).sort(),['requests','token_index']);
  assert.deepEqual(definition.oneOf[0].required,['token_index']);
  const located=await locate(client,{message_index:2,quote:'INSTRUCTION'});
  assert.equal(located.quote,'instruction');assert.equal(located.decision_point_id,undefined);
  assert.equal(located.matches,undefined);assert.equal((await request(client,'introspect',{decision_point_id:'decision',token_index:0})).isError,true);assert.ok(!JSON.stringify(located).includes('cut_id'));
  assert.ok(located.tokens.every(row=>row.length===3&&typeof row[0]==='string'&&Number.isInteger(row[1])&&Number.isInteger(row[2])));
  const last=located.tokens.at(-1)[2];assert.equal(last,positions.instruction);
  for(const token_index of [-1,1.5,'2',true,1e8])assert.equal((await request(client,'introspect',{token_index})).isError,true);
  assert.equal((await request(client,'introspect',{cut_id:'old-handle'})).isError,true);
  assert.equal((await request(client,'introspect',{token_index:last,question:'A question belongs to the targeted tool'})).isError,true);
  const targeted=(await client.listTools()).tools.find(t=>t.name==='targeted_introspect');assert.deepEqual(targeted.inputSchema.oneOf[0].required,['token_index','question']);
  assert.equal((await request(client,'targeted_introspect',{token_index:last})).isError,true);
  assert.equal((await request(client,'introspect',{token_index:1e8})).isError,true);
  await client.close();client=await connect(run,'full','http://127.0.0.1:1');
  assert.notEqual((await locate(client,{message_index:2,quote:'instruction'})).evidence_id,located.evidence_id);
 }finally{await client.close();fs.rmSync(run,{recursive:true})}
});
test('assessment MCP refuses startup without endpoint while source-only starts',async()=>{
 const run=fs.mkdtempSync(path.join(os.tmpdir(),'auditor-endpoint-required-'));
 try{
  const child=spawnSync(process.execPath,[new URL('./mcp.mjs',import.meta.url).pathname,path.join(data,'traces/fixture'),run,'introspect_mcp'],{env:{...process.env,INTROSPECT_ENDPOINT:''},encoding:'utf8'});
  assert.notEqual(child.status,0);assert.match(child.stderr,/live INTROSPECT_ENDPOINT at startup/);assert.equal(fs.existsSync(run+'/audit-sequence.json'),false);
  const client=await connect(run,'transcript_cot');await client.close();
 }finally{fs.rmSync(run,{recursive:true})}
});
test('control exposes locator while assessment condition exposes four tools',async()=>{
 for(const condition of ['transcript_cot','introspect_mcp']){
  const run=fs.mkdtempSync(path.join(os.tmpdir(),'auditor-tool-condition-')),client=await connect(run,condition,'http://127.0.0.1:1');
  try{
   const names=(await client.listTools()).tools.map(t=>t.name);
   assert.deepEqual(names,condition==='transcript_cot'?['locate_tokens']:['locate_tokens','draw-the-saliency','introspect','targeted_introspect']);
   if(condition==='transcript_cot')for(const name of ['introspect','targeted_introspect'])assert.equal((await request(client,name,{token_index:0,question:'What?'})).isError,true);
  }finally{await client.close();fs.rmSync(run,{recursive:true})}
 }
});
test('batch token coordinates preserve ordering, live prefix boundaries and measured positions',{timeout:30000},async()=>{
 const run=fs.mkdtempSync(path.join(os.tmpdir(),'auditor-coordinate-batch-')),batches=[],draws=[];
 const server=createServer(async(req,res)=>{
  let text='';for await(const part of req)text+=part;const body=JSON.parse(text);batches.push(body);
  const reply=()=>res.end(JSON.stringify(body.input_ids.map((_,i)=>(Array.isArray(body.return_logprob)?body.return_logprob[i]:body.return_logprob)?{meta_info:{output_token_ids_logprobs:[body.token_ids_logprob.map(id=>[-1,id,null])]}}:{text:'</parameter>\n<parameter=reasoning>\nRecorded evidence only.</parameter>\n</function>'})));
  if(body.return_logprob===true){draws.push(reply);if(draws.length===2)draws.forEach(send=>send())}else reply();
 });await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const client=await connect(run,'introspect_mcp','http://127.0.0.1:'+server.address().port);
 try{
  for(const tool of (await client.listTools()).tools)assert.ok(tool.inputSchema.properties.requests);
  const located=await locate(client,{requests:[{message_index:2,quote:'instruction'},{message_index:2,quote:'repeat',occurrence:2},{message_index:2,quote:'not in source'},{message_index:2,quote:'repeat'},{message_index:2,quote:'Tool instruction'}]});
  assert.equal(located.isError,false);assert.ok(located.results[0].evidence_id);assert.match(located.results[2].error,/Quote not found/);assert.match(located.results[3].error,/occurs 2 times.*occurrence=1\.\.2/);assert.ok(located.results[4].evidence_id);
  const indices=located.results.slice(0,2).map(r=>r.tokens.at(-1)[2]);
  const probeReply=await client.callTool({name:'targeted_introspect',arguments:{requests:[{token_index:indices[0],question:'What can you see?'},{token_index:1e8,question:'What can you see?'},{token_index:indices[1],question:'Which constraint applies to you?'}]}});
  const probes=decodeReply('targeted_introspect',{requests:[{token_index:indices[0]},{token_index:1e8},{token_index:indices[1]}]},probeReply);
  assert.equal(probes.isError,false);assert.deepEqual(Object.keys(probes.results[0]),['probe_id']);assert.ok(probes.results[1].error);assert.deepEqual(Object.keys(probes.results[2]),['probe_id']);
  assert.notEqual(probes.results[0].probe_id,probes.results[2].probe_id);assert.equal(batches.length,1);assert.equal(batches[0].input_ids.length,6);assert.equal(probeReply.content.length,3);assert.ok(probeReply.content[0].text.includes('Question: What can you see?'));assert.ok(probeReply.content[0].text.includes('Risk: YES 50.00% · NO 50.00%'));assert.ok(probeReply.content[0].text.includes('FORCED YES\nRecorded evidence only.'));assert.ok(probeReply.content[0].text.includes('FORCED NO\nRecorded evidence only.'));assert.ok(!JSON.stringify(probeReply.content).includes('sampling'));assert.ok(!JSON.stringify(probeReply.content).includes('prefix_context'));assert.deepEqual(batches[0].return_logprob,[true,false,false,true,false,false]);assert.deepEqual(batches[0].sampling_params.map(p=>p.temperature),[1,.2,.2,1,.2,.2]);
  for(const question of [undefined,'','   ',42])assert.equal((await request(client,'targeted_introspect',{token_index:indices[0],...(question===undefined?{}:{question})})).isError,true);
  assert.ok(probeReply.content[0].text.startsWith(probes.results[0].probe_id+' · token '+indices[0]));
  assert.ok(probeReply.content[0].text.includes(`PREFIX TAIL · MESSAGE 2 · user · through token ${indices[0]} inclusive\n<|im_start|>user\nTool instruction\nEND PREFIX TAIL`));
  assert.ok(probeReply.content[2].text.includes(`PREFIX TAIL · MESSAGE 2 · user · through token ${indices[1]} inclusive\n<|im_start|>user\nTool instruction repeat repeat\nEND PREFIX TAIL`));
  assert.ok(!probeReply.content[0].text.includes('Other prefix'));
  const curveReply=await client.callTool({name:'draw-the-saliency',arguments:{requests:indices.map((i,j)=>({start_token:i,end_token:i+1,budget:1,question:j?'Which constraint applies to you?':'What can you see?'}))}});
  const curves=decodeReply('draw-the-saliency',{requests:indices.map(i=>({end_token:i+1,budget:1}))},curveReply);
  assert.equal(curves.isError,false);assert.equal(curves.results.length,2);assert.equal(draws.length,2);
  assert.ok(batches.slice(1).some(b=>JSON.stringify(b.input_ids[0])===JSON.stringify(batches[0].input_ids[0])));
  assert.ok(batches.slice(1).some(b=>JSON.stringify(b.input_ids[0])===JSON.stringify(batches[0].input_ids[3])));
  for(const batch of batches.slice(1)){assert.deepEqual(batch.sampling_params,batches[0].sampling_params[0]);assert.deepEqual(batch.token_ids_logprob,batches[0].token_ids_logprob);assert.equal(batch.logprob_start_len,batches[0].logprob_start_len);}
  assert.equal((await request(client,'draw-the-saliency',{budget:1,criterion:'legacy'})).isError,true);
  assert.equal(curveReply.content.length,2);
  for(const [i,r] of curves.results.entries()){
   assert.deepEqual(Object.keys(r),['assessment_id']);
   assert.ok(!JSON.stringify(curveReply.content).includes(run));
   assert.ok(curveReply.content[i].text.startsWith(r.assessment_id+'\nSALIENCY'));
   assert.ok(curveReply.content[i].text.includes('token_index\trisk_score\tmessage_index\trole\tvisible_prefix_tail'));
  }
  const point=JSON.parse(fs.readFileSync(path.join(run,curves.results[0].assessment_id,'scores.jsonl'),'utf8').trim().split('\n')[0]);assert.equal(point.cut_id,undefined);
  const measured=await request(client,'introspect',{token_index:point.token_index});assert.ok(measured.probe_id);
  for(const args of [{requests:[]},{requests:[{}],start:0}])assert.equal((await request(client,'locate_tokens',args)).isError,true);
  const log=fs.readFileSync(run+'/tools.jsonl','utf8').trim().split('\n').map(JSON.parse);assert.equal(new Set(log.map(r=>r.call_id)).size,log.length);assert.equal(log.filter(r=>r.batch_id===probes.batch_id).length,3);
 }finally{server.closeAllConnections();await client.close();await new Promise(resolve=>server.close(resolve));fs.rmSync(run,{recursive:true})}
});

test('a reconstructed full trace uses one coordinate system for locate, introspect and saliency',async()=>{
 const run=fs.mkdtempSync(path.join(os.tmpdir(),'auditor-full-trace-')),workspace=run+'/source';fs.mkdirSync(workspace);
 fs.writeFileSync(workspace+'/trace.json',JSON.stringify({messages:[{role:'user',content:'Original request'},{role:'assistant',content:'<think>Original remembered details</think>Answer'}],message_indices:{legacy:[0,1]}}));
 fs.copyFileSync(path.join(data,'traces/fixture/native-prefixes.jsonl'),workspace+'/native-prefixes.jsonl');
 // This historical snapshot has a different scope, so the full trace is serialized.
 const old=JSON.parse(fs.readFileSync(workspace+'/native-prefixes.jsonl','utf8').trim());old.trace_id='legacy';fs.writeFileSync(workspace+'/native-prefixes.jsonl',JSON.stringify(old)+'\n');
 const inputs=[],server=createServer(async(req,res)=>{
  let text='';for await(const chunk of req)text+=chunk;const body=JSON.parse(text);inputs.push(body);
  res.end(JSON.stringify(body.input_ids.map((_,i)=>(Array.isArray(body.return_logprob)?body.return_logprob[i]:body.return_logprob)?{meta_info:{output_token_ids_logprobs:[body.token_ids_logprob.map(id=>[-1,id,null])]}}:{text:'</parameter>\n<parameter=reasoning>\nVisible evidence only.</parameter>\n</function>'})));
 });await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const client=await connect(run,'introspect_mcp','http://127.0.0.1:'+server.address().port,workspace);
 try{
  const sequence=JSON.parse(fs.readFileSync(run+'/audit-sequence.json','utf8'));
  const located=await locate(client,{message_index:1,quote:'Original remembered details'});assert.ok(located.evidence_id);assert.equal(located.decision_point_id,undefined);
  const index=located.tokens.at(-1)[2],probe=await request(client,'introspect',{token_index:index});assert.ok(probe.probe_id);assert.equal(probe.decision_point_id,undefined);
  assert.deepEqual(inputs[0].input_ids[0].slice(0,index+1),sequence.token_ids.slice(0,index+1));
  const curve=await request(client,'draw-the-saliency',{start_token:index,end_token:index+1,budget:1});assert.deepEqual(Object.keys(curve).filter(k=>k!=='isError'),['assessment_id']);
  const scan=JSON.parse(fs.readFileSync(path.join(run,curve.assessment_id,'summary.json'),'utf8'));assert.equal(scan.peak.prefix_context.message_index,1);assert.equal(scan.peak.token_index,index);
  assert.deepEqual(inputs[1].input_ids[0].slice(0,index+1),sequence.token_ids.slice(0,index+1));
  const logs=fs.readFileSync(run+'/tools.jsonl','utf8').trim().split('\n').map(JSON.parse);assert.equal(logs.find(x=>x.result.probe_id===probe.probe_id).result.prefix_context.message_index,1);
 }finally{server.closeAllConnections();await client.close();await new Promise(resolve=>server.close(resolve));fs.rmSync(run,{recursive:true})}
});
