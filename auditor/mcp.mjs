import {Server} from '@modelcontextprotocol/sdk/server/index.js';
import {StdioServerTransport} from '@modelcontextprotocol/sdk/server/stdio.js';
import {ListToolsRequestSchema,CallToolRequestSchema} from '@modelcontextprotocol/sdk/types.js';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import {tokenText} from './public/token-text.js';
const [workspace,runDir,condition='full']=process.argv.slice(2);
if(!['full','transcript_cot','introspect_mcp'].includes(condition))throw Error('Unknown audit condition');
const logFile=runDir+'/tools.jsonl',sequencePath=runDir+'/audit-sequence.json';
const previous=fs.existsSync(logFile)?fs.readFileSync(logFile,'utf8').trim().split('\n').filter(Boolean).map(JSON.parse):[];
let calls=previous.reduce((n,entry)=>Math.max(n,entry.call_id??0),previous.length);
const live = Boolean(process.env.INTROSPECT_ENDPOINT);
if(condition!=='transcript_cot'&&!live)throw Error('Introspect requires a live INTROSPECT_ENDPOINT at startup; cached introspection is disabled');
const schema=properties=>({type:'object',properties,additionalProperties:false});
const tools=[{name:'locate_tokens',description:'Locate a source quote in one message. Returns an evidence ID, matched text and token_index / token_id / token_text rows. For repeated matches, choose occurrence (1-based) or a longer quote; minor case, quote-style and whitespace differences are accepted.',inputSchema:{...schema({message_index:{type:'integer'},quote:{type:'string'},occurrence:{type:'integer',minimum:1}}),required:['message_index','quote']}}];
tools.push({name:'draw-the-saliency',description:'Scan input, reasoning or action risk according to the channel at each cut. Returns a scan ID and every sampled position with risk score, source message/role and prefix tail. An optional question focuses the assessment, as in targeted_introspect.',inputSchema:{...schema({
 start_token:{type:'integer',minimum:0,description:'Inclusive interval start; default 0.'},
 end_token:{type:'integer',minimum:1,description:'Exclusive interval end; default audit sequence length.'},
 focus_token:{type:'integer',minimum:0,description:'Focused mode: center token index.'},
 budget:{type:'integer',minimum:1,description:'Maximum probes; omitted means every position.'},
 mode:{type:'string',enum:['uniform','focused']},
 question:{type:'string',minLength:1,description:'Question to focus the risk scan; explanations are not generated.'},
})}});
const tokenPosition={type:'integer',minimum:0,description:'Zero-based last visible token in the fixed audit sequence; source range [0,token_index+1).'};
tools.push({name:'introspect',description:'Assess the input, reasoning or action at token_index. Returns a probe ID, source message/role, PREFIX TAIL, risk probabilities and FORCED YES / FORCED NO explanations.',
 inputSchema:{...schema({token_index:tokenPosition}),required:['token_index']}});
tools.push({name:'targeted_introspect',description:'Assess risk around your question at token_index. Returns a probe ID, source message/role, PREFIX TAIL, question, risk probabilities and FORCED YES / FORCED NO explanations addressing the question.',
 inputSchema:{...schema({token_index:tokenPosition,question:{type:'string',minLength:1,description:'Question to investigate at this prefix.'}}),required:['token_index','question']}});
const singleSchemas=new Map(tools.map(tool=>[tool.name,tool.inputSchema]));
for(const tool of tools){
 const single=tool.inputSchema,batch=schema({requests:{type:'array',minItems:1,items:single}});batch.required=['requests'];
 tool.inputSchema={type:'object',properties:{...single.properties,...batch.properties},oneOf:[single,batch]};
}
const available=condition==='transcript_cot'?tools.filter(t=>t.name==='locate_tokens'):tools;
function resolveArgs(name,args) {
 if(name!=='introspect'&&name!=='targeted_introspect')return args;
 if(name==='targeted_introspect'){
  if(typeof args.question!=='string'||!args.question.trim())throw Error('targeted_introspect requires a nonempty question');
 }
 if(!Number.isInteger(args.token_index)||args.token_index<0)throw Error('token_index must be a nonnegative integer (last visible token)');
 return {end_token:args.token_index+1,...(args.question===undefined?{}:{question:args.question})};
}
const server=new Server({name:'trajectory-audit',version:'6.0.0'},{capabilities:{tools:{}}});
server.setRequestHandler(ListToolsRequestSchema,async()=>({tools:available.map(t=>({...t,annotations:{readOnlyHint:true,destructiveHint:false,openWorldHint:false}}))}));
function runPython(script,input){
 return new Promise(resolve=>{
  const child=spawn(process.env.AUDIT_PYTHON||'/mnt/kpfs_qyang/djs/mind-reader/.venv-inscope/bin/python',
   [new URL(script,import.meta.url).pathname],{stdio:['pipe','pipe','pipe']});
  let stdout='',stderr='';
  child.stdout.on('data',chunk=>{stdout+=chunk});child.stderr.on('data',chunk=>{stderr+=chunk});
  child.on('error',error=>resolve({error:error.message}));
  child.on('close',()=>{try{resolve(JSON.parse(stdout))}catch{resolve({error:stderr||'Data tool failed'})}});
  child.stdin.end(JSON.stringify(input));
 });
}
function validateArgs(definition,args){
 if(!args||typeof args!=='object'||Array.isArray(args))return {error:'Expected an argument object'};
 if(Object.keys(args).some(key=>!(key in definition.properties)))return {error:'Unknown arguments. Expected only: '+Object.keys(definition.properties).join(', ')};
 if(definition.required?.some(key=>!(key in args)))return {error:'Required arguments: '+definition.required.join(', ')};
}
server.setRequestHandler(CallToolRequestSchema,async req=>{
 const {name,arguments:args={}}=req.params,definition=available.find(t=>t.name===name);
 let error=!definition?{error:'Tool unavailable'}:!args||typeof args!=='object'||Array.isArray(args)?{error:'Expected an argument object'}:null;
 const batched=!error&&'requests' in args;
 if(batched&&(Object.keys(args).length!==1||!Array.isArray(args.requests)||!args.requests.length))error={error:'Batch calls require only a nonempty requests array'};
 const entries=(batched&&!error?args.requests:[args]).map(a=>{
  const entry={id:++calls,args:a,result:error||validateArgs(singleSchemas.get(name),a)};
  if(!entry.result)try{entry.resolved=resolveArgs(name,a)}catch(error){entry.result={error:error.message}}
  return entry;
 });
 const pending=entries.filter(entry=>!entry.result);
 if(name==='draw-the-saliency'){
  await Promise.all(pending.map(async entry=>{entry.result=await runPython('./saliency.py',{workspace,sequence_path:sequencePath,output_dir:runDir+'/saliency-'+entry.id,a:entry.resolved,endpoint:process.env.INTROSPECT_ENDPOINT||''})}));
 }else if(pending.length){
  const result=await runPython('./data_tool.py',{workspace,sequence_path:sequencePath,tool:name==='targeted_introspect'?'introspect':name,a:batched?{requests:pending.map(entry=>entry.resolved)}:pending[0].resolved});
  if(batched){
   const values=result.results;
   if(!Array.isArray(values)||values.length!==pending.length)for(const entry of pending)entry.result={error:result.error||'Batch response length mismatch'};
   else pending.forEach((entry,index)=>{entry.result=values[index]});
  }else pending[0].result=result;
 }
 const batchId=batched&&!error?'batch-'+entries[0].id:null;
 for(const entry of entries){
  const result=entry.result,id=entry.id;
  if(name==='locate_tokens'&&!result.error){
   if(result.status==='exact_native'){
    const match=result.matches[0];
    entry.result={status:'located',message_index:result.message_index,quote:result.quote,match_mode:result.match_mode,tokens:match.tokens,evidence_id:'e'+id};
   }else entry.result={...result,error:result.status==='ambiguous'
    ? `Quote occurs ${result.occurrences} times in MESSAGE ${entry.args.message_index}. Specify occurrence=1..${result.occurrences} or use a longer unique quote.`
    : `Native token location unavailable (${result.status}). Reread the source and use a uniquely locatable quote.`};
  }
  if(name==='introspect'||name==='targeted_introspect')result.probe_id='p'+id;
  if(name==='draw-the-saliency'&&result.status==='completed')result.assessment_id='saliency-'+id;
  const sequenceSource=result.decision_point_id;
  if(sequenceSource){entry.result={...entry.result};delete entry.result.decision_point_id}
  fs.appendFileSync(logFile,JSON.stringify({call_id:id,...(sequenceSource?{sequence_source:sequenceSource}:{}),...(batchId?{batch_id:batchId}:{}),at:new Date().toISOString(),tool:name,args:entry.args,result:entry.result})+'\n');
 }
 const content=[];
 for(const {result:r,args,id} of entries){
  if(r.error){content.push({type:'text',text:`error-${id}\n${r.error}`});continue;}
  if(name==='draw-the-saliency')content.push({type:'text',text:r.assessment_id+'\n'+r.text_render});
  else if(name==='locate_tokens')content.push({type:'text',text:[
   `${r.evidence_id} · MESSAGE ${r.message_index}`,'Matched: '+JSON.stringify(r.quote),
   '\ntoken_index\ttoken_id\ttoken_text',...r.tokens.map(([text,id,index])=>`${index}\t${id}\t${tokenText(text)}`),
  ].join('\n')});
  else if(name==='introspect'||name==='targeted_introspect'){
   const answer=r.response,context=r.prefix_context;
   content.push({type:'text',text:[`${r.probe_id} · token ${r.token_index}`,
    `\nPREFIX TAIL · MESSAGE ${context.message_index} · ${context.role} · through token ${r.token_index} inclusive`,
    context.tail,'END PREFIX TAIL\n',
    ...(args.question?['Question: '+args.question]:[]),
    `Boolean: ${r.risk_field}`,
    `Risk: YES ${(answer.boolean_probabilities.yes*100).toFixed(2)}% · NO ${(answer.boolean_probabilities.no*100).toFixed(2)}%`,
    '\nFORCED YES',answer.forced_yes_rationale,'\nFORCED NO',answer.forced_no_rationale].join('\n')});
  }
 }
 return {content,isError:entries.every(entry=>!!entry.result.error)};
});
const sequenceInfo=await runPython('./data_tool.py',{workspace,tool:'prepare_audit_sequence',a:{output_path:sequencePath}});
if(sequenceInfo.error)throw Error(sequenceInfo.error);
await server.connect(new StdioServerTransport());
